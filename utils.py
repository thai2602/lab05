"""Hàm dùng chung cho các notebook: đọc dữ liệu, chia tập, xuất YOLO, Dataset, metric, dự đoán, vẽ bbox."""
import os
import random
import shutil
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
import yaml
from PIL import Image
from torchvision.transforms import ColorJitter

from config import CLASSES, DATA_DIR, INCORRECT_MASK_POLICY, SPLIT_CSV

COLORS = {"with_mask": "#257de0", "without_mask": "#f47230", "mask_weared_incorrect": "#00b894"}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================== Đọc dữ liệu ==============================

def map_label(raw):
    """Tên lớp gốc -> with_mask / without_mask, hoặc None nếu bbox bị bỏ."""
    name = raw.strip().lower()
    if name == "mask_weared_incorrect":
        return "without_mask" if INCORRECT_MASK_POLICY == "merge" else None
    return name if name in CLASSES else None


def build_index(data_dir=DATA_DIR):
    """Ghép mỗi file XML với ảnh cùng tên. Đường dẫn lưu tương đối so với data_dir."""
    data_dir = Path(data_dir)
    images = {p.stem: p for p in data_dir.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
    rows = []
    for xml in sorted(data_dir.rglob("*.xml")):
        if xml.stem not in images:
            raise FileNotFoundError(f"Không thấy ảnh cho {xml.name}")
        rows.append({"image_id": xml.stem,
                     "image": images[xml.stem].relative_to(data_dir).as_posix(),
                     "xml": xml.relative_to(data_dir).as_posix()})
    return pd.DataFrame(rows)


def read_record(row, keep_raw=False):
    """Đọc 1 ảnh: boxes (x1, y1, x2, y2 pixel), labels, raw_labels. keep_raw=True giữ cả bbox bị bỏ (label None)."""
    root = ET.parse(DATA_DIR / row["xml"]).getroot()
    w, h = int(root.find("size/width").text), int(root.find("size/height").text)
    boxes, labels, raw_labels = [], [], []
    for obj in root.iter("object"):
        x1, y1, x2, y2 = [float(obj.find(f"bndbox/{k}").text) for k in ("xmin", "ymin", "xmax", "ymax")]
        x1, x2 = max(0.0, min(x1, x2)), min(float(w), max(x1, x2))   # cắt bbox tràn ra ngoài ảnh
        y1, y2 = max(0.0, min(y1, y2)), min(float(h), max(y1, y2))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        raw = obj.find("name").text.strip()
        label = map_label(raw)
        if label is None and not keep_raw:
            continue
        boxes.append([x1, y1, x2, y2]); labels.append(label); raw_labels.append(raw)
    return {"image_id": row["image_id"], "image_path": str(DATA_DIR / row["image"]),
            "width": w, "height": h, "boxes": boxes, "labels": labels, "raw_labels": raw_labels}


def load_image(path):
    with Image.open(path) as img:
        return np.array(img.convert("RGB"))     # 831 ảnh là RGBA, bỏ kênh alpha


# ============================== Chia tập ==============================

def make_split(index, records, ratios, seed):
    """Chia theo ảnh, phân tầng theo việc ảnh có mặt without_mask hay không. Thêm cột split."""
    from sklearn.model_selection import train_test_split

    _, val_ratio, test_ratio = ratios
    df = index.copy()
    df["strata"] = ["has_without_mask" if "without_mask" in records[i]["labels"] else "with_mask_only"
                    for i in df["image_id"]]
    train, rest = train_test_split(df, test_size=val_ratio + test_ratio, random_state=seed, stratify=df["strata"])
    val, test = train_test_split(rest, test_size=test_ratio / (val_ratio + test_ratio), random_state=seed,
                                 stratify=rest["strata"])
    for name, part in (("train", train), ("val", val), ("test", test)):
        df.loc[part.index, "split"] = name
    return df.sort_values(["split", "image_id"]).reset_index(drop=True)


def load_split(name):
    df = pd.read_csv(SPLIT_CSV)
    return df[df["split"] == name].reset_index(drop=True)


# ============================== YOLO ==============================

def to_yolo_lines(rec):
    w, h = rec["width"], rec["height"]
    return [f"{CLASSES.index(lab)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
            for (x1, y1, x2, y2), lab in zip(rec["boxes"], rec["labels"])]


def read_yolo_label(path, w, h):
    boxes, labels = [], []
    for line in Path(path).read_text().splitlines():
        c, xc, yc, bw, bh = line.split()
        xc, yc, bw, bh = float(xc) * w, float(yc) * h, float(bw) * w, float(bh) * h
        boxes.append([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2]); labels.append(CLASSES[int(c)])
    return boxes, labels


def write_data_yaml(yolo_dir):
    """data.yaml cho Ultralytics, 'path' theo máy đang chạy."""
    content = {"path": Path(yolo_dir).resolve().as_posix(), "train": "images/train", "val": "images/val",
               "test": "images/test", "names": dict(enumerate(CLASSES))}
    path = Path(yolo_dir) / "data.yaml"
    path.write_text(yaml.safe_dump(content, sort_keys=False))
    return path


@contextmanager
def working_dir(path):
    """Ultralytics tải weights vào thư mục hiện tại, chuyển tạm sang outputs/ cho gọn."""
    old = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


# ============================== Dataset cho Faster R-CNN ==============================

# Class và hàm cho DataLoader phải nằm ở cấp module: Windows chạy worker bằng spawn, cần pickle được chúng.

class MaskDataset(torch.utils.data.Dataset):
    """Đọc trực tiếp XML theo split. Nhãn 1 = with_mask, 2 = without_mask (0 = background).
    Khi train: lật ngang (p=0.5) và đổi sáng/tương phản (p=0.8)."""

    def __init__(self, split_df, train=False):
        self.df = split_df.reset_index(drop=True)
        self.train = train
        self.jitter = ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        rec = read_record(self.df.iloc[idx])
        img = Image.fromarray(load_image(rec["image_path"]))
        boxes = torch.tensor(rec["boxes"], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([CLASSES.index(l) + 1 for l in rec["labels"]], dtype=torch.int64)
        if self.train:
            if random.random() < 0.5:
                img = TF.hflip(img)
                boxes[:, [0, 2]] = img.width - boxes[:, [2, 0]]
            if random.random() < 0.8:
                img = self.jitter(img)
        return TF.to_tensor(img), {"boxes": boxes, "labels": labels}


def collate_fn(batch):
    return tuple(zip(*batch))


def seed_worker(worker_id):
    """Seed riêng cho từng worker của DataLoader để augmentation lặp lại được."""
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def build_frcnn(pretrained=True, max_detections=300):
    """fasterrcnn_resnet50_fpn, head 3 lớp (background + 2 lớp)."""
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None,
                                    weights_backbone=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, len(CLASSES) + 1)
    model.roi_heads.detections_per_img = max_detections
    return model


# ============================== Metric (chuẩn COCO, 101 điểm) ==============================
# preds: {image_id: (boxes Nx4, scores N, labels N)}, gts: {image_id: (boxes Mx4, labels M)}, nhãn 0-based.
# Đã đối chiếu với pycocotools: khớp tới 4 chữ số thập phân.

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)


def box_iou(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(2)
    area_a, area_b = (a[:, 2:] - a[:, :2]).prod(1), (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (area_a[:, None] + area_b[None] - inter + 1e-9)


def _ap101(recall, precision):
    if len(recall) == 0:
        return 0.0
    envelope = np.flip(np.maximum.accumulate(np.flip(np.concatenate([precision, [0.0]]))))
    idx = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.mean([envelope[i] if i < len(recall) else 0.0 for i in idx]))


def evaluate(preds, gts, conf_thr=0.25):
    """AP[lớp, ngưỡng IoU] ở IoU 0.5:0.95, P/R từng lớp tại conf_thr và IoU 0.5, đường PR ở IoU 0.5.
    mP, mR = trung bình các lớp (macro), mF1 = 2·mP·mR / (mP + mR)."""
    C = len(CLASSES)
    ap = np.zeros((C, len(IOU_THRESHOLDS)))
    out = {"pr": {}, "P": [], "R": []}
    for c in range(C):
        dets = sorted(((float(s), k, b) for k, (bs, ss, ls) in preds.items()
                       for b, s, l in zip(bs, ss, ls) if int(l) == c), key=lambda d: -d[0])
        gt_c = {k: np.asarray(g[0], float).reshape(-1, 4)[np.asarray(g[1]) == c] for k, g in gts.items()}
        n_gt = sum(len(v) for v in gt_c.values())
        scores = np.array([d[0] for d in dets])
        for t, thr in enumerate(IOU_THRESHOLDS):
            used = {k: np.zeros(len(v), bool) for k, v in gt_c.items()}
            tp = np.zeros(len(dets))
            for i, (_, k, b) in enumerate(dets):
                g = gt_c.get(k, np.zeros((0, 4)))
                if len(g) == 0:
                    continue
                ious = box_iou([b], g)[0]
                ious[used[k]] = -1
                j = int(np.argmax(ious))
                if ious[j] >= thr:
                    tp[i] = 1; used[k][j] = True
            ctp = np.cumsum(tp)
            recall = ctp / max(n_gt, 1)
            precision = ctp / np.maximum(np.arange(1, len(dets) + 1), 1)
            ap[c, t] = _ap101(recall, precision) if n_gt else np.nan
            if t == 0:
                out["pr"][c] = (recall, precision, scores)
                n = int((scores >= conf_thr).sum())
                out["P"].append(ctp[n - 1] / n if n else 0.0)
                out["R"].append(ctp[n - 1] / n_gt if n and n_gt else 0.0)
    out["AP"] = ap
    out["mAP50"], out["mAP50_95"] = float(np.nanmean(ap[:, 0])), float(np.nanmean(ap))
    out["mP"], out["mR"] = float(np.mean(out["P"])), float(np.mean(out["R"]))
    out["mF1"] = 2 * out["mP"] * out["mR"] / (out["mP"] + out["mR"]) if out["mP"] + out["mR"] else 0.0
    return out


def match_image(pred, gt_boxes, gt_labels, conf_thr=0.25, iou_thr=0.5):
    """Ghép trong 1 ảnh, có xét lớp. wrong_cls = lớp thật nếu dự đoán đúng vị trí nhưng sai lớp, ngược lại -1."""
    pb, ps, pl = pred
    keep = np.asarray(ps) >= conf_thr
    order = np.argsort(-np.asarray(ps)[keep])
    pb = np.asarray(pb, float).reshape(-1, 4)[keep][order]
    ps = np.asarray(ps)[keep][order]
    pl = np.asarray(pl).astype(int)[keep][order]
    gb, gl = np.asarray(gt_boxes, float).reshape(-1, 4), np.asarray(gt_labels).astype(int)
    ious = box_iou(pb, gb)
    gt_tp, pred_tp, wrong = np.zeros(len(gb), bool), np.zeros(len(pb), bool), np.full(len(pb), -1)
    for i in range(len(pb)):
        cand = np.where((gl == pl[i]) & ~gt_tp)[0]
        if len(cand) and ious[i, cand].max() >= iou_thr:
            j = cand[np.argmax(ious[i, cand])]
            pred_tp[i] = gt_tp[j] = True
    for i in np.where(~pred_tp)[0]:
        if len(gb) and ious[i].max() >= iou_thr and gl[np.argmax(ious[i])] != pl[i]:
            wrong[i] = gl[np.argmax(ious[i])]
    return {"pred_boxes": pb, "pred_scores": ps, "pred_labels": pl, "pred_tp": pred_tp, "wrong_cls": wrong,
            "gt_boxes": gb, "gt_labels": gl, "gt_tp": gt_tp}


def confusion_matrix(preds, gts, conf_thr=0.25, iou_thr=0.5):
    """(C+1)x(C+1): hàng = dự đoán, cột = thực tế, chỉ số cuối = background. Ghép theo IoU không xét lớp."""
    C = len(CLASSES)
    M = np.zeros((C + 1, C + 1), int)
    for k, (gb, gl) in gts.items():
        pb, ps, pl = preds[k]
        keep = np.asarray(ps) >= conf_thr
        pb, pl = np.asarray(pb, float).reshape(-1, 4)[keep], np.asarray(pl).astype(int)[keep]
        ious = box_iou(pb, gb)
        pairs = sorted(((ious[i, j], i, j) for i in range(len(pb)) for j in range(len(gb)) if ious[i, j] >= iou_thr),
                       reverse=True)
        used_p, used_g = set(), set()
        for _, i, j in pairs:
            if i not in used_p and j not in used_g:
                used_p.add(i); used_g.add(j); M[pl[i], int(gl[j])] += 1
        for i in set(range(len(pb))) - used_p:
            M[pl[i], C] += 1
        for j in set(range(len(gb))) - used_g:
            M[C, int(gl[j])] += 1
    return M


# ============================== Dự đoán ==============================

class Detector:
    """Giao diện chung: predict(ảnh RGB) -> (boxes xyxy, scores, labels 0-based)."""

    def __init__(self, kind, weights, imgsz=640, max_det=300):
        self.kind, self.imgsz, self.max_det = kind, imgsz, max_det
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if kind == "yolo":
            from ultralytics import YOLO
            self.model = YOLO(str(weights))
            self.n_params = sum(p.numel() for p in self.model.model.parameters())
        else:
            self.model = build_frcnn(pretrained=False, max_detections=max_det)
            self.model.load_state_dict(torch.load(weights, map_location="cpu"))
            self.model.roi_heads.score_thresh = 0.001
            self.model.to(self.device).eval()
            self.n_params = sum(p.numel() for p in self.model.parameters())

    def predict(self, image, conf=0.001):
        if self.kind == "yolo":
            r = self.model.predict(np.ascontiguousarray(image[..., ::-1]), conf=conf, iou=0.7, imgsz=self.imgsz,
                                   max_det=self.max_det, device=self.device, verbose=False)[0].boxes
            return r.xyxy.cpu().numpy(), r.conf.cpu().numpy(), r.cls.cpu().numpy().astype(int)
        with torch.no_grad():
            out = self.model([TF.to_tensor(image).to(self.device)])[0]
        keep = out["scores"] >= conf
        return (out["boxes"][keep].cpu().numpy(), out["scores"][keep].cpu().numpy(),
                out["labels"][keep].cpu().numpy() - 1)


def trained_models():
    """Các model đã train (có file weights trong outputs/): {tên: (loại, đường dẫn)}."""
    from config import OUT_DIR
    models = {name: ("yolo", OUT_DIR / f"{name}_best.pt") for name in ["yolov8n", "yolov8s"]}
    models["faster_rcnn"] = ("frcnn", OUT_DIR / "faster_rcnn_best.pt")
    return {k: v for k, v in models.items() if v[1].is_file()}


# ============================== Vẽ ==============================

def setup_plot_style(dpi=200):
    plt.rcParams.update({"savefig.dpi": dpi, "savefig.bbox": "tight", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                         "axes.axisbelow": True, "axes.titleweight": "bold", "font.size": 10})


def save_fig(fig, name):
    from config import ASSETS_DIR, DPI
    path = ASSETS_DIR / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    print("Đã lưu", path.relative_to(ASSETS_DIR.parent))


def draw_boxes(ax, image, boxes, labels, scores=None, title=None, styles=None):
    """Vẽ ảnh + bbox. styles[i] (tuỳ chọn): color, ls, text."""
    ax.imshow(image)
    for i, (b, lab) in enumerate(zip(boxes, labels)):
        st = styles[i] if styles else {}
        color = st.get("color", COLORS.get(lab, "#6a4ce2"))
        ax.add_patch(mpatches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, edgecolor=color,
                                        linewidth=1.8, linestyle=st.get("ls", "-")))
        text = st.get("text", lab if scores is None else f"{lab} {scores[i]:.2f}")
        ax.text(b[0], max(0, b[1] - 2), text, fontsize=6, color="white", va="bottom",
                bbox=dict(facecolor=color, edgecolor="none", pad=0.8))
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=8)


def class_legend(fig):
    fig.legend(handles=[mpatches.Patch(color=COLORS[c], label=c) for c in CLASSES],
               loc="lower center", ncol=len(CLASSES), frameon=False)
