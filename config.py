"""Cấu hình chung cho 6 notebook. Sửa ở đây rồi chạy lại notebook."""
from pathlib import Path

SEED = 42
QUICK_RUN = False          # True: chạy thử nhanh (1-2 epoch), số liệu không dùng cho báo cáo

# ----- Đường dẫn -----
PROJECT_DIR = Path(__file__).resolve().parent
def _find_data_dir():
    """Thư mục chứa images/ + annotations/. Kaggle: tự tìm trong /kaggle/input, máy local: ./data."""
    kaggle = Path("/kaggle/input")
    if kaggle.exists():
        for ann in sorted(kaggle.rglob("annotations")):
            if ann.is_dir() and (ann.parent / "images").is_dir():
                return ann.parent
    return PROJECT_DIR / "data"


DATA_DIR = _find_data_dir()                    # images/*.png + annotations/*.xml
NEW_IMAGES_DIR = PROJECT_DIR / "new_images"    # ảnh mới cho notebook 06 (có thể trống)
ASSETS_DIR = PROJECT_DIR / "report_assets"     # hình + bảng CSV cho báo cáo
OUT_DIR = PROJECT_DIR / "outputs"              # file sinh ra khi chạy: split, dataset YOLO, weights, log
SPLIT_CSV = OUT_DIR / "split.csv"
YOLO_DIR = OUT_DIR / "yolo_dataset"

# ----- Lớp -----
CLASSES = ["with_mask", "without_mask"]
INCORRECT_MASK_POLICY = "merge"   # mask_weared_incorrect: "merge" -> without_mask, "drop" -> bỏ bbox
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.70, 0.15, 0.15
DPI = 200

# ----- 03: YOLOv8 -----
YOLO_MODELS = ["yolov8n"]         # thêm "yolov8s" để so sánh n với s (khi bỏ notebook 04)
YOLO_HYP = dict(
    epochs=80, patience=25, imgsz=640, batch=16, optimizer="auto", lr0=0.01, workers=2, deterministic=True,
    fliplr=0.5, degrees=5.0, translate=0.1, scale=0.5, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
    mosaic=1.0, close_mosaic=10,
)

# ----- 04: Faster R-CNN -----
FRCNN = dict(
    epochs=25, batch_size=4, lr=0.005, momentum=0.9, weight_decay=1e-4,
    lr_milestones=[17, 22], num_workers=2,       # Windows bị treo thì đặt num_workers=0
    max_detections=300,                          # mặc định 100 < số mặt tối đa trong 1 ảnh (115)
)

# ----- 05, 06: đánh giá -----
CONF_THR = 0.25     # ngưỡng cho P/R/F1, confusion matrix, hình dự đoán
IOU_THR = 0.5
EVAL_IMGSZ = YOLO_HYP["imgsz"]

if QUICK_RUN:
    YOLO_HYP.update(epochs=2, patience=0, imgsz=320, batch=4)
    EVAL_IMGSZ = 320
    FRCNN.update(epochs=1, batch_size=2, lr_milestones=[1, 2])

for _d in (ASSETS_DIR, OUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
