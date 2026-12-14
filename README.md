# Lab 05 · Mask Wearing Detection

Phát hiện khuôn mặt và phân loại 2 lớp: `with_mask`, `without_mask`.
Dữ liệu: 853 ảnh PNG, nhãn Pascal VOC XML ([Kaggle: andrewmvd/face-mask-detection](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection)).
Lớp thừa `mask_weared_incorrect` được gộp vào `without_mask` (lý do ở notebook 01).

## Thư mục

```
lab05/
├── 01_data_eda.ipynb            EDA: phân bố lớp, kích thước bbox, số mặt/ảnh, ảnh mẫu
├── 02_preprocess.ipynb          chia 70/15/15, chuyển sang YOLO, kiểm tra nhãn, Dataset Faster R-CNN
├── 03_train_yolo.ipynb          train YOLOv8n (thêm YOLOv8s nếu muốn)
├── 04_train_faster_rcnn.ipynb   train Faster R-CNN ResNet50-FPN (không bắt buộc)
├── 05_evaluate.ipynb            so sánh các mô hình trên tập test
├── 06_inference_analysis.ipynb  dự đoán, lưới ảnh đúng/sai, phân tích lỗi
├── config.py                    toàn bộ cấu hình (seed, đường dẫn, siêu tham số)
├── utils.py                     hàm dùng chung (đọc XML, chia tập, metric, vẽ bbox, ...)
├── data/                        images/*.png + annotations/*.xml
├── new_images/                  ảnh ngoài để thử ở notebook 06 (có thể để trống)
├── report_assets/               hình và bảng CSV để đưa vào báo cáo
└── outputs/                     file sinh ra khi chạy: split.csv, yolo_dataset/, weights, runs/
```

## Cách chạy

1. `pip install -r requirements.txt`
2. Chạy lần lượt các notebook 01 → 06. Muốn đổi tham số thì sửa `config.py`.
3. Muốn chạy thử nhanh toàn bộ (1–2 epoch) thì đặt `QUICK_RUN = True` trong `config.py`. Số liệu khi đó **không** dùng cho báo cáo.

Chạy trên **Colab**: tải cả thư mục `lab05` lên Google Drive, rồi ở ô đầu notebook chạy

```python
from google.colab import drive; drive.mount("/content/drive")
%cd /content/drive/MyDrive/lab05
```

Trên **Kaggle**: sửa `DATA_DIR` trong `config.py` thành đường dẫn dataset (`/kaggle/input/...`).

## Ghi chú

- Seed 42 cho chia tập và huấn luyện.
- Notebook 05 tính metric cho mọi mô hình bằng cùng một hàm (`utils.evaluate`, chuẩn COCO).
- Mọi số liệu trong `report_assets/` đều sinh ra từ lần chạy thật của notebook.
