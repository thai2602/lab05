# Phân tích lỗi: yolov8n trên tập test (conf ≥ 0.25, IoU ≥ 0.5)

Tổng: TP = 573, FP = 104, FN = 30. Ảnh dự đoán đúng hoàn toàn: 72/128.

- **Mặt nhỏ:** recall với mặt < 32 px là 0.94 (n = 393), với mặt ≥ 32 px là 0.97 (n = 210).
- **Mất cân bằng lớp:** test có 500 mặt `with_mask` và 103 mặt `without_mask`; recall lần lượt 0.97 và 0.87. Có 11 dự đoán đúng vị trí nhưng sai lớp.
- **Ảnh nhiều người:** recall theo số mặt trong ảnh: 1: 1.00 (n = 46), 2-3: 0.98 (n = 49), 4-6: 0.93 (n = 169), ≥7: 0.95 (n = 339).
- **Ánh sáng:** recall theo độ sáng ảnh (tối / trung bình / sáng): 0.98 / 0.94 / 0.93.
- **Bị che khuất:** không đo được vì dữ liệu không gán nhãn che khuất; xem các ảnh FN trong `predictions_grid.png`.
- **FP:** 93 FP do nhận nhầm nền hoặc bbox lệch (IoU < 0.5), 11 FP do sai lớp.