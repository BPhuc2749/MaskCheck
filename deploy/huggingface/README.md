---
title: MaskCheck
emoji: 😷
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.49.1
python_version: 3.12.12
app_file: app.py
pinned: false
short_description: Face mask detection with YOLOv8s + WIoU
tags:
  - object-detection
  - computer-vision
  - yolov8
  - zerogpu
---

# MaskCheck

Dự án nhóm phát hiện tình trạng đeo khẩu trang từ ảnh và video bằng **YOLOv8s + WIoU**.

| Tập kiểm thử | Ảnh | Bounding box | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|
| Test Kaggle | 123 | 532 | 91,04% | 61,77% |
| Test Việt Nam | 136 | 566 | 89,64% | 50,63% |

Mô hình có hai lớp `with_mask` và `without_mask`. Trong chuẩn hóa nhãn, trường hợp đeo sai cách được gộp vào `without_mask`; không có lớp đeo sai cách riêng.

## Thử demo

- Chọn ảnh mẫu hoặc tải JPG/PNG/WebP tối đa 20 MB, điều chỉnh confidence rồi bấm nhận diện.
- Video: MP4/WebM/MOV/AVI tối đa 30 MB và 20 giây. Bản online giới hạn đầu ra ở 15 FPS, cạnh dài tối đa 960 px để phù hợp tài nguyên chia sẻ. Có thể tải video WebM và CSV theo giây.
- Mỗi ID được tính một lượt trong mỗi giây có phát hiện; tổng lượt video không phải số người duy nhất.

Space dùng **Gradio SDK với ZeroGPU**, không dùng Docker. Có thể cần chờ hàng đợi hoặc khởi động lại khi Space đang ngủ; thời lượng GPU phụ thuộc hạn mức của Hugging Face.

## Mô hình và triển khai

Checkpoint SHA-256:

```text
6ab208a780907bf47e605cb69ad01477f8f6c75782b31edc4492e6557d876c28
```

Mã xử lý được dùng lại từ bản ứng dụng Python của MaskCheck. Kết quả không được dùng để nhận dạng danh tính hoặc làm kết luận y tế. Tệp upload/kết quả được lưu tạm, tự dọn theo phiên và thời hạn cache; không xây dựng bộ dữ liệu từ tệp người dùng.

Các thành phần Ultralytics YOLO, PyTorch, OpenCV, Gradio, ONNX/FFmpeg và dữ liệu nguồn tuân theo giấy phép tương ứng. Thông tin Ultralytics: https://www.ultralytics.com/license.
