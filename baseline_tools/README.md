# Chạy lại TN1 trên GPU máy

Hai script dùng checkpoint mix đã huấn luyện, không huấn luyện lại và không thay đổi kết quả Kaggle gốc.

- `evaluate_models.py`: nạp 10 checkpoint Ori/Aug, đánh giá validation rồi hai tập test, bổ sung AP từng lớp cho YOLOv5m và xuất cùng cấu trúc JSON cho tất cả model.
- `benchmark_models.py`: nạp toàn bộ checkpoint và đo tham số, độ trễ, FPS trên cùng GPU, precision, bộ ảnh và phạm vi xử lý.

Môi trường CUDA đã kiểm tra trên máy: `C:\Users\BaoPhuc\.conda\envs\genai_gpu\python.exe`.

```powershell
$gpuPython = 'C:\Users\BaoPhuc\.conda\envs\genai_gpu\python.exe'
& $gpuPython -u baseline_tools\evaluate_models.py
& $gpuPython -u baseline_tools\benchmark_models.py --precision fp32 --images 100 --warmup 30 --rounds 3
```

Chạy từ thư mục `E:\TGMT\MaskCheck`, hoặc mở thư mục này bằng VS Code. Các script tự xác định workspace từ vị trí file.

Để chỉ chạy phần AP thiếu:

```powershell
& $gpuPython -u baseline_tools\evaluate_models.py --models yolov5m_ori yolov5m_aug
```

Kết quả được lưu vào `baseline_results/common_eval` và `baseline_results/common_benchmark`. Script đánh giá giữ các model đã hoàn thành; dùng `--force` để tính lại. Chạy toàn bộ trước khi dùng `summary.json` để có đủ 10 model.

## Giao thức chất lượng

- Chỉ các thư mục model chứa `mix` được chọn. Ori dùng `MaskCheck_Dataset_Final`; Aug dùng `MaskCheck_Augmented`.
- Validation/test của hai bộ đã được kiểm tra giống nhau theo tên và SHA-256 của ảnh/nhãn.
- FP32, batch 1, đầu vào ngoài 512, confidence sàn 0.001, NMS cùng lớp IoU 0.60, tối đa 300 dự đoán/ảnh.
- AP dùng cùng thuật toán ghép theo confidence giảm dần, cùng lớp, một-một tại các ngưỡng IoU 0.50 đến 0.95. AP tích phân precision envelope tại 101 điểm recall, cùng công thức Ultralytics.
- P/R/F1 là macro của hai lớp. Mỗi model được chọn ngưỡng confidence trên 1.000 giá trị 0.001–0.999 bằng macro-F1 validation; test không tham gia chọn ngưỡng.
- Không trộn chỉ số này với chỉ số đánh giá gốc vốn khác NMS, tiền xử lý, phiên bản thư viện và thuật toán ghép.
- YOLO dùng letterbox vuông 512. SSDLite giữ tiền xử lý đã dùng khi train: resize ngoài 512, sau đó transform nội bộ của torchvision về 320. Kích thước thực được ghi rõ, không gọi SSD là mạng chạy ở 512.
- Đường dẫn và hash checkpoint, phiên bản thư viện, GPU, protocol và dự đoán từng ảnh đều được lưu để kiểm tra lại.

## Giao thức tốc độ

- Cùng RTX 5060 Laptop GPU, batch 1, FP32 mặc định, tắt TF32, 4 luồng CPU.
- Cùng 100 ảnh validation lấy đều theo danh sách đã sắp xếp, 30 lượt warmup và 3 vòng đo; đảo thứ tự model ở vòng lẻ để giảm ảnh hưởng thứ tự chạy.
- Mọi model benchmark tại confidence 0.25, NMS IoU 0.60, max_det 300. Như vậy chi phí hậu xử lý không bị thay đổi do ngưỡng calibration khác nhau.
- `preloaded_inference`: tensor GPU đã sẵn sàng → model, decode và NMS. Đây không phải forward thô; SSD và YOLO đều bao gồm hậu xử lý.
- `image_pipeline`: đọc/giải mã ảnh → tiền xử lý → chuyển GPU → model → decode/NMS → box về CPU. Không vẽ, lưu ảnh hoặc giải mã video. Bộ nhớ đệm file đã ấm.
- Bảng Word dùng FPS pipeline ảnh để so sánh cùng phạm vi; CSV còn ghi FPS inference, trung vị và p95.
- Báo cáo số tham số sau fuse và trước fuse. Các YOLO được fuse; SSDLite giữ dạng torchvision ban đầu.
- Kết quả không phải FPS video hay so sánh kiến trúc ở cùng độ phân giải nội bộ: SSD giữ 320 như đã train.

## Nguồn mã YOLOv5

`vendor/MaskCheck_YOLOv5_Custom` được giải nén từ gói tái lập đi kèm YOLOv5m Original trong workspace. Không tải model hoặc thay thế trọng số. Mã này giữ giấy phép upstream trong thư mục vendor. Hàm nạp checkpoint có ánh xạ `PosixPath`/`pathlib._local` để đọc checkpoint Kaggle Python 3.13 trên Windows Python 3.11.
