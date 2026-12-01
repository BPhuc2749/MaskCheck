# MaskCheck — Face Mask Detection

**Dự án nhóm về Computer Vision**, xây dựng hệ thống phát hiện tình trạng đeo khẩu trang từ ảnh và video. Dự án xử lý dữ liệu Kaggle và ảnh thực tế Việt Nam, so sánh năm baseline trên ba bộ dữ liệu, khảo sát các cải tiến YOLOv8s và triển khai ứng dụng demo.

**YOLOv8s + WIoU** được chọn cho demo, đạt **91,04% mAP@50 trên Test Kaggle** và **89,64% trên Test Việt Nam**.

## Demo online

**[Thử MaskCheck trên Hugging Face](https://huggingface.co/spaces/BPhuc/maskcheck)** — [Mở trực tiếp ứng dụng](https://bphuc-maskcheck.hf.space)

Chọn ảnh/video mẫu hoặc tải tệp, giữ confidence **35%** rồi bấm nhận diện. Có thể tải ảnh PNG, video WebM và CSV thống kê. Ảnh mẫu có **4 khuôn mặt: 2 đeo, 2 không đeo khẩu trang**.

Bản online dùng **Gradio + ZeroGPU**: ảnh tối đa **20 MB**, video tối đa **30 MB/20 giây**, đầu ra tối đa **15 FPS**, cạnh dài **960 px**. Lượt chạy có thể cần chờ Space khởi động hoặc hàng đợi.

## Công nghệ và chức năng

- **Mô hình:** Python, PyTorch, Torchvision, Ultralytics YOLO.
- **Dữ liệu:** NumPy, OpenCV, Jupyter Notebook; gán nhãn bằng Roboflow.
- **Ứng dụng:** HTML/CSS/JavaScript ở bản local; Gradio trên Hugging Face; Docker cho bản local CPU.
- **Ảnh/video:** bounding box, nhãn, confidence, ghép ID theo IoU và thống kê theo giây; optical flow ở bản local, FFmpeg để xuất video/âm thanh.
- **Phân tích:** mAP, Precision/Recall/F1, FPS, Grad-CAM, Deletion/Insertion và TP/FP/FN.

## Dữ liệu và tiền xử lý

### Nguồn và chuẩn hóa nhãn

Dữ liệu gồm [Face Mask Detection](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection) trên Kaggle và **MaskCheck Collection** do nhóm xây dựng, gồm 602 ảnh thực địa và 300 khung hình trích từ video. Quy mô sau chuẩn hóa nhãn, trước làm sạch cuối:

| Nguồn | Số ảnh | BBox with_mask | BBox without_mask | Tổng bbox |
| --- | ---: | ---: | ---: | ---: |
| FaceMaskDetection | 853 | 3.232 | 840 | 4.072 |
| MaskCheck_Collection | 902 | 1.410 | 2.662 | 4.072 |
| Tổng cộng | 1.755 | 4.642 | 3.502 | 8.144 |

Một ảnh có thể chứa nhiều **bounding box (bbox)**. Nhãn được chuyển sang YOLO TXT, tọa độ chuẩn hóa `[0, 1]`, với `0: with_mask` và `1: without_mask`. Nhóm gộp 123 bbox đeo sai cách của Kaggle vào 717 bbox không đeo, tạo **840 bbox `without_mask`**.

Chia riêng từng nguồn theo **Train/Validation/Test = 70/15/15**, seed **42**, dùng hoán đổi ảnh để giảm lệch phân bố lớp theo bbox rồi gộp các tập tương ứng. Sau làm sạch cuối, loại 5 cặp ảnh–nhãn ở Kaggle Validation và 5 cặp ở Kaggle Test; Mix Ori còn **1.745 ảnh/8.040 bbox**.

### Ba bộ dữ liệu

- **Mix Ori:** dữ liệu hỗn hợp gốc — `MaskCheck_Dataset_Final`.
- **Mix Aug:** dữ liệu hỗn hợp tăng cường — `MaskCheck_Augmented`.
- **Kaggle Aug:** chỉ dùng Kaggle cho Train/Validation — `FaceMaskDetection_Kaggle_Augmented`.

**Train:**

| Cấu hình | Số ảnh | BBox with_mask | BBox without_mask | Tổng bbox |
|---|---:|---:|---:|---:|
| Mix Ori | 1.228 | 3.288 | 2.468 | 5.756 |
| Mix Aug | 1.852 | 4.142 | 4.000 | 8.142 |
| Kaggle Aug | 1.163 | 2.951 | 2.472 | 5.423 |

**Validation và hai Test:**

| Tập | Số ảnh | BBox with_mask | BBox without_mask | Tổng bbox |
|---|---:|---:|---:|---:|
| Validation của Mix Ori/Mix Aug | 258 | 654 | 532 | 1.186 |
| Validation của Kaggle Aug | 123 | 431 | 111 | 542 |
| Test Kaggle — chung cho ba cấu hình | 123 | 416 | 116 | 532 |
| Test VN — chung cho ba cấu hình | 136 | 196 | 370 | 566 |

**Tổng mỗi cấu hình, gồm Train, Validation và hai Test:**

| Cấu hình | Số ảnh | BBox with_mask | BBox without_mask | Tổng bbox |
|---|---:|---:|---:|---:|
| Mix Ori | 1.745 | 4.554 | 3.486 | 8.040 |
| Mix Aug | 2.369 | 5.408 | 5.018 | 10.426 |
| Kaggle Aug | 1.545 | 3.994 | 3.069 | 7.063 |

Các cấu hình dùng chung Test và có ảnh tăng cường từ ảnh gốc; không cộng ba tổng trên để tính số ảnh độc lập của dự án. Test VN không dùng trong Train/Validation của Kaggle Aug.


Chỉ tăng cường **Train**, giữ nguyên Validation/Test. Tám phép biến đổi gồm tăng/giảm sáng Gamma, Sunlight Flare, bóng đổ mạnh, Vignette, CLAHE, nhiễu Gaussian và nhiễu muối–tiêu; giữ nguyên hình học và nhãn bbox.

Mix Aug thêm **624 ảnh**, tăng tỷ lệ bbox `without_mask` từ **42,88% lên 49,13%**. Kaggle Aug thêm **566 ảnh** vào Train Kaggle gốc 597 ảnh, đạt tỷ lệ **54,42% with_mask / 45,58% without_mask**.

## Thiết kế thí nghiệm

| Thí nghiệm | Mục đích | Cách thực hiện |
|---|---|---|
| **TN1 — Baseline trên dữ liệu hỗn hợp** | So sánh kiến trúc và tác động augmentation | Năm baseline × Mix Ori/Mix Aug; đánh giá trên cả hai Test |
| **TN2 — Baseline chỉ học từ Kaggle** | Khảo sát chênh lệch giữa nguồn Kaggle và Việt Nam, ảnh hưởng của dữ liệu sát bối cảnh triển khai | Năm baseline trên Kaggle Aug, đối chiếu với Mix Aug trên cùng hai Test |
| **TN3 — Cải tiến YOLOv8s** | Khảo sát chất lượng, chi phí và tác động của từng thành phần | Bốn cải tiến riêng và năm tổ hợp, lấy YOLOv8s Mix Aug làm mốc |
| **TN4 — Giải thích mô hình** | Đánh giá vùng ảnh tác động đến dự đoán và độ trung thực của heatmap | Grad-CAM trên sáu ví dụ; Deletion/Insertion qua 11 mức, đối chứng ngẫu nhiên |
| **TN5 — Phân tích trường hợp khó** | Xác định dạng lỗi và định hướng cải thiện | Tổng hợp TP/FP/FN trên Test VN, đối chiếu năm baseline trên các ảnh lỗi chung |

Huấn luyện dùng pretrained COCO; checkpoint chọn theo **Validation mAP@50**, confidence chọn bằng macro-F1 trên Validation rồi khóa khi chạy Test. Test không tham gia chọn checkpoint/siêu tham số. Môi trường huấn luyện chính: **Kaggle, 2 × Tesla T4 16 GB**.

## Kết quả TN1–TN2: năm baseline trên ba bộ dữ liệu

Năm kiến trúc × ba bộ dữ liệu tạo **15 cấu hình baseline**. Hai bảng dưới là **mAP@50 (%)**.

### Test Kaggle — 123 ảnh, 532 bbox

| Mô hình | Mix Ori | Mix Aug | Kaggle Aug |
| --- | ---: | ---: | ---: |
| YOLOv5s | 89,72 | 89,93 | 89,00 |
| YOLOv5m | 92,27 | 91,12 | 89,62 |
| YOLOv8s | 90,92 | 88,62 | 88,80 |
| YOLOv8m | 92,74 | 91,22 | 87,66 |
| SSDLite MobileNetV3 | 50,73 | 52,03 | 45,92 |

### Test Việt Nam — 136 ảnh, 566 bbox

| Mô hình | Mix Ori | Mix Aug | Kaggle Aug |
| --- | ---: | ---: | ---: |
| YOLOv5s | 88,09 | 86,13 | 43,63 |
| YOLOv5m | 89,74 | 88,96 | 52,59 |
| YOLOv8s | 88,35 | 89,03 | 45,64 |
| YOLOv8m | 89,02 | 88,52 | 47,37 |
| SSDLite MobileNetV3 | 57,83 | 60,22 | 32,34 |

- **Augmentation phụ thuộc kiến trúc/tập test:** YOLOv8s Mix Aug tăng **0,68 điểm** trên Test VN nhưng giảm **2,30 điểm** trên Test Kaggle so với Mix Ori.
- **Dữ liệu Việt Nam cải thiện khả năng tổng quát hóa:** Mix Aug tăng **27,88–43,39 điểm mAP@50 trên Test VN** so với Kaggle Aug. Với YOLOv8s: **45,64% → 89,03%**. Hai cấu hình khác quy mô Train/Validation, nên không quy toàn bộ chênh lệch cho một nguyên nhân duy nhất.
- **YOLOv8s** được chọn làm nền cải tiến nhờ cân bằng chất lượng, tốc độ và số tham số; trên Mix Aug, YOLOv8m dẫn đầu Test Kaggle còn YOLOv8s dẫn đầu Test VN.

### Tốc độ baseline trên Mix Aug

| Mô hình | Tham số (triệu) | mAP@50 Kaggle (%) | mAP@50 VN (%) | FPS pipeline ảnh |
| --- | ---: | ---: | ---: | ---: |
| YOLOv5s | 7,02 | 89,93 | 86,13 | 79,94 |
| YOLOv5m | 20,86 | 91,12 | 88,96 | 58,46 |
| YOLOv8s | 11,13 | 88,62 | 89,03 | 73,81 |
| YOLOv8m | 25,84 | 91,22 | 88,52 | 44,61 |
| SSDLite MobileNetV3 | 2,22 | 52,03 | 60,22 | 47,97 |

Benchmark trên **Windows, RTX 5060 Laptop GPU**, FP32, batch 1, 100 ảnh, 30 lượt warmup, 3 vòng đo. FPS pipeline ảnh gồm đọc ảnh, tiền xử lý, chuyển GPU, suy luận, decode/NMS và đưa box về CPU; không gồm vẽ/lưu hoặc xử lý video.

## Kết quả TN3: cải tiến YOLOv8s trên Mix Aug

**WIoU** điều chỉnh loss hồi quy bbox; **CA** bổ sung attention có thông tin vị trí; **P2** khảo sát mặt nhỏ với đặc trưng phân giải cao; **BiFPN** hợp nhất đặc trưng đa tỉ lệ bằng trọng số học được. Bốn cải tiến riêng và năm tổ hợp đều được đối chiếu với **YOLOv8s Mix Aug**:

| Cấu hình | mAP@50 KG (%) | mAP@50 VN (%) | mAP@50–95 KG (%) | mAP@50–95 VN (%) | FPS pipeline ảnh |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv8s Mix Aug | 88,62 | 89,03 | 60,53 | 50,14 | 32,23 |
| WIoU | 91,04 | 89,64 | 61,77 | 50,63 | 33,05 |
| CA | 91,69 | 88,18 | 62,42 | 48,38 | 32,36 |
| P2 | 90,02 | 89,50 | 58,64 | 49,85 | 31,56 |
| BiFPN | 89,94 | 89,16 | 59,45 | 47,97 | 32,17 |
| CA + WIoU | 90,56 | 88,23 | 61,88 | 49,10 | 32,63 |
| P2 + WIoU | 90,91 | 87,20 | 60,72 | 48,63 | 30,58 |
| BiFPN + WIoU | 90,67 | 89,17 | 60,84 | 49,73 | 32,28 |
| P2 + CA | 90,09 | 89,99 | 60,79 | 51,19 | 31,19 |
| P2 + CA + WIoU | 92,03 | 88,91 | 62,08 | 49,36 | 30,60 |

Bảng này đo tốc độ **cùng lượt trên WSL2/Linux, RTX 5060 Laptop GPU**, FP32, batch 1, 100 ảnh, 30 warmup và 3 vòng. Không so trực tiếp FPS với lượt baseline Windows ở trên.

**P2 + CA + WIoU** đạt mAP@50 cao nhất trên Test Kaggle (**92,03%**); **P2 + CA** cao nhất trên Test VN (**89,99%**). Nhóm chọn **WIoU riêng lẻ** cho demo vì tăng cả hai chỉ số mAP trên cả hai Test, giữ khoảng **11,13 triệu tham số** và đạt **33,05 FPS pipeline ảnh**.

**Chi tiết mô hình YOLOv8s + WIoU:**

| Tập test | Precision (%) | Recall (%) | Macro-F1 (%) | mAP@50 (%) | mAP@50–95 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kaggle | 91,80 | 81,97 | 86,52 | 91,04 | 61,77 |
| Việt Nam | 90,81 | 80,82 | 85,41 | 89,64 | 50,63 |

So với baseline, WIoU tăng **2,42 điểm mAP@50 trên Kaggle** và **0,61 điểm trên VN**. Trên VN, Recall giảm 0,58 điểm và F1 giảm khoảng 0,01 điểm; các chỉ số không cùng tăng.

**Giao thức chất lượng:** YOLO letterbox 512 × 512, batch 1, FP32; AP dùng confidence sàn 0.001, NMS cùng lớp IoU 0.60, tối đa 300 dự đoán/ảnh. mAP@50–95 lấy trung bình tại IoU 0.50–0.95, bước 0.05; P/R/F1 là macro hai lớp. SSDLite giữ transform nội bộ 320 theo cấu hình huấn luyện.

## Kết quả TN4–TN5: giải thích và phân tích lỗi

**Grad-CAM:** khảo sát sáu ví dụ đúng/sai bằng Deletion/Insertion qua 11 mức che/khôi phục. Faithfulness `F = [(1 − Deletion AUC) + Insertion AUC] / 2` đạt trung bình **0,5356**, so với **0,4885** của đối chứng ngẫu nhiên; **4/6** ví dụ vượt đối chứng. Trực quan có 1 phù hợp, 4 phù hợp một phần, 1 chưa phù hợp; phạm vi mẫu còn nhỏ.

**Phân tích lỗi trên Test VN:** năm baseline Mix Aug, 136 ảnh/566 GT. TP ghép đúng lớp một–một với GT tại IoU ≥ 0,50; FP là dự đoán không ghép đúng, FN là GT bị bỏ sót.

| Mô hình | TP | FP | FN | FN/GT | Số ảnh có lỗi |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv5s | 437 | 39 | 129 | 22,8% | 65 |
| YOLOv5m | 468 | 59 | 98 | 17,3% | 66 |
| YOLOv8s | 463 | 49 | 103 | 18,2% | 64 |
| YOLOv8m | 473 | 65 | 93 | 16,4% | 67 |
| SSDLite MobileNetV3 | 305 | 92 | 261 | 46,1% | 102 |

Lỗi điển hình gồm mặt nhỏ/cảnh đông, che khuất/góc nghiêng, phát hiện dư và đồng thời FP/FN. Hướng cải thiện là bổ sung dữ liệu khó, rà soát nhãn và đánh giá AP/Recall theo kích thước bbox, mức che khuất.

## Cài đặt và chạy checkpoint

Mở PowerShell tại **thư mục gốc repo**. Demo chỉ cần checkpoint và ảnh/video đầu vào, không cần tải toàn bộ dataset.

### 1. Tải model

```powershell
$modelDir = 'Train_CaiTien\yolov8s_WIoU\yolov8s_WIoU\weights'
New-Item -ItemType Directory -Force -Path $modelDir | Out-Null
Invoke-WebRequest -Uri 'https://huggingface.co/spaces/BPhuc/maskcheck/resolve/main/weights/best.pt' -OutFile "$modelDir\best.pt"
```

SHA-256 của checkpoint:

```text
6ab208a780907bf47e605cb69ad01477f8f6c75782b31edc4492e6557d876c28
```

### 2. Chạy bằng Python trên Windows

Yêu cầu **Python 3.11**:

```powershell
py -3.11 -m venv BuildApp/.venv
.\BuildApp\.venv\Scripts\python.exe -m pip install -r requirements.txt
& '.\BuildApp\Chay MaskCheck.cmd'
```

Mở **[http://127.0.0.1:8765](http://127.0.0.1:8765)**; nhấn **Ctrl+C** để dừng. Chọn ảnh/video mẫu, giữ confidence 35% rồi chạy nhận diện. Requirements mặc định dùng CPU; thiết lập GPU được mô tả trong [hướng dẫn ứng dụng](BuildApp/README.md).

### Hoặc chạy bằng Docker

Sau khi tải checkpoint, với **Docker Desktop chạy Linux containers**:

```powershell
docker compose up --build -d
```

Mở **[http://127.0.0.1:8765](http://127.0.0.1:8765)**. Container dùng CPU; dừng bằng `docker compose down`. Nếu bản Python đang dùng cổng 8765, dừng phiên đó trước khi chạy Docker.

## Cấu trúc chính

```text
MaskCheck/
├── README.md
├── requirements.txt
├── Dockerfile / compose.yaml / .dockerignore
├── BuildApp/              # Ứng dụng Python và giao diện HTML/CSS/JavaScript
├── Train_Baseline/        # Notebook/script và cấu hình baseline
├── Train_CaiTien/         # Notebook/script và cấu hình cải tiến
├── baseline_tools/        # Đánh giá và benchmark
├── baseline_results/      # Chỉ số và biểu đồ chọn lọc
├── Grad-cam-new/          # Phân tích Grad-CAM
├── deploy/huggingface/    # Mã demo Gradio
└── *.ipynb                # Phân tích, chia dữ liệu, augmentation và chuyển nhãn
```

Dataset đầy đủ, môi trường Python, tệp tạm và checkpoint không lưu trong Git. Model demo được phân phối qua Hugging Face. Huấn luyện lại dùng notebook/cấu hình tương ứng; xem [hướng dẫn đánh giá](baseline_tools/README.md) để tái lập baseline. Requirements của ứng dụng không thay thế môi trường train cho mọi kiến trúc.

## Giới hạn

- Mô hình chỉ có hai lớp; đeo sai cách được gộp vào `without_mask`. Mặt nhỏ, che khuất và điều kiện ánh sáng khó vẫn có thể bị bỏ sót.
- ID dùng theo dõi ngắn hạn, không phải nhận dạng danh tính. Thống kê video tính **lượt ID theo giây**, không phải số người duy nhất; không có phát hiện thì tỷ lệ N/A.
- Bản local nhận ảnh tối đa 20 MB/khoảng 8,3 megapixel, video tối đa 100 MB/5 phút và hỗ trợ CPU/GPU. Bản online giới hạn video như phần demo; cả hai chưa cung cấp webcam trực tiếp.
- FPS pipeline ảnh, FPS suy luận và tốc độ xuất video là các phạm vi đo khác nhau; không thay thế cho nhau.

## Nhóm thực hiện và ghi nhận

MaskCheck là **dự án nhóm**. Dự án sử dụng Ultralytics YOLO, PyTorch/Torchvision, OpenCV, Gradio, ONNX Runtime và FFmpeg. Giữ [giấy phép mã YOLOv5 đi kèm](baseline_tools/vendor/MaskCheck_YOLOv5_Custom/LICENSE) và tuân theo [giấy phép Ultralytics](https://www.ultralytics.com/license) cùng giấy phép dữ liệu/thư viện tương ứng.
