# MaskCheck

Ứng dụng cục bộ phát hiện tình trạng đeo khẩu trang trên ảnh và video bằng checkpoint YOLOv8s + WIoU riêng lẻ. Giao diện mở trong trình duyệt, còn việc đọc tệp và suy luận diễn ra trên máy chạy ứng dụng.

## Chạy trên Windows

Mở **Chay MaskCheck.cmd**, hoặc chạy lệnh sau trong terminal VS Code tại thư mục `BuildApp`. Mở [giao diện MaskCheck](http://127.0.0.1:8765) nếu trình duyệt chưa tự mở.

```powershell
& ".\Chay MaskCheck.cmd"
```

Nếu cổng 8765 đã được dùng, thêm `--port 8766`. Giữ cửa sổ lệnh mở trong khi dùng app. Nhấn Ctrl+C để đóng máy chủ.

Terminal hiển thị đường dẫn **Tệp tạm** khi khởi động. Cấu hình máy nằm trong `.runtime/storage-root`, với một đường dẫn thư mục trên mỗi máy. Bạn cũng có thể chọn thư mục cho một lần chạy bằng `--storage-dir "D:\MaskCheck\Temp"`. Khi chưa cấu hình, app dùng thư mục tạm của hệ điều hành. Nút **Tải kết quả** lưu bản tải xuống theo thiết lập của trình duyệt.

Trong mục **Thiết bị nhận diện**, chọn **CPU** hoặc **GPU** trước khi chạy. CPU là mặc định để cả nhóm có thể dùng cùng cấu hình. Khi chọn GPU, app ưu tiên CUDA nếu PyTorch hỗ trợ, sau đó dùng DirectML nếu đã thiết lập. Nếu GPU chưa khả dụng, app hiển thị lỗi để bạn chủ động chọn CPU. Dòng kết quả hiển thị thiết bị thực tế.

### Cài đặt lại trên máy khác

Từ thư mục `BuildApp`, dùng Python 3.11 và giữ nguyên vị trí của thư mục trọng số trong dự án.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Checkpoint được đọc từ `../Train_CaiTien/yolov8s_WIoU/yolov8s_WIoU/weights/best.pt`. Trên Windows, có thể bổ sung DirectML vào môi trường Python hiện tại để dùng GPU DirectX 12.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
.\.venv\Scripts\python.exe prepare_gpu.py --adapter 0
```

Chỉ số adapter là thứ tự thiết bị DXGI, có thể khác theo máy. Lệnh xuất ONNX từ đúng checkpoint WIoU và lưu cấu hình GPU sau khi chạy thử thành công. Giao diện hiển thị thiết bị đang dùng khi xử lý video. OpenCV đọc khung và theo dõi, còn FFmpeg ghi WebM bằng preset thời gian thực. [Tài liệu DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)

Trên máy demo, **DirectML (GPU 1)** là RTX 5060 Laptop.

## Luồng trình bày

Khi so sánh CPU và GPU, chạy cùng video với cùng ngưỡng tin cậy. Ghi cả thời gian xử lý và số khung thực sự chạy YOLO, vì ứng dụng có thể giữ nhịp video bằng cách theo dõi bbox ở các khung xen giữa.

1. Chọn **Ảnh** rồi chọn **Dùng ảnh mẫu** hoặc kéo thả một tệp. Giữ confidence 0,35 và nhấn **Chạy nhận diện**. Đối chiếu ảnh gốc và ảnh kết quả, chỉ ra khung xanh `with_mask`, khung cam `without_mask` và điểm tin cậy. Có thể tải ảnh PNG.
2. Chuyển sang **Video**, chọn **Dùng video mẫu** để mở `video-cong-cong.mp4` rồi chạy. Ô kết quả hiển thị bbox, ID và tỷ lệ đeo khẩu trang theo khung đang xem. Khi xong, ô kết quả chuyển thành trình phát video và tỷ lệ tiếp tục cập nhật khi phát hoặc tua. Có thể phát âm thanh, tải WebM và tải CSV theo giây.
3. Quan sát FPS đầu ra, FPS nguồn và số khung thực sự chạy YOLO. Máy chủ giữ nhịp theo FPS nguồn khi đủ năng lực xử lý. Số giây xử lý theo nhịp video được tính từ khi có kết quả YOLO đầu tiên đến lúc đóng WebM. Thời gian tải tệp, nạp mô hình, dự đoán khung đầu và xuất CSV nằm ngoài số đo này.

Ảnh mẫu là ảnh số 813 thuộc tập Test VN, có hai khuôn mặt đeo khẩu trang và hai khuôn mặt không đeo khẩu trang theo nhãn gốc. Video mẫu là `video-cong-cong.mp4`, có cảnh chuyển động và âm thanh. Bản GitHub dùng đoạn mẫu 5 giây; các phép đo với 2.495 khung bên dưới thuộc clip gốc dùng trong thí nghiệm.

Trong lượt đo trên máy demo, clip có 2.495 khung tại 59,94 FPS. CPU xử lý trong 42,14 giây với 381 khung chạy YOLO. GPU xử lý trong 42,03 giây với 2.475 khung chạy YOLO. Tệp WebM kiểm tra giữ đủ 2.495 khung và có tiếng.

## Cách xử lý

- Đọc tệp → YOLOv8s + WIoU ở kích thước 512 → NMS không phân biệt lớp với IoU 0,50 → hiển thị kết quả. NMS giữ khung điểm cao hơn khi hai khung chồng lấn vượt ngưỡng, kể cả giữa hai nhãn.
- Trên video, YOLO chạy ở một luồng riêng, xử lý một yêu cầu tại một thời điểm. Khi mô hình bận, dùng optical flow để dịch chuyển bbox. Mỗi kết quả YOLO mới được căn lại theo chuyển động và ghép ID theo IoU ≥ 0,30. Cảnh cắt đặt lại các track đang hoạt động. Nhãn đổi khi có ba quan sát YOLO liên tiếp cùng xác nhận nhãn mới. Một người mới xuất hiện hoặc đổi trạng thái có thể được ghi nhận trễ vài khung.
- Máy chủ gửi ảnh JPEG và số lượng hai lớp trong cùng gói. Trình duyệt đổi tỷ lệ cùng lúc với khung đã vẽ. Ngay cả khi trình xem bỏ qua khung do tải máy hoặc giới hạn xem trước khoảng 30 FPS, WebM vẫn ghi mọi khung ở FPS nguồn. Khi phát lại, UI đối chiếu thời điểm khung với thống kê đã lưu. Trên video, nhãn `with mask` và `without mask` đi cùng ID và viền mảnh để ít che cảnh.
- Mỗi ID đóng góp một lượt ở mỗi giây có phát hiện. Nhãn của lượt lấy theo đa số frame đã làm ổn định, nếu hòa thì lấy nhãn ở frame quan sát cuối. Tỷ lệ toàn video bằng tổng lượt `with_mask` chia cho tổng lượt ID theo giây. Cùng một ID xuất hiện qua nhiều giây sẽ đóng góp nhiều lượt. Giây không có phát hiện hiển thị N/A. Cột `rate` trong CSV nằm trong [0, 1] hoặc để trống.
- Ảnh JPG/PNG/WebP tối đa 20 MB. Video MP4/WebM/MOV/AVI tối đa 100 MB và 5 phút, phụ thuộc codec giải mã của OpenCV. Khung dùng để nhận diện và xem trước có cạnh dài tối đa 960 px. Ứng dụng chuyển tọa độ bbox về khung gốc rồi ghi WebM/VP8 ở độ phân giải và FPS nguồn. Bitrate được đặt theo độ phân giải và FPS, nên tệp kết quả có thể lớn hơn. Nếu tệp nguồn có âm thanh, FFmpeg ghép track âm thanh đầu tiên và mã hóa sang Opus để nghe khi phát lại hoặc tải video kết quả. Video đầu vào có FPS cố định phù hợp nhất với nhịp xử lý theo chỉ số frame.
- Máy chủ chỉ nghe trên loopback và xử lý một tác vụ mỗi lần. Tệp đầu vào được xóa sau xử lý. Kết quả tải được trong một giờ khi máy chủ còn chạy. Tắt máy chủ bình thường sẽ xóa thư mục tạm.
