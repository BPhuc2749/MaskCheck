# Chạy MaskCheck bằng Docker và Hugging Face

Hai bản triển khai dùng cùng checkpoint YOLOv8s + WIoU:

- **Docker trên máy:** giao diện HTML/CSS/JavaScript của `BuildApp`, chạy CPU.
- **Hugging Face:** [BPhuc/maskcheck](https://huggingface.co/spaces/BPhuc/maskcheck), **Gradio SDK + ZeroGPU**, không dùng Docker và không yêu cầu chọn phần cứng trả phí.

## 1. Docker trên máy

Yêu cầu Docker Desktop đang chạy Linux containers. Từ thư mục gốc repo:

```powershell
docker compose up --build -d
docker compose ps
```

Mở http://127.0.0.1:8765. Container có healthcheck `/api/health`, chạy bằng user không phải root, giới hạn 2 CPU và 3 GB RAM. Giao diện mặc định dùng CPU; image này không đóng gói CUDA hoặc DirectML.

Xem log và dừng:

```powershell
docker compose logs -f
docker compose down
```

Nếu cổng 8765 đang được bản Python sử dụng, hãy dừng phiên đó bằng Ctrl+C trước khi chạy Docker. Không cần giữ bản Python chạy cùng container.

`requirements.txt` ở gốc cài môi trường CPU cho Python 3.11. `.dockerignore` chỉ đưa mã runtime, web, hai tệp mẫu và checkpoint vào build context; không đưa dataset, `.venv`, `.runtime`, token hoặc React vào image.

Docker cần checkpoint tại:

```text
Train_CaiTien/yolov8s_WIoU/yolov8s_WIoU/weights/best.pt
```

Tải từ [checkpoint của Space](https://huggingface.co/spaces/BPhuc/maskcheck/resolve/main/weights/best.pt) nếu chưa có. SHA-256:

```text
6ab208a780907bf47e605cb69ad01477f8f6c75782b31edc4492e6557d876c28
```

## 2. Hugging Face miễn phí, không dùng Docker

Ứng dụng online dùng cấu hình `sdk: gradio`, Python 3.12.12 và phần cứng **ZeroGPU** (`zero-a10g` là tên định danh API). Có requirements riêng trong `deploy/huggingface/requirements.txt` vì runtime ZeroGPU dùng PyTorch 2.8 thay cho bản CPU của Docker.

Theo điều kiện hiện tại của Hugging Face, tạo Gradio CPU Basic hoặc Docker Space yêu cầu gói trả phí. Tài khoản cá nhân miễn phí đủ điều kiện, đã xác minh email và hơn 30 ngày tuổi, có thể tạo tối đa hai Gradio Space dùng ZeroGPU. Xem [điều kiện ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu).

Space có thể ngủ khi không sử dụng. Lượt suy luận có hàng đợi và hạn mức; không tự chuyển sang phần cứng trả phí.

### Giới hạn bản online

- Ảnh JPG/JPEG/PNG/WebP tối đa 20 MB và khoảng 8,3 megapixel.
- Video tối đa 30 MB, 20 giây; lấy mẫu tối đa 15 FPS và cạnh dài 960 px.
- Mỗi khung giữ lại của video chạy YOLO và ghép ID tuần tự; không dùng worker thread GPU của bản local trong runtime ZeroGPU.
- Kết quả gồm ảnh PNG hoặc video WebM, bảng khuôn mặt và CSV theo giây. Video giữ âm thanh khi nguồn có track tương thích.
- Thống kê video theo lượt ID–giây, không phải số người duy nhất.
- Không cung cấp webcam trực tiếp ở bản online này.

### Chuẩn bị và cập nhật Space

Mã nguồn Space nằm trong `deploy/huggingface/`. Script đóng gói thêm các module xử lý được dùng lại từ `BuildApp`, checkpoint đã xác minh SHA-256 và video mẫu 5 giây:

```powershell
.\BuildApp\.venv\Scripts\python.exe -B deploy/prepare_space.py
```

Kết quả được tạo ở `deploy/.space-build/`; `manifest.json` liệt kê từng tệp, dung lượng và SHA-256. Chỉ các tệp trong manifest được upload.

Tạo môi trường SDK triển khai nếu chưa có:

```powershell
py -3.11 -m venv .deploy-venv
.\.deploy-venv\Scripts\python.exe -m pip install huggingface-hub==2.5.0
.\.deploy-venv\Scripts\hf.exe auth login
```

Token được lưu bởi Hugging Face CLI trên máy; không đặt token trong mã nguồn, requirements hoặc repo. Cập nhật Space đã có:

```powershell
.\.deploy-venv\Scripts\python.exe -B deploy/publish_space.py --repo BPhuc/maskcheck --update
```

Để tạo Space mới trong tài khoản của bạn, dùng `--repo TEN_TAI_KHOAN/TEN_SPACE` và bỏ `--update`. Script chỉ tạo Gradio/ZeroGPU và không có cơ chế fallback sang tài nguyên trả phí. Chế độ cập nhật kiểm tra SDK và phần cứng trước khi upload.

## 3. Kiểm thử

Kiểm thử Docker đang chạy, sau khi đã tạo gói mẫu:

```powershell
python -B deploy/tests/smoke_http.py
```

Kiểm thử Gradio bằng môi trường có `gradio-client==1.13.3`:

```powershell
python -B deploy/tests/smoke_gradio.py --url https://bphuc-maskcheck.hf.space
```

Kịch bản gửi ảnh và video qua API thật, kiểm tra bốn khuôn mặt của ảnh mẫu, tệp PNG/WebM và CSV. Kiểm thử online sử dụng hạn mức ZeroGPU như một lượt truy cập thông thường.
