"""Gradio/ZeroGPU demo. The Docker deployment is a separate local application."""
import os
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/maskcheck-ultralytics" if os.name != "nt" else str(BASE / ".runtime"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("MASKCHECK_WEIGHTS", str(BASE / "weights" / "best.pt"))
sys.path.insert(0, str(BASE / "engine"))

# Import spaces before torch: ZeroGPU installs its CUDA emulation at import time.
import spaces
import gradio as gr
import torch
from online_engine import OnlineDetector, image_result, video_result

torch.set_num_threads(2)
GPU = os.environ.get("MASKCHECK_HOSTED_GPU", "0") == "1"
# CUDA placement at module level is required for efficient ZeroGPU allocation.
detector = OnlineDetector(Path(os.environ["MASKCHECK_WEIGHTS"]), use_gpu=GPU)


@spaces.GPU(duration=10)
def detect_image(source, confidence):
    try:
        return image_result(detector, source, confidence)
    except (ValueError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc


@spaces.GPU(duration=60)
def detect_video(source, confidence):
    try:
        return video_result(detector, source, confidence)
    except (ValueError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc


def create_demo():
    with gr.Blocks(title="MaskCheck — Face Mask Detection", theme=gr.themes.Soft(),
                   delete_cache=(600, 3600)) as demo:
        gr.Markdown("# 😷 MaskCheck\n### Phát hiện đeo khẩu trang với YOLOv8s + WIoU\n"
                    "Dự án nhóm về Computer Vision · Thử ảnh mẫu hoặc tải ảnh/video của bạn.")
        with gr.Tab("Phân tích ảnh"):
            with gr.Row():
                image_in = gr.Image(type="filepath", label="Ảnh đầu vào", sources=["upload"], height=350)
                image_out = gr.Image(type="filepath", label="Kết quả nhận diện", height=350)
            image_conf = gr.Slider(.1, .9, value=.35, step=.05, label="Ngưỡng tin cậy")
            image_run = gr.Button("Nhận diện ảnh", variant="primary")
            image_stats = gr.Markdown("Chưa có kết quả.")
            image_faces = gr.Dataframe(headers=["Đối tượng", "Nhãn", "Confidence (%)", "x1", "y1", "x2", "y2"], interactive=False, label="Các khuôn mặt")
            image_file = gr.File(label="Tải ảnh PNG")
            gr.Examples(examples=[[str(BASE / "samples" / "anh-mau.jpg")]], inputs=[image_in], cache_examples=False)
            image_run.click(detect_image, [image_in, image_conf], [image_out, image_stats, image_faces, image_file],
                            api_name="detect_image", concurrency_limit=1, concurrency_id="detector")
        with gr.Tab("Video"):
            gr.Markdown("Video tối đa **20 giây / 30 MB**. Đầu ra tối đa **15 FPS / cạnh dài 960 px**. "
                        "Video được xử lý rồi trả kết quả, không phải luồng camera trực tiếp.")
            with gr.Row():
                video_in = gr.Video(label="Video đầu vào", sources=["upload"])
                video_out = gr.Video(label="Video có bounding box và ID")
            video_conf = gr.Slider(.1, .9, value=.35, step=.05, label="Ngưỡng tin cậy")
            video_run = gr.Button("Nhận diện video", variant="primary")
            video_stats = gr.Markdown("Chưa có kết quả.")
            csv_file = gr.File(label="Tải thống kê CSV")
            video_file = gr.File(label="Tải video WebM")
            gr.Examples(examples=[[str(BASE / "samples" / "video-ngan.mp4")]], inputs=[video_in], cache_examples=False)
            video_run.click(detect_video, [video_in, video_conf], [video_out, video_stats, csv_file, video_file],
                            api_name="detect_video", concurrency_limit=1, concurrency_id="detector")
        gr.Markdown("**Lưu ý:** mặt nhỏ, che khuất hoặc góc nhìn khó có thể bị bỏ sót. "
                    "Thống kê video tính lượt ID theo giây, không phải số người duy nhất. "
                    "ZeroGPU có hàng đợi và hạn mức; tệp được xử lý tạm thời.")
    return demo.queue(max_size=8, default_concurrency_limit=1, api_open=False)


demo = create_demo()
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")),
                max_file_size="30mb", show_error=True, allowed_paths=[str(BASE / "samples")])
