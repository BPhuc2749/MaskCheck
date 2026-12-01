"""Encode annotated WebM at a preset suitable for a live preview."""

import subprocess
import tempfile


class EncoderError(RuntimeError):
    pass


class VideoEncoder:
    def __init__(self, source, output, fps, size):
        from imageio_ffmpeg import get_ffmpeg_exe

        width, height = size
        # Give large frames more bits instead of applying the preview bitrate to every export.
        bitrate_kbps = max(1800, min(48000, round(width * height * fps * .115 / 1000)))
        self.ffmpeg = get_ffmpeg_exe()
        self.source = source
        self.output = output
        self.video_only = output.with_name("video-only.webm")
        self.flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.errors = tempfile.TemporaryFile(dir=output.parent)
        try:
            self.process = subprocess.Popen(
                [
                    self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{width}x{height}",
                    "-framerate", format(fps, ".10g"), "-i", "pipe:0", "-an",
                    "-c:v", "libvpx", "-deadline", "realtime", "-cpu-used", "8",
                    "-lag-in-frames", "0", "-threads", "4", "-filter_threads", "1",
                    "-pix_fmt", "yuv420p", "-crf", "17", "-b:v", f"{bitrate_kbps}k",
                    str(self.video_only),
                ],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.errors,
                creationflags=self.flags,
            )
        except (OSError, RuntimeError) as exc:
            self.errors.close()
            raise EncoderError(f"Không khởi động được FFmpeg: {exc}") from exc

    def _error(self):
        self.errors.seek(0)
        detail = self.errors.read(1500).decode("utf-8", errors="replace").strip()
        return EncoderError("Không ghi được video WebM." + (f" FFmpeg: {detail}" if detail else ""))

    def write(self, frame):
        try:
            self.process.stdin.write(memoryview(frame).cast("B"))
        except BrokenPipeError as exc:
            raise self._error() from exc

    def finish(self, duration):
        try:
            self.process.stdin.close()
            if self.process.wait(timeout=12):
                raise self._error()
        except BrokenPipeError as exc:
            raise self._error() from exc
        except subprocess.TimeoutExpired as exc:
            raise EncoderError("FFmpeg mất quá nhiều thời gian để hoàn tất video.") from exc
        try:
            result = subprocess.run(
                [
                    self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(self.video_only), "-vn", "-sn", "-dn", "-i", str(self.source),
                    "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy",
                    "-c:a", "libopus", "-b:a", "128k", "-t", f"{duration:.6f}",
                    str(self.output),
                ],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=self.errors,
                creationflags=self.flags, timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise EncoderError("FFmpeg không hoàn tất được bước ghép âm thanh.") from exc
        if result.returncode:
            raise self._error()

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        self.errors.close()
        self.video_only.unlink(missing_ok=True)
