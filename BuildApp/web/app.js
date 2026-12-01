"use strict";

const get = (id) => document.getElementById(id);
const locale = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 2 });
const percent = new Intl.NumberFormat("vi-VN", { style: "percent", maximumFractionDigits: 1 });
const modes = {
  image: { extensions: [".jpg", ".jpeg", ".png", ".webp"], limit: 20, title: "Kéo thả hoặc chọn ảnh",
    formats: "JPG, PNG, WebP · tối đa 20 MB", sample: "anh-mau.jpg", sampleLabel: "Dùng ảnh mẫu" },
  video: { extensions: [".mp4", ".webm", ".mov", ".avi"], limit: 100, title: "Kéo thả hoặc chọn video",
    formats: "MP4, WebM, MOV, AVI · tối đa 100 MB / 5 phút", sample: "video-cong-cong.mp4", sampleLabel: "Dùng video mẫu" },
};
const labels = { with_mask: "Có khẩu trang", without_mask: "Không khẩu trang" };
const initialMedia = { input: get("input-view").innerHTML, output: get("output-view").innerHTML };
let mode = "image";
let file = null;
let inputUrl = null;
let busy = false;
let chartRows = null;

function notify(message = "", error = false) {
  const feedback = get("feedback");
  feedback.hidden = !message;
  feedback.textContent = message;
  feedback.classList.toggle("error", error);
}

function setBusy(value) {
  busy = value;
  document.querySelector(".controls").setAttribute("aria-busy", String(value));
  for (const id of ["image-mode", "video-mode", "source-file", "sample", "confidence", "device"]) {
    get(id).disabled = value;
  }
  get("run").disabled = value || !file;
  if (!value) get("progress").hidden = true;
}

function showMedia(panel, url, poster) {
  const media = document.createElement(mode === "image" ? "img" : "video");
  if (mode === "image") {
    media.alt = panel === "input" ? "Ảnh đầu vào" : "Ảnh có khung nhận diện khẩu trang";
  } else {
    media.controls = true;
    media.playsInline = true;
    media.preload = "metadata";
    media.setAttribute("aria-label", panel === "input" ? "Video đầu vào" : "Video có khung nhận diện và ID");
    if (poster) media.poster = poster;
  }
  media.addEventListener("error", () => {
    const message = document.createElement("span");
    message.className = "placeholder";
    message.textContent = panel === "input"
      ? "Trình duyệt chưa xem trước được tệp này."
      : "Không phát được kết quả. Có thể tải tệp về để mở.";
    media.replaceWith(message);
  });
  get(`${panel}-view`).replaceChildren(media);
  media.src = url;
}

function showFrameMetrics(masked, unmasked) {
  get("with-mask").textContent = locale.format(masked);
  get("without-mask").textContent = locale.format(unmasked);
  get("rate").textContent = masked + unmasked ? percent.format(masked / (masked + unmasked)) : "N/A";
}

async function showLivePreview(id, signal) {
  const viewer = get("output-view");
  const status = get("live-state");
  status.hidden = false;
  status.textContent = "Đang chờ khung đầu tiên";
  const preview = document.createElement("canvas");
  preview.id = "live-preview";
  preview.setAttribute("aria-label", "Khung hình đang nhận diện, có bounding box và ID");
  preview.hidden = true;
  viewer.append(preview);
  const context = preview.getContext("2d");
  const headerSize = 20;
  try {
    const response = await fetch(`/api/jobs/${id}/live.frames`, { signal });
    if (!response.ok || !response.body) throw new Error("Không mở được bản xem trực tiếp.");
    const reader = response.body.getReader();
    let pending = new Uint8Array();
    while (!signal.aborted) {
      const { done, value } = await reader.read();
      if (done) break;
      const buffer = new Uint8Array(pending.length + value.length);
      buffer.set(pending);
      buffer.set(value, pending.length);
      let offset = 0;
      while (buffer.length - offset >= headerSize) {
        const header = new DataView(buffer.buffer, offset, headerSize);
        const size = header.getUint32(0);
        if (!size || size > 2 * 1024 ** 2) throw new Error("Khung hình xem trước không hợp lệ.");
        const end = offset + headerSize + size;
        if (end > buffer.length) break;
        const bitmap = await createImageBitmap(new Blob([buffer.subarray(offset + headerSize, end)], { type: "image/jpeg" }));
        if (signal.aborted || !preview.isConnected) {
          bitmap.close();
          return;
        }
        if (preview.width !== bitmap.width || preview.height !== bitmap.height) {
          preview.width = bitmap.width;
          preview.height = bitmap.height;
        }
        context.drawImage(bitmap, 0, 0);
        bitmap.close();
        const frame = header.getUint32(4);
        const fps = header.getFloat64(12);
        preview.dataset.frame = frame;
        showFrameMetrics(header.getUint16(8), header.getUint16(10));
        get("unit").textContent = `Khung ${locale.format(frame)} · ${locale.format((frame - 1) / fps)} s · tỷ lệ trên khung đang xem`;
        if (preview.hidden) {
          preview.hidden = false;
          viewer.querySelector(".placeholder")?.remove();
          status.textContent = "Đang xem trực tiếp";
        }
        offset = end;
      }
      pending = buffer.slice(offset);
    }
  } catch {
    if (!signal.aborted && preview.isConnected) status.textContent = "Bản xem trực tiếp bị gián đoạn";
  }
}

function clearResult() {
  get("output-view").innerHTML = initialMedia.output;
  get("live-state").hidden = true;
  for (const id of ["with-mask", "without-mask", "rate"]) get(id).textContent = "–";
  for (const id of ["download-media", "download-csv", "details", "chart", "timing"]) get(id).hidden = true;
  get("table-scroll").replaceChildren();
  get("plot").replaceChildren();
  chartRows = null;
  get("unit").textContent = mode === "image"
    ? "Số khuôn mặt phát hiện trong ảnh."
    : "Mỗi ID được tính một lần trong từng giây video.";
}

function selectFile(nextFile) {
  notify();
  if (inputUrl) URL.revokeObjectURL(inputUrl);
  inputUrl = null;
  file = null;
  get("input-view").innerHTML = initialMedia.input;
  clearResult();
  const current = modes[mode];
  get("formats").textContent = current.formats;
  get("drop-title").textContent = current.title;
  if (nextFile) {
    const ext = "." + nextFile.name.split(".").pop().toLowerCase();
    if (!current.extensions.includes(ext) || nextFile.size === 0) {
      notify("Tệp rỗng hoặc sai định dạng. Hãy chọn một tệp phù hợp.", true);
    } else if (nextFile.size > current.limit * 1024 ** 2) {
      notify(`Tệp vượt giới hạn ${current.limit} MB.`, true);
    } else {
      file = nextFile;
      inputUrl = URL.createObjectURL(file);
      get("drop-title").textContent = file.name;
      get("formats").textContent = `${locale.format(file.size / 1024 ** 2)} MB · chọn để đổi tệp`;
      showMedia("input", inputUrl);
    }
  }
  get("run").disabled = busy || !file;
}

function selectMode(nextMode) {
  if (busy || mode === nextMode) return;
  mode = nextMode;
  for (const kind of Object.keys(modes)) get(`${kind}-mode`).setAttribute("aria-pressed", String(kind === mode));
  get("source-file").accept = modes[mode].extensions.join(",");
  get("source-file").value = "";
  get("sample").firstChild.nodeValue = modes[mode].sampleLabel + " ";
  selectFile(null);
}

function timecode(second) {
  return [Math.floor(second / 60), second % 60].map((value) => String(value).padStart(2, "0")).join(":");
}

function showTable(headers, rows) {
  const table = document.createElement("table");
  const header = table.createTHead().insertRow();
  for (const name of headers) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = name;
    header.append(cell);
  }
  const body = table.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    for (const value of row) {
      const cell = tr.insertCell();
      if (value instanceof HTMLElement) cell.append(value);
      else cell.textContent = value;
    }
  }
  get("table-scroll").replaceChildren(table);
}

function drawChart(seconds) {
  const svg = get("plot");
  const width = Math.max(250, svg.clientWidth);
  const plotHeight = svg.clientHeight || 135;
  svg.setAttribute("viewBox", `0 0 ${width} ${plotHeight}`);
  svg.replaceChildren();
  const add = (type, attrs, text) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg", type);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text) node.textContent = text;
    svg.append(node);
  };
  const left = 43, right = width - 14, base = plotHeight - 26, height = plotHeight - 41;
  for (const value of [0, 0.5, 1]) {
    const y = base - value * height;
    add("line", { x1: left, x2: right, y1: y, y2: y });
    add("text", { x: left - 6, y: y + 4, "text-anchor": "end" }, percent.format(value));
  }
  const latest = seconds.at(-1).second;
  const x = (s) => left + s * (right - left) / Math.max(1, latest);
  for (const second of new Set([0, Math.round(latest / 2), latest])) {
    const anchor = second === 0 ? "start" : second === latest ? "end" : "middle";
    add("text", { x: x(second), y: base + 21, "text-anchor": anchor }, timecode(second));
  }
  let previous = false;
  const path = [];
  for (const row of seconds) {
    if (row.rate === null) {
      previous = false;
      continue;
    }
    const px = x(row.second), py = base - row.rate * height;
    path.push(`${previous ? "L" : "M"}${px} ${py}`);
    add("circle", { cx: px, cy: py, r: latest < 35 ? 3 : 1.8 });
    previous = true;
  }
  add("path", { d: path.join(" ") });
}

function showResult(data) {
  const { summary } = data;
  get("live-state").hidden = true;
  showMedia("output", data.media, mode === "video" ? data.media.replace("result.webm", "preview.jpg") : null);
  get("download-media").href = data.media;
  get("download-media").download = mode === "image" ? "maskcheck-ket-qua.png" : "maskcheck-ket-qua.webm";
  get("download-media-label").textContent = mode === "image" ? "Tải ảnh" : "Tải video";
  get("download-media").hidden = false;
  showFrameMetrics(summary.with_mask, summary.without_mask);
  get("timing").hidden = false;
  get("details").hidden = !summary.total && mode === "image";
  if (mode === "image") {
    get("timing").textContent = `${locale.format(data.elapsed)} s xử lý · ${data.device}`;
    get("details-title").textContent = "Chi tiết các phát hiện";
    showTable(["Phát hiện", "Nhãn dự đoán", "Độ tin cậy"], data.detections.map((det, i) => [
      i + 1, labels[det.label], percent.format(det.confidence),
    ]));
  } else {
    const video = get("output-view").querySelector("video");
    const clipRate = summary.rate === null ? "N/A" : percent.format(summary.rate);
    const showAt = (time) => {
      const index = Math.min(data.frames - 1, Math.floor(time * data.source_fps + .05));
      showFrameMetrics(...data.frame_counts[index]);
      get("unit").textContent = `Khung ${locale.format(index + 1)} · ${locale.format(time)} s · toàn clip ${clipRate} theo lượt ID/giây`;
    };
    showAt(0);
    if (video.requestVideoFrameCallback) {
      const onFrame = (_, frame) => {
        if (!video.isConnected) return;
        showAt(frame.mediaTime);
        video.requestVideoFrameCallback(onFrame);
      };
      video.requestVideoFrameCallback(onFrame);
    } else {
      video.addEventListener("timeupdate", () => showAt(video.currentTime));
    }
    video.addEventListener("seeked", () => showAt(video.currentTime));
    get("timing").textContent = `${locale.format(data.playback_elapsed)} s xử lý theo nhịp video · ${data.inference_frames}/${data.frames} khung chạy YOLO · ${data.device} · Video xuất ${data.width} × ${data.height}`;
    get("details-title").textContent = "Tỷ lệ đeo khẩu trang theo giây";
    get("download-csv").href = data.csv;
    get("download-csv").hidden = false;
    get("chart").hidden = false;
    chartRows = data.seconds;
    drawChart(chartRows);
    showTable(["Thời điểm", "Có khẩu trang", "Không khẩu trang", "Tổng", "Tỷ lệ"], data.seconds.map((row) => {
      const jump = document.createElement("button");
      jump.type = "button";
      jump.className = "seek";
      jump.textContent = timecode(row.second);
      jump.addEventListener("click", () => {
        const video = get("output-view").querySelector("video");
        if (video) video.currentTime = row.second;
      });
      return [jump, row.with_mask, row.without_mask, row.total, row.rate === null ? "N/A" : percent.format(row.rate)];
    }));
  }
}

async function json(response) {
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Yêu cầu thất bại.");
  return data;
}

get("image-mode").addEventListener("click", () => selectMode("image"));
get("video-mode").addEventListener("click", () => selectMode("video"));
new ResizeObserver(() => {
  if (chartRows) drawChart(chartRows);
}).observe(get("chart"));
get("confidence").addEventListener("input", (event) => {
  get("confidence-value").value = Number(event.target.value).toFixed(2).replace(".", ",");
});
get("source-file").addEventListener("change", (event) => {
  if (event.target.files.length) selectFile(event.target.files[0]);
  event.target.value = "";
});
get("drop-zone").addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!busy) get("drop-zone").classList.add("dragging");
});
get("drop-zone").addEventListener("dragleave", () => get("drop-zone").classList.remove("dragging"));
get("drop-zone").addEventListener("drop", (event) => {
  event.preventDefault();
  get("drop-zone").classList.remove("dragging");
  if (!busy && event.dataTransfer.files.length) selectFile(event.dataTransfer.files[0]);
});
get("sample").addEventListener("click", async () => {
  setBusy(true);
  notify();
  try {
    const name = modes[mode].sample;
    const response = await fetch(`/samples/${name}`);
    if (!response.ok) throw new Error("Không mở được tệp mẫu.");
    selectFile(new File([await response.blob()], name));
  } catch (error) {
    notify(error.message, true);
  } finally {
    setBusy(false);
  }
});
get("run").addEventListener("click", async () => {
  if (busy || !file) return;
  setBusy(true);
  clearResult();
  const progress = get("progress");
  progress.removeAttribute("value");
  progress.hidden = false;
  notify("Đang chuyển tệp đến bộ xử lý trên máy…");
  const params = new URLSearchParams({
    mode, ext: "." + file.name.split(".").pop(), conf: get("confidence").value,
    device: get("device").value,
  });
  const live = new AbortController();
  try {
    const { id } = await json(await fetch(`/api/jobs?${params}`, { method: "POST", body: file }));
    if (mode === "video") void showLivePreview(id, live.signal);
    for (;;) {
      const job = await json(await fetch(`/api/jobs/${id}`));
      if (job.state === "error") throw new Error(job.error);
      if (job.state === "done") {
        live.abort();
        showResult(job.result);
        notify(job.result.summary.total ? "Đã xử lý xong." : "Đã xử lý xong. Không phát hiện được khuôn mặt đạt ngưỡng.");
        break;
      }
      if (job.expected > 0) {
        progress.max = job.expected;
        progress.value = job.frames;
      }
      if (mode === "video" && job.frames) {
        get("timing").hidden = false;
        get("timing").textContent = `${locale.format(job.processing_fps)} FPS đầu ra · ${locale.format(job.source_fps)} FPS nguồn · tới mốc ${locale.format((job.frames - 1) / job.source_fps)} s · ${job.device}`;
      }
      notify(job.frames
        ? `${job.phase} · ${job.frames}${job.expected ? `/${job.expected}` : ""} khung`
        : `${job.phase || "Đang chuẩn bị"}…`);
      await new Promise((resolve) => setTimeout(resolve, 500));
    }
  } catch (error) {
    clearResult();
    notify(error.message === "Failed to fetch" ? "Mất kết nối với MaskCheck. Kiểm tra tiến trình đang chạy." : error.message, true);
  } finally {
    live.abort();
    setBusy(false);
  }
});
