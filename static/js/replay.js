// Annotated mission replay: draws onboard detections per frame, syncs the UAV on the map,
// and can record the canvas as an annotated WebM video.
import { CLASS_COLORS, fetchJSON, fmt } from "./util.js";

const FPS = 6;

export class MissionReplay {
  constructor({ canvas, slider, play, info, record, download, map, onStatus }) {
    Object.assign(this, { canvas, slider, playBtn: play, info, recordBtn: record, download, map, onStatus });
    this.ctx = canvas.getContext("2d");
    this.frames = [];
    this.index = 0;
    this.timer = null;
    slider.addEventListener("input", () => this.show(Number(slider.value)));
    play.addEventListener("click", () => (this.timer ? this.pause() : this.play()));
    record.addEventListener("click", () => this.record());
  }

  async load() {
    if (this.frames.length) return;
    const data = await (await fetchJSON("/api/demo/frames")).json();
    this.frames = data.frames;
    this.camera = data.camera;
    this.slider.max = String(this.frames.length - 1);
    this.show(0);
  }

  show(i) {
    if (!this.frames.length) return;
    this.index = Math.max(0, Math.min(i, this.frames.length - 1));
    this.slider.value = String(this.index);
    const f = this.frames[this.index];
    this.#draw(f);
    this.map.showDrone(f);
    this.info.value = `Frame ${f.id} · ${fmt.time(f.t)} UTC · ${f.d.length} detections`;
  }

  play() {
    if (this.index >= this.frames.length - 1) this.show(0);
    this.playBtn.textContent = "Pause";
    this.playBtn.setAttribute("aria-pressed", "true");
    this.timer = setInterval(() => {
      if (this.index >= this.frames.length - 1) return this.pause();
      this.show(this.index + 1);
    }, 1000 / FPS);
  }

  pause() {
    clearInterval(this.timer);
    this.timer = null;
    this.playBtn.textContent = "Play";
    this.playBtn.setAttribute("aria-pressed", "false");
    this.recorder?.state === "recording" && this.recorder.stop();
  }

  record() {
    if (!("MediaRecorder" in window) || !this.canvas.captureStream) {
      this.onStatus("Video recording is not supported in this browser.", true);
      return;
    }
    const chunks = [];
    this.recorder = new MediaRecorder(this.canvas.captureStream(FPS), { mimeType: "video/webm" });
    this.recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    this.recorder.onstop = () => {
      this.download.href = URL.createObjectURL(new Blob(chunks, { type: "video/webm" }));
      this.download.hidden = false;
      this.recordBtn.disabled = false;
      this.onStatus("Annotated mission video is ready to download.");
    };
    this.recordBtn.disabled = true;
    this.onStatus("Recording annotated video — the replay will play to the end.");
    this.recorder.start();
    this.show(0);
    this.play();
  }

  #draw(f) {
    const { ctx, canvas } = this;
    const sx = canvas.width / this.camera.width;
    const sy = canvas.height / this.camera.height;
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "rgba(148,163,184,0.15)";
    ctx.lineWidth = 1;
    for (let x = 0; x < canvas.width; x += 48) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, canvas.height); ctx.stroke(); }
    for (let y = 0; y < canvas.height; y += 48) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(canvas.width, y); ctx.stroke(); }

    ctx.font = "600 12px system-ui, sans-serif";
    for (const [cls, conf, x1, y1, x2, y2] of f.d) {
      const color = CLASS_COLORS[cls] === "#555b66" ? "#cbd5e1" : CLASS_COLORS[cls];
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
      const label = `${cls} ${Math.round(conf * 100)}%`;
      const w = ctx.measureText(label).width + 8;
      ctx.fillStyle = color;
      ctx.fillRect(x1 * sx, Math.max(0, y1 * sy - 18), w, 18);
      ctx.fillStyle = "#000";
      ctx.fillText(label, x1 * sx + 4, Math.max(13, y1 * sy - 5));
    }

    ctx.fillStyle = "rgba(15,23,42,0.8)";
    ctx.fillRect(0, canvas.height - 30, canvas.width, 30);
    ctx.fillStyle = "#f8fafc";
    ctx.fillText(
      `FRAME ${f.id}  ${fmt.time(f.t)}Z  NavIC ${f.sats ?? "?"} SV HDOP ${f.hdop ?? "?"}  LAT ${f.lat.toFixed(6)}  LON ${f.lon.toFixed(6)}  ALT ${f.alt.toFixed(1)} m  HDG ${Math.round(f.yaw)}°  PITCH ${Math.round(f.pitch)}°`,
      10,
      canvas.height - 10,
    );
    ctx.fillStyle = "#f4b400";
    ctx.fillText("DRISHTI · onboard detection overlay (synthetic sortie)", 10, 20);
  }
}
