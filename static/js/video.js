// Onboard-style video analytics in the browser (edge inference with TensorFlow.js COCO-SSD).
// Produces an annotated video and detection records that can be georeferenced by the API.
// UAV positions come from NavIC only: either a NavIC NMEA log or a manually entered NavIC fix.
import { CLASS_COLORS, fetchJSON, loadScript } from "./util.js";

const TFJS = {
  src: "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js",
  integrity: "sha384-vE8hbVJ4lezako5rlvE7bY0BVzWlFhZncPlckrqNwcUQpVtgbENTgZ8TBbnPjZre",
};
const COCO = {
  src: "https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js",
  integrity: "sha384-7qLdgfEQyO9ZQi9ArRHigK+IBto4XPk468jAqc+fnsXaZIcMAhQeLwzggRK7aESl",
};
// COCO classes relevant to disaster response, mapped to Drishti classes.
const CLASS_MAP = { person: "person", car: "vehicle", truck: "vehicle", bus: "vehicle", motorcycle: "vehicle", bicycle: "vehicle", boat: "boat" };
const SAMPLE_FPS = 2;
const MIN_SCORE = 0.4;
const MAX_FRAMES = 5000;
const MAX_DETECTIONS = 300;
const MAX_FILE_BYTES = 500 * 1024 * 1024;
const MAX_NMEA_BYTES = 2 * 1024 * 1024;

/** Linear interpolation of NavIC fixes (sorted by time) at `ms` since the epoch. */
export function interpolateFix(fixes, ms) {
  if (ms <= fixes[0].ms) return fixes[0];
  const last = fixes[fixes.length - 1];
  if (ms >= last.ms) return last;
  let i = 1;
  while (fixes[i].ms < ms) i++;
  const a = fixes[i - 1], b = fixes[i];
  const k = (ms - a.ms) / (b.ms - a.ms);
  const near = k < 0.5 ? a : b;
  return { ms, lat: a.lat + (b.lat - a.lat) * k, lon: a.lon + (b.lon - a.lon) * k, alt_m: a.alt_m + (b.alt_m - a.alt_m) * k, satellites: near.satellites, hdop: near.hdop };
}

export class VideoAnalytics {
  constructor({ form, onResult, onStatus }) {
    this.form = form;
    this.onResult = onResult;
    this.onStatus = onStatus;
    this.video = document.getElementById("video-src");
    this.canvas = document.getElementById("video-canvas");
    this.ctx = this.canvas.getContext("2d");
    this.progress = document.getElementById("video-progress");
    this.error = document.getElementById("video-error");
    this.runBtn = document.getElementById("video-run");
    this.georefBtn = document.getElementById("video-georef");
    this.download = document.getElementById("video-download");
    this.samples = [];
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      this.detect().catch((err) => this.#fail(err));
    });
    this.georefBtn.addEventListener("click", () => this.georeference().catch((err) => this.#fail(err)));
  }

  #fail(err) {
    this.error.textContent = err.message || String(err);
    this.runBtn.disabled = false;
    this.georefBtn.disabled = this.samples.length === 0;
  }

  #pose() {
    const read = (id) => {
      const input = document.getElementById(id);
      if (!input.checkValidity() || input.value === "") {
        input.focus();
        throw new Error(`Please enter a valid value for “${input.labels[0].textContent}”.`);
      }
      return Number(input.value);
    };
    return {
      lat: read("pose-lat"), lon: read("pose-lon"), agl: read("pose-agl"),
      yaw: read("pose-yaw"), pitch: read("pose-pitch"), hfov: read("pose-hfov"),
    };
  }

  async detect() {
    this.error.textContent = "";
    const file = document.getElementById("video-file").files[0];
    if (!file) throw new Error("Choose a video file first.");
    if (!file.type.startsWith("video/")) throw new Error("That file is not a video.");
    if (file.size > MAX_FILE_BYTES) throw new Error("Video is larger than 500 MB.");
    this.#pose(); // validate early

    this.runBtn.disabled = true;
    this.georefBtn.disabled = true;
    this.download.hidden = true;
    this.progress.textContent = "Loading the on-device detection model…";
    // tf.js (strict mode) assigns a global `regeneratorRuntime` and otherwise falls back to
    // `Function(...)`, which our CSP (no 'unsafe-eval') blocks. Pre-declaring it avoids the eval.
    if (!("regeneratorRuntime" in globalThis)) globalThis.regeneratorRuntime = undefined;
    await loadScript(TFJS.src, TFJS.integrity);
    await loadScript(COCO.src, COCO.integrity);
    this.model ??= await window.cocoSsd.load({ base: "lite_mobilenet_v2" });

    if (this.video.src) URL.revokeObjectURL(this.video.src);
    this.video.src = URL.createObjectURL(file);
    await new Promise((resolve, reject) => {
      this.video.onloadedmetadata = resolve;
      this.video.onerror = () => reject(new Error("This browser cannot decode that video."));
    });
    const { videoWidth: w, videoHeight: h, duration } = this.video;
    this.dims = { w, h };
    const scale = Math.min(1, 960 / w);
    this.canvas.width = Math.round(w * scale);
    this.canvas.height = Math.round(h * scale);

    const stream = this.canvas.captureStream ? this.canvas.captureStream(0) : null;
    const track = stream?.getVideoTracks()[0];
    const chunks = [];
    const recorder = stream && "MediaRecorder" in window ? new MediaRecorder(stream, { mimeType: "video/webm" }) : null;
    if (recorder) {
      recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
      recorder.start();
    }

    this.samples = [];
    const steps = Math.min(MAX_FRAMES, Math.floor(duration * SAMPLE_FPS) + 1);
    for (let i = 0; i < steps; i++) {
      const t = i / SAMPLE_FPS;
      await this.#seek(t);
      const preds = await this.model.detect(this.video, MAX_DETECTIONS, MIN_SCORE);
      const dets = preds
        .filter((p) => CLASS_MAP[p.class])
        .map((p) => {
          const [x, y, bw, bh] = p.bbox;
          const x1 = Math.max(0, x), y1 = Math.max(0, y);
          return { cls: CLASS_MAP[p.class], confidence: Number(p.score.toFixed(3)), bbox: [x1, y1, Math.min(w, x + bw), Math.min(h, y + bh)] };
        })
        .filter((d) => d.bbox[2] > d.bbox[0] && d.bbox[3] > d.bbox[1]);
      this.samples.push({ t, detections: dets });
      this.#draw(dets, scale, t);
      track?.requestFrame?.();
      if (i % 4 === 0) this.progress.textContent = `Analysed ${i + 1} of ${steps} sampled frames…`;
    }

    if (recorder) {
      await new Promise((resolve) => { recorder.onstop = resolve; recorder.stop(); });
      this.download.href = URL.createObjectURL(new Blob(chunks, { type: "video/webm" }));
      this.download.hidden = false;
    }
    const total = this.samples.reduce((n, s) => n + s.detections.length, 0);
    this.progress.textContent = `Done: ${total} detections in ${this.samples.length} sampled frames.`;
    this.onStatus(`Video analysed on-device: ${total} detections. You can now georeference them.`);
    this.runBtn.disabled = false;
    this.georefBtn.disabled = this.samples.length === 0;
  }

  #seek(t) {
    return new Promise((resolve) => {
      this.video.onseeked = () => resolve();
      this.video.currentTime = t;
    });
  }

  #draw(dets, scale, t) {
    const { ctx, canvas } = this;
    ctx.drawImage(this.video, 0, 0, canvas.width, canvas.height);
    ctx.font = "600 14px system-ui, sans-serif";
    for (const d of dets) {
      const [x1, y1, x2, y2] = d.bbox.map((v) => v * scale);
      ctx.strokeStyle = CLASS_COLORS[d.cls];
      ctx.lineWidth = 3;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const label = `${d.cls} ${Math.round(d.confidence * 100)}%`;
      ctx.fillStyle = CLASS_COLORS[d.cls];
      ctx.fillRect(x1, Math.max(0, y1 - 20), ctx.measureText(label).width + 8, 20);
      ctx.fillStyle = "#fff";
      ctx.fillText(label, x1 + 4, Math.max(15, y1 - 5));
    }
    ctx.fillStyle = "rgba(0,0,0,0.6)";
    ctx.fillRect(0, 0, 210, 24);
    ctx.fillStyle = "#f4b400";
    ctx.fillText(`DRISHTI · t=${t.toFixed(1)} s · ${dets.length} obj`, 8, 17);
  }

  /** Read and parse the optional NavIC NMEA log via the API; returns usable fixes or null. */
  async #navicFixes() {
    const file = document.getElementById("navic-file").files[0];
    if (!file) return null;
    if (file.size > MAX_NMEA_BYTES) throw new Error("NavIC log is larger than 2 MB.");
    const res = await fetchJSON("/api/navic/parse", { method: "POST", headers: { "Content-Type": "text/plain" }, body: await file.text() });
    const log = await res.json();
    const fixes = log.fixes.filter((f) => f.usable).map((f) => ({ ...f, ms: Date.parse(f.timestamp) })).sort((a, b) => a.ms - b.ms);
    if (!fixes.length) throw new Error("The NavIC log has no usable fixes (need at least 4 satellites and HDOP of 5 or less).");
    return fixes;
  }

  /** Build a mission from the sampled frames and run the full agent pipeline on it. */
  async georeference() {
    this.error.textContent = "";
    const pose = this.#pose();
    const { w, h } = this.dims;
    const fx = w / 2 / Math.tan((pose.hfov * Math.PI) / 360);
    const fixes = await this.#navicFixes();
    const start = fixes ? fixes[0].ms : Date.now();
    const position = (t) => {
      if (!fixes) return { lat: pose.lat, lon: pose.lon, alt_m: pose.agl };
      const f = interpolateFix(fixes, start + t * 1000);
      // NavIC altitude is MSL; with ground elevation 0 the entered height above ground is used instead.
      return { lat: f.lat, lon: f.lon, alt_m: pose.agl, navic_satellites: f.satellites, hdop: f.hdop };
    };
    const mission = {
      mission_id: "browser-video",
      camera: { fx, fy: fx, cx: w / 2, cy: h / 2, width: w, height: h, k1: 0, k2: 0 },
      ground_elevation_m: 0,
      min_confidence: MIN_SCORE,
      frames: this.samples.map((s, i) => ({
        frame_id: i,
        timestamp: new Date(start + s.t * 1000).toISOString(),
        positioning: "NavIC",
        ...position(s.t),
        yaw_deg: pose.yaw, pitch_deg: pose.pitch, roll_deg: 0,
        detections: s.detections,
      })),
    };
    this.georefBtn.disabled = true;
    this.onStatus(fixes ? `Georeferencing with ${fixes.length} NavIC fixes from the log…` : "Georeferencing with the entered NavIC position…");
    const res = await fetchJSON("/api/missions/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(mission),
    });
    this.onResult(await res.json(), mission);
    this.georefBtn.disabled = false;
  }
}
