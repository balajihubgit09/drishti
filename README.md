# Drishti: Agentic AI disaster assessment and response

Drishti takes **UAV video detections, NavIC-positioned telemetry and camera intrinsics**, combines them with **satellite-derived flood extents and GIS layers** (roads, population, hospitals, shelters, resource depots), and runs a **team of six cooperating agents**. Together they georeference every detection, grade the damage, rank the affected zones and produce an **explainable response plan**: which units to send, by which route, and why.

> Built for **PromptWars × TechSpark**. Problem statement: *Agentic AI-Powered Disaster Assessment & Response System*.
>
> **Positioning uses India's NavIC only. No GPS, no GPRS.** The map is fully open source: Leaflet with OpenStreetMap.

---

## How it meets the problem statement

| Requirement | Where it lives |
|---|---|
| Detect people, vehicles and buildings from multi-source, multi-temporal data | `Perception` agent (quality gate). Onboard video analytics runs **in the browser** (TensorFlow.js COCO-SSD, edge inference). Pre-event building inventory vs post-event detections gives **multi-temporal change detection** |
| Georeference using UAV positioning, camera metadata, orientation and intrinsics | Position comes from **NavIC** (`app/navic.py`). `app/georef.py`: full pinhole model with yaw/pitch/roll, fx/fy/cx/cy and Brown-Conrady **k1/k2 distortion**, ray-cast to the ground plane. Then **multi-view fusion** across frames |
| Analyse damage and affected areas | `DamageAssessment` agent: flood-depth overlay, building damage grades, inundated area (union of zones), exposed population, missing buildings |
| Combine imagery with geospatial info using an agentic approach to prioritise and plan | `Prioritization` agent (explainable weighted scoring), `Logistics` agent (flood-aware Dijkstra routing, boat vs road access, capacity-constrained unit assignment), `Coordinator` agent (recommendations, mutual-aid escalation, optional **Gemini** situation report) |
| Working prototype optimised for edge devices | Pure-Python geodesy (no NumPy/GDAL); the whole pipeline runs in **about 25 ms** for 312 frames. Detection runs on the client device |
| Onboard video analytics and annotated video | *Onboard video analytics* tab (any video, on-device) and *Annotated mission replay* tab. Both export **annotated WebM video** |
| Georeferenced detection records: class, bounding box, location, timestamp (GeoJSON / CSV) | `GET /api/demo/detections.geojson\|csv`, or `POST /api/missions/analyze?format=geojson\|csv` |
| Post-mission map-based visualisation with the annotated video | Leaflet situation map with flood zones, objects, priority zones, routes, closed roads, UAV track and footprints. The replay moves the UAV and its camera footprint across the map |
| Explainable recommendations (priority, accessibility, resource deployment) | Each recommendation lists its top scoring factors, how it can be reached and the ETA of each unit. The full agent reasoning trace is shown in the UI |
| Evaluate georeferencing accuracy (target mean ≤ 10 m) | `app/accuracy.py`, measured against surveyed ground truth: **mean 3.14 m per detection, 3.02 m after fusion, 100% within 10 m**, using a realistic NavIC error model |
| Linkage to ISRO | UAV positioning by **NavIC** (ISRO's own satellite system). The flood-extent layer stands in for Bhuvan / EOS SAR flood maps (SAR sees through cloud during monsoon events). Critical-zone alerts are drafted for **NavIC messaging broadcast**. The GIS context is a pluggable interface |

## NavIC only: no GPS, no GPRS

- **Ingestion:** the UAV's NavIC receiver writes NMEA 0183 `$GIGGA` sentences onboard (talker `GI` = NavIC in NMEA 4.11; the unofficial `NC` is also accepted). `app/navic.py` checks each checksum and decodes time, position, altitude, satellite count and HDOP. The demo mission's telemetry is itself **parsed from a generated NavIC log**; download it at `/api/demo/navic.nmea`.
- **GPS is refused:** `$GP` (GPS) and `$GN` (multi-constellation) sentences are rejected and counted. Mission frames must declare `"positioning": "NavIC"`, and any other value returns 422. Positions outside the NavIC service area (about 5°S–50°N, 55°E–110°E) are also rejected.
- **Fix quality gate:** the Perception agent drops frames with fewer than 4 NavIC satellites or HDOP above 5, so a weak fix never reaches georeferencing.
- **Error model:** ISRO specifies NavIC position accuracy better than 20 m (2σ). The simulator models NavIC error as a slowly varying Gauss-Markov bias (σ 2 m horizontal, 3 m vertical, τ = 120 s) plus receiver noise. Accuracy is measured against that model, not an idealised one.
- **No cellular link (GPRS) needed:** the NavIC log is recorded onboard and uploaded after the sortie. The video detector runs on the device. Alerts for critical zones are short ASCII texts drafted for NavIC messaging broadcast, which reaches receivers when mobile networks are down. The browser's geolocation API is disabled by Permissions-Policy.
- **Open-source map:** Leaflet (BSD-2-Clause) with OpenStreetMap (ODbL) tiles. The map shows every NavIC fix, with time, satellites, HDOP, and whether it was used or rejected.

## Architecture

```mermaid
flowchart LR
  subgraph Edge["UAV / browser (edge)"]
    V[Video] --> D[COCO-SSD detector]
    T[NavIC NMEA fixes + IMU + intrinsics]
  end
  subgraph Sat["Satellite / GIS"]
    F[Flood extent - SAR]
    G[Roads, population, hospitals, shelters, depots]
    P[Pre-event building inventory]
  end
  D --> A1
  T --> A2
  A1[Perception] --> A2[Georeferencing + multi-view fusion]
  A2 --> A3[Damage assessment]
  F --> A3
  P --> A3
  A3 --> A4[Prioritization]
  G --> A4
  A4 --> A5[Logistics]
  G --> A5
  A5 --> A6[Coordinator]
  A6 --> O[Explainable plan, GeoJSON/CSV, map, annotated video]
  A6 -. optional .-> L[Gemini situation report]
```

The agents share a blackboard (`MissionState`). Each one reads what the earlier agents produced, makes its own decisions (for example, the Logistics agent chooses boat access when roads are under 0.3 m or more of water), and writes its reasoning to an auditable trace.

### Georeferencing model

```
pixel (u,v) ──undistort(k1,k2)──▶ normalised ray (x,y,1) in camera frame
            ──R = Rz(yaw)·Ry(pitch)·Rx(roll)·C_cam→body──▶ ray in local NED
            ──scale to ground: t = (alt_MSL − ground_elev) / ray_down──▶ (ΔN, ΔE)
            ──tangent-plane offset──▶ (lat, lon)
```

People, vehicles and boats are anchored at the **bottom-centre** of the box, which removes height parallax in oblique views. Buildings use the box centre. Repeated sightings are fused with confidence-weighted averaging using a spatial hash, which reduces per-frame NavIC/IMU noise. Single low-confidence sightings are dropped as probable false positives.

The demo mission is **synthetic and honest about it**. True object positions are projected into 312 frames using the *true* pose. The reported telemetry then has realistic noise added (the NavIC error model above, yaw σ 0.5°, pitch/roll σ 0.3°, box jitter σ 3 px), along with lens distortion, missed detections, false positives and occasional weak NavIC fixes. Because the truth is known, the accuracy figures are measured, not assumed.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8080
# open http://localhost:8080
```

Run the tests, lint and coverage checks (97% coverage, gate set at 90%):

```bash
pytest --cov=app
ruff check . && ruff format --check .
```

## Deploy to Vercel

Live at **https://drishti-two-ochre.vercel.app**. The Vercel project is connected to this GitHub repository: every push to `main` deploys to production, and pushes to other branches get preview URLs.

`vercel.json` sets the FastAPI framework, runs the function in Mumbai (`bom1`) and bundles `static/` so the dashboard is served by the app. To deploy manually instead:

```bash
npx vercel deploy --prod
```

For the optional Gemini report, add `GEMINI_API_KEY` under Project → Settings → Environment Variables.

## Deploy to Google Cloud Run

```bash
gcloud run deploy drishti \
  --source . \
  --region asia-south1 \
  --allow-unauthenticated \
  --memory 512Mi --cpu 1 --max-instances 3
```

Optional Gemini situation report: store the key in Secret Manager and mount it. Never put it in the repository.

```bash
echo -n "YOUR_KEY" | gcloud secrets create gemini-api-key --data-file=-
gcloud run services update drishti --region asia-south1 --set-secrets GEMINI_API_KEY=gemini-api-key:latest
```

Without a key, Drishti uses a deterministic template, so it never depends on an external API.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness |
| GET | `/api/demo` | Full agentic assessment of the demo flood mission (cached) |
| GET | `/api/demo/frames` | Per-frame telemetry and detections for the annotated replay |
| GET | `/api/demo/mission` | Raw demo mission, also the **template for uploads** |
| GET | `/api/demo/detections.{geojson,csv}` | Georeferenced detection records (with `uav_positioning = NavIC`) |
| GET | `/api/demo/navic.nmea` | The demo UAV's onboard NavIC receiver log |
| POST | `/api/navic/parse?log_date=YYYY-MM-DD` | Parse a NavIC NMEA log (plain text). GPS sentences are rejected |
| POST | `/api/missions/analyze?format=json\|geojson\|csv` | Run the pipeline on your own mission |
| POST | `/api/georeference` | Georeference one pixel from pose and intrinsics |

## Security

- Every input is validated by strict Pydantic models: coordinate ranges, list sizes, id patterns, bbox geometry, unknown fields rejected.
- Request body limit of 5 MB, enforced on streamed and chunked bodies as well. Per-client token-bucket rate limiting on POST endpoints.
- A strict **Content-Security-Policy** with no `unsafe-inline` and no `unsafe-eval`. CDN scripts are pinned with **Subresource Integrity**. Also sets `X-Frame-Options`, `nosniff`, HSTS and Permissions-Policy.
- The UI only ever inserts data as text nodes, never `innerHTML`. CSV exports neutralise spreadsheet formula injection.
- Secrets are read only from the environment (Secret Manager). The Gemini key is sent in a header, never in the URL, and only aggregate, non-personal statistics are sent. The container runs as a non-root user. API docs are disabled in production.

## Accessibility

Semantic landmarks, a skip link, a WAI-ARIA tabs pattern with arrow-key, Home and End navigation, `aria-live` status updates, labelled form controls, visible focus rings, 44 px touch targets, and WCAG AA contrast on all text and badges. Priority is shown as text as well as colour, and motion is reduced when the user asks for it. Everything on the map is also available in lists and tables. An automated **axe-core audit reports 0 violations** (WCAG 2.1 AA and best practices).

## Efficiency

- Three runtime dependencies (FastAPI, Pydantic, Uvicorn).
- Rotation matrices are cached per pose, detections are associated through a spatial hash, and shortest paths are cached per depot.
- Demo results are computed once per instance. Responses are GZip-compressed.
- TensorFlow.js is loaded only when the user opens video analytics.

## Project layout

```
app/
  agents/        perception, georeferencing, damage, prioritization, logistics, coordinator
  navic.py       NavIC NMEA parsing, service area, fix quality
  georef.py      camera model and projection
  geo.py         geodesy helpers
  context.py     GIS context (demo: Velachery, Chennai)
  simulation.py  synthetic mission with known ground truth
  accuracy.py    positional error evaluation
  pipeline.py    orchestration and serialisation
  main.py        FastAPI app
  security.py    headers, body limit, rate limiter
static/          accessible single-page dashboard (vanilla JS modules + Leaflet)
tests/           71 unit and integration tests
```

## Limitations and next steps

- The terrain is treated as flat (single ground elevation). Plugging in a DEM such as CartoDEM is a one-function change in `CameraModel`.
- COCO-SSD has no "building" class. Production would use a YOLO model fine-tuned on aerial disaster data (for example xBD or FloodNet) and exported to TFLite or ONNX for the UAV companion computer.
- The demo GIS layers are synthetic. Real deployments would load Bhuvan flood layers, OSM roads and district resource registers.
