# Codebase Summary: Bambu Lab P1 Spaghetti Detection

## Overview

This is a **Home Assistant integration** that uses **YOLO-based machine learning** to detect spaghetti failures (tangled/failed prints) on Bambu Lab X1/P1/A1 3D printers in real-time from camera feeds. It consists of an ML inference server (Home Assistant addon) and a custom HA integration that orchestrates detection via automation blueprints.

## Architecture

```
┌─────────────────────────────────────────────────┐
│  Home Assistant                                  │
│  ├─ Custom Integration (custom_components/)      │
│  │   ├─ Registers "predict" service              │
│  │   ├─ Exposes 12 number entities (stats)       │
│  │   └─ Exposes 1 datetime entity (last notify)  │
│  └─ Automation Blueprint (blueprints/)           │
│      └─ Periodic trigger → calls predict         │
│         with camera image URL                    │
└──────────────┬──────────────────────────────────┘
               │ HTTP GET /p/?img=<URL>
               │ Authorization: Bearer <token>
               ▼
┌─────────────────────────────────────────────────┐
│  Obico ML Server Addon (addon/)                  │
│  ├─ server.py    Flask API on port 3333          │
│  │   ├─ /p/   → prediction endpoint             │
│  │   └─ /hc/  → health check endpoint           │
│  ├─ auth.py      Bearer token authentication     │
│  └─ lib/         ML inference engine             │
│      ├─ detection_model.py  Model loader         │
│      ├─ darknet.py          Darknet backend      │
│      ├─ onnx.py             ONNX backend         │
│      ├─ geometry.py         Box/Detection types   │
│      └─ meta.py             Metadata parser       │
└─────────────────────────────────────────────────┘
```

## Project Structure

```
ha-bambu-lab-p1-spaghetti-detection/
├── addon/                              # Home Assistant addon (ML server)
│   ├── config.yaml                     # Addon metadata, ports, env vars
│   ├── Dockerfile                      # Multi-stage Docker build
│   ├── run.sh                          # Entry point: starts gunicorn
│   ├── docker-compose.yaml             # Standalone Docker Compose
│   ├── detect.py                       # CLI tool for manual testing
│   └── rootfs/app/
│       ├── server.py                   # Flask API (/p/ predict, /hc/ health)
│       ├── wsgi.py                     # WSGI wrapper for gunicorn
│       ├── auth.py                     # Token-based auth decorator
│       ├── requirements.txt            # Python dependencies
│       ├── lib/
│       │   ├── detection_model.py      # Model loader with fallback chain
│       │   ├── darknet.py              # Darknet C library via ctypes
│       │   ├── onnx.py                 # ONNX runtime inference + NMS
│       │   ├── geometry.py             # Box, Detection classes, IoU
│       │   └── meta.py                 # Model metadata parser
│       └── model/
│           ├── model.cfg               # YOLO network config (416x416)
│           ├── model.meta              # Metadata (class names path)
│           ├── names                   # Class labels ("failure")
│           ├── model-weights.darknet.url   # Darknet weights URL
│           └── model-weights.onnx.url      # ONNX weights URL
├── custom_components/                  # Home Assistant integration
│   └── bambu_lab_p1_spaghetti_detection/
│       ├── manifest.json               # Integration metadata (v1.0.0)
│       ├── __init__.py                 # Setup, predict service registration
│       ├── config_flow.py              # Configuration UI flow
│       ├── number.py                   # 12 numeric stat entities
│       ├── datetime.py                 # Last notification time entity
│       ├── services.yaml               # Service schema definition
│       └── translations/en.json        # English localization
├── blueprints/
│   └── spaghetti_detection.yaml        # HA automation blueprint
├── .github/workflows/
│   ├── hassfest.yaml                   # HA integration validation
│   └── validate.yaml                   # HACS validation
├── docs/                               # Documentation assets
├── hacs.json                           # HACS metadata
├── repository.json                     # Repository metadata
├── docker-compose.yaml                 # Top-level Docker Compose
├── README.md                           # Project documentation
├── CONTRIBUTING.md                     # Contribution guidelines
├── LICENSE                             # Apache 2.0
└── release_notes.md                    # Release notes
```

## Major Functions & Algorithms

### 1. Model Loading with Fallback (`lib/detection_model.py`)

The system tries to load the YOLO model in a prioritized fallback chain to maximize performance:

| Priority | Backend | Execution | Weight Format |
|----------|---------|-----------|---------------|
| 1        | Darknet | GPU       | `.darknet`    |
| 2        | ONNX    | GPU       | `.onnx`       |
| 3        | ONNX    | CPU       | `.onnx`       |
| 4        | Darknet | CPU       | `.darknet`    |

**Key functions:**
- `load_net(config_path, meta_path, weights_path)` — Factory that iterates through the fallback chain
- `try_loading_net(net_config_priority)` — Attempts to load each backend, catches exceptions and moves to next
- `detect(net, image, thresh, ...)` — Dispatches to the loaded backend's `detect()` method

### 2. YOLO Inference — Darknet Backend (`lib/darknet.py`)

Uses the native Darknet C library (`libdarknet_cpu.so`) via Python `ctypes` bindings.

**Classes:**
- `YoloNet` — Wraps the Darknet network
- `BOX`, `DETECTION`, `IMAGE`, `METADATA` — C structure definitions via `ctypes.Structure`

**Key functions:**
- `YoloNet.__init__(weight_path, meta_path, config_path, asked_to_use_gpu)` — Loads network from config/weights files
- `YoloNet.detect(meta, image, alt_names, thresh, ...)` — Runs inference, applies NMS via native C `do_nms_sort()`, returns detections sorted by confidence
- `array_to_image(arr)` — Converts OpenCV BGR numpy array → Darknet `IMAGE` struct (transposes HWC→CHW, normalizes to `[0,1]`)

### 3. YOLO Inference — ONNX Backend (`lib/onnx.py`)

Uses `onnxruntime` with optional CUDA execution provider.

**Class:**
- `OnnxNet` — Wraps an ONNX model session

**Key functions:**
- `OnnxNet.__init__(onnx_path, meta_path, use_gpu)` — Initializes ONNX session with CUDA or CPU provider
- `OnnxNet.detect(meta, image, alt_names, thresh, ...)` — Full inference pipeline: preprocess → run → post-process
- `nms_cpu(boxes, confs, nms_thresh, min_mode)` — Pure Python NMS implementation
- `post_processing(output, width, height, conf_thresh, nms_thresh, names)` — Extracts boxes and class confidences from raw ONNX output, applies filtering and NMS

### 4. Image Preprocessing Pipeline

Both backends follow the same standardized pipeline:

```
Input image (from URL)
  │
  ├─ 1. Download via HTTP GET (5s timeout)
  ├─ 2. Decode bytes → numpy array (cv2.imdecode)
  ├─ 3. Resize to 416 × 416
  ├─ 4. Color convert BGR → RGB
  ├─ 5. Transpose HWC → CHW (channels-first)
  ├─ 6. Normalize pixel values to [0, 1]
  │
  ▼
Model input tensor (1, 3, 416, 416)
```

### 5. Non-Maximum Suppression (NMS)

NMS removes duplicate/overlapping detections, keeping only the highest-confidence box per object.

**Darknet:** Delegates to native C function `do_nms_sort()`

**ONNX:** Custom Python implementation in `nms_cpu()`:

```
Algorithm:
1. Sort all boxes by confidence (descending)
2. Pick the top box, add it to "keep" list
3. Compute IoU between this box and all remaining boxes
4. Remove any box with IoU > threshold (overlaps too much)
5. Repeat from step 2 until no boxes remain
6. Return "keep" list
```

### 6. IoU — Intersection over Union (`lib/geometry.py`)

Core metric used in NMS and detection comparison.

```
IoU = Area of Intersection / Area of Union

    ┌──────────┐
    │  Box A   │
    │    ┌─────┼────┐
    │    │/////│    │
    └────┼─────┘    │
         │  Box B   │
         └──────────┘
         ^^^^^ = Intersection
```

**Implementation** (`Box.calc_iou()`):
1. Compute intersection rectangle edges: `max(lefts)`, `min(rights)`, `max(tops)`, `min(bottoms)`
2. Compute union rectangle edges
3. Return `intersection_area / union_area`

**Also used by:**
- `compare_detections(l1, l2, threshold=0.4)` — Bidirectional comparison of two detection lists (for validation/testing)

### 7. Detection Thresholding

| Context | Threshold | Rationale |
|---------|-----------|-----------|
| Flask server (`server.py`) | **0.08** | Very sensitive — minimizes missed failures |
| CLI tool (`detect.py`) | **0.25** | Less noisy for manual testing |

### 8. Flask API Server (`server.py`)

**Routes:**

| Route | Method | Purpose |
|-------|--------|---------|
| `/p/` | GET | Main prediction endpoint. Accepts `img` query param (image URL), returns `{"detections": [...]}` |
| `/hc/` | GET | Health check. Returns `"ok"` if model loaded, `"error"` otherwise |

**Authentication** (`auth.py`):
- `@token_required` decorator checks `Authorization: Bearer <token>` header
- Disabled if `ML_API_TOKEN` env var is empty

### 9. Home Assistant Integration (`custom_components/`)

**Service: `bambu_lab_p1_spaghetti_detection.predict`**
- Accepts: `obico_host`, `obico_auth_token`, `image_url`
- Makes async HTTP GET to `{obico_host}/p/?img={image_url}`
- Returns JSON detection results

**Number Entities** (12 total, defined in `number.py`):

| Entity | Description |
|--------|-------------|
| `current_frame_number` | Current frame being processed |
| `lifetime_frame_number` | Total frames processed across all sessions |
| `ewm_mean` | Exponential weighted moving mean of detections |
| `adjusted_ewm_mean` | Adjusted EWM mean |
| `p` | Raw detection probability |
| `normalized_p` | Normalized detection probability |
| `p_sum` | Cumulative detection probability sum |
| `rolling_mean_short` | Short-term rolling average |
| `rolling_mean_long` | Long-term rolling average |
| `rolling_mean_diff` | Difference between short and long-term means |
| `thresh_warning` | Warning threshold |
| `thresh_failure` | Failure threshold |

**DateTime Entity** (1, defined in `datetime.py`):

| Entity | Description |
|--------|-------------|
| `last_notify_time` | Timestamp of last notification sent |

### 10. Automation Blueprint (`blueprints/spaghetti_detection.yaml`)

Configurable periodic automation for the full detection workflow:

| Input | Description |
|-------|-------------|
| Detection frequency | 1–60 seconds between checks |
| Camera entity | Camera to capture snapshots from |
| Printer light control | Toggle light during detection |
| Notification type | Critical, standard, or none |
| Failure action | Warn, pause print, or stop print |
| Notification service | Target notification service |

### 11. CLI Testing Tool (`addon/detect.py`)

Standalone command-line tool for manual testing and validation:

```
python detect.py image.jpg [options]

Options:
  --weights FILE          Custom model weights
  --det-threshold FLOAT   Detection confidence threshold (default: 0.25)
  --nms-threshold FLOAT   NMS threshold (default: 0.4)
  --preheat               Run dummy inference for initialization
  --cpu                   Force CPU usage (ONNX only)
  --save-detections-to    Save detections to JSON file
  --compare-detections-with  Compare detections against reference JSON
  --render-to FILE        Draw bounding boxes on output image/video
  --print                 Print detections to stdout
```

Supports both images (`.jpg`, `.png`) and videos (`.mp4`, `.avi`) with frame-by-frame processing.

## Data Flow

```
Camera Snapshot URL
        │
        ▼
┌─ HA Automation Blueprint ──────────────────┐
│  Periodic trigger (every N seconds)        │
│  → Calls predict service with image URL    │
└──────────────┬─────────────────────────────┘
               │
               ▼
┌─ HA Custom Integration ───────────────────┐
│  predict service handler                   │
│  → async HTTP GET to ML server             │
│  → Updates number/datetime entities        │
└──────────────┬────────────────────────────┘
               │ HTTP GET /p/?img=<url>
               ▼
┌─ ML Server (Flask) ──────────────────────┐
│  1. Authenticate request (Bearer token)   │
│  2. Download image from URL               │
│  3. Decode image (cv2.imdecode)           │
│  4. Run detection (Darknet or ONNX)       │
│     a. Preprocess (resize, normalize)     │
│     b. Inference (forward pass)           │
│     c. Post-process (NMS, thresholding)   │
│  5. Return JSON detections                │
└──────────────────────────────────────────┘
```

## External Dependencies

| Category | Library | Usage |
|----------|---------|-------|
| ML/CV | OpenCV (`cv2`) | Image decode, resize, color conversion |
| ML/CV | `onnxruntime` | ONNX model inference (GPU/CPU) |
| ML/CV | `numpy` | Array operations, NMS calculations |
| ML/CV | `libdarknet_cpu.so` | Native Darknet YOLO C library |
| Server | Flask | HTTP API framework |
| Server | gunicorn | WSGI production server |
| Server | `requests` | Synchronous HTTP client (image download) |
| Server | `aiohttp` | Async HTTP client (HA integration) |
| HA | `homeassistant` | Core HA framework |
| HA | `voluptuous` | Configuration schema validation |

## Notable Design Decisions

- **Dual inference backends** — Darknet (C) and ONNX with automatic fallback ensures broad hardware compatibility
- **Very low server threshold (0.08)** — Maximizes sensitivity to catch subtle print failures; filtering left to HA automation logic
- **Model weights not in repo** — Referenced via `.url` files; downloaded at build/runtime
- **Token auth is optional** — Can be disabled by leaving `ML_API_TOKEN` empty for local-only deployments
- **No automated test suite** — Validation relies on the CLI tool (`detect.py`) with JSON comparison
- **Rolling statistics in HA entities** — EWM and rolling means enable trend-based alerting rather than single-frame decisions
