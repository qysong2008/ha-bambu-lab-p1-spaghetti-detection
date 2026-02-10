# CLAUDE.md

## Project Overview

Home Assistant integration + ML addon for detecting 3D printer spaghetti failures on Bambu Lab X1/P1/A1 printers using YOLO object detection via Obico ML server.

## Architecture

- **addon/** — Flask-based ML inference server (gunicorn, port 3333)
- **custom_components/** — Home Assistant custom integration (predict service, number/datetime entities)
- **blueprints/** — HA automation template for periodic detection
- Model: YOLO 416x416, Darknet (.so via ctypes) and ONNX backends
- Fallback chain: GPU Darknet → GPU ONNX → CPU ONNX → CPU Darknet

## Key Files

| File | Purpose |
|------|---------|
| `addon/rootfs/app/server.py` | Flask API: `/p/` predict, `/hc/` health check |
| `addon/rootfs/app/auth.py` | Bearer token auth decorator |
| `addon/rootfs/app/lib/detection_model.py` | Model loader with fallback chain |
| `addon/rootfs/app/lib/darknet.py` | Darknet C bindings (ctypes), `YoloNet` class |
| `addon/rootfs/app/lib/onnx.py` | ONNX runtime inference, `OnnxNet` class, NMS |
| `addon/rootfs/app/lib/geometry.py` | `Box`, `Detection` classes, IoU calculation |
| `addon/rootfs/app/lib/meta.py` | Model metadata parser |
| `addon/detect.py` | CLI tool for manual image/video testing |
| `custom_components/.../number.py` | 12 numeric entities (ewm, rolling means, thresholds) |
| `custom_components/.../datetime.py` | Last notification time entity |
| `custom_components/.../__init__.py` | HA service registration (`predict`) |
| `custom_components/.../config_flow.py` | HA config flow UI |
| `blueprints/spaghetti_detection.yaml` | HA automation blueprint |

## Build & Run

```bash
# Run ML server standalone via Docker
cd addon && docker-compose up

# Run via Home Assistant addon
# Install through HA addon store, exposes port 3333

# CLI testing tool
cd addon && python detect.py <image_or_video> [--cpu] [--render-to output.jpg] [--print]
```

## Key Algorithms

- **NMS (Non-Maximum Suppression)** — Removes overlapping boxes; Darknet uses native C `do_nms_sort()`, ONNX uses Python `nms_cpu()`
- **IoU (Intersection over Union)** — `Box.calc_iou()` in `geometry.py`; used in NMS and detection comparison
- **Image preprocessing** — resize → BGR→RGB → HWC→CHW → normalize [0,1]
- **Detection threshold** — 0.08 (server, very sensitive), 0.25 (CLI default)

## Testing

No automated test suite. Use the CLI tool for manual validation:

```bash
cd addon
python detect.py test.jpg --print                          # Print detections
python detect.py test.jpg --save-detections-to ref.json    # Save reference
python detect.py test.jpg --compare-detections-with ref.json  # Compare runs
python detect.py test.mp4 --render-to output.mp4           # Video with boxes
```

## Code Conventions

- Python 3, async/await for HA integration code
- Flask for ML server API
- ctypes for C library interop (Darknet)
- onnxruntime for ONNX inference
- Home Assistant entity pattern: EntityDescription dataclass + Entity class
- No type annotations enforced, no linter configured
- Apache 2.0 license

## Configuration

- `addon/config.yaml` — Addon ports, env vars (`ML_API_TOKEN`)
- `addon/rootfs/app/model/model.cfg` — YOLO network architecture (416x416)
- `addon/rootfs/app/model/model.meta` — Class names path
- `custom_components/.../manifest.json` — HA integration metadata (domain, version)
- `custom_components/.../services.yaml` — Service schema (obico_host, obico_auth_token, image_url)
