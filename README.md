# RoadGuard AI

RoadGuard AI is a Python and Streamlit application for analyzing road-scene images and videos with a YOLO object-detection model. It is designed for rapid visual inspection of vehicles, pedestrians, motorcycles, bicycles, and other objects detected in uploaded media.

> **Safety note:** RoadGuard AI is a general-purpose visual analysis tool. It does not provide validated collision-risk predictions and must not be used as a substitute for attentive driving, road-safety systems, or professional traffic analysis.

## Features

### Implemented in the Streamlit app

- Upload and analyze road-scene images
- Upload and analyze MP4, AVI, MOV, or MKV videos
- Select a YOLO model or local weights file
- Adjust the detection confidence threshold
- Display the original and annotated image side by side
- Preview the latest annotated sampled video frame
- Report detected object classes and counts
- Display detection totals in a bar chart and table
- Download detection counts as a CSV file
- Choose video frame sampling and maximum sampled-frame limits
- Run locally on CPU and use CPU-friendly YOLO weights

### Included research modules

The `src/` directory also contains a modular foundation for a broader collision-analysis system:

- **`src/detector.py`** — lazy-loaded YOLO detection for supported road-user classes
- **`src/tracker.py`** — tracking interfaces and track state structures
- **`src/feature_extractor.py`** — 12-frame feature extraction values for temporal analysis
- **`src/temporal_model.py`** — GRU and LSTM model definitions for temporal risk modeling
- **`config.py`** — central paths, environment settings, datasets, thresholds, and training configuration

These modules are experimental and not fully integrated into the current Streamlit interface. In particular, `app.py` currently performs direct YOLO detection and does not expose collision-risk scoring from the GRU/LSTM model.

## Supported input

### Images

- JPG / JPEG
- PNG
- BMP
- WebP

### Videos

- MP4
- AVI
- MOV
- MKV

MP4 with H.264 encoding is recommended for the broadest compatibility.

## Technology stack

- **Language:** Python
- **Web interface:** Streamlit
- **Object detection:** Ultralytics YOLO
- **Video processing:** OpenCV
- **Image processing:** Pillow and NumPy
- **Temporal models:** PyTorch GRU and LSTM classes
- **Hosting configuration:** Streamlit Community Cloud-compatible system packages

## Project structure

```text
RoadGuardAI/
├── app.py                         # Main Streamlit application and current UI
├── config.py                      # Paths, model settings, datasets, and thresholds
├── requirements.txt               # Python dependencies
├── packages.txt                   # Linux system packages for deployment
├── yolov8n.pt                     # Bundled/default YOLOv8 Nano weights
├── src/
│   ├── detector.py                # YOLO detection wrapper
│   ├── tracker.py                 # Tracking interface and track structures
│   ├── feature_extractor.py       # 12-feature temporal feature extraction
│   └── temporal_model.py          # GRU and LSTM risk-model definitions
├── .streamlit/
│   └── config.toml                # Streamlit upload and security settings
├── install_torch.py               # Experimental Windows/Python 3.14 torch installer
├── install_torch2.py              # Additional torch installation helper
├── install_torch_manual.py        # Manual torch installation helper
├── install_ultralytics.py         # Ultralytics installation helper
└── README.md
```

## How it works

### Image workflow

1. The user uploads an image.
2. Streamlit opens the image and converts it to RGB.
3. A YOLO model predicts objects with the selected confidence threshold.
4. Ultralytics returns bounding boxes and class names.
5. The app plots annotated output and summarizes detections by class.
6. Users can view the chart/table or download the results as CSV.

### Video workflow

1. The user uploads a video.
2. The app saves it temporarily and opens it with OpenCV.
3. Frames are read according to the configured sampling interval.
4. Each sampled frame is sent through the YOLO model.
5. Detection counts are accumulated across sampled frames.
6. A preview of the latest annotated frame and aggregate counts are displayed.
7. Temporary video files are released and removed after analysis.

## Requirements

- Python 3.10 or newer is recommended
- Internet access for the first download of a YOLO model, if weights are not bundled or preinstalled
- At least 4 GB of RAM is recommended
- A modern browser
- Optional: a GPU for faster inference, although the app and configuration are currently CPU-oriented

Main Python dependencies:

```text
streamlit>=1.50.0
ultralytics>=8.0.0
opencv-python-headless>=4.7.0
Pillow>=10.0.0
```

PyTorch is required by Ultralytics and can be installed automatically as part of the Ultralytics dependency chain.

## Installation

### Windows — PowerShell

```powershell
git clone https://github.com/shaikabdulkalam959-art/RoadGuardAI.git
cd RoadGuardAI

py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Linux / macOS

```bash
git clone https://github.com/shaikabdulkalam959-art/RoadGuardAI.git
cd RoadGuardAI

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
``>

On Linux, OpenCV may require the system libraries listed in `packages.txt`:

```bash
sudo apt-get update
sudo apt-get install -y libgl1 libglib2.0-0
```

## Running the app

Start the Streamlit server from the repository root:

```bash
streamlit run app.py
```

Or use an explicit local address and port:

```bash
streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open:

```text
http://127.0.0.1:8501
```

## Using the application

1. Start the app and wait for the page to load.
2. In the sidebar, choose **Image** or **Video**.
3. Enter a model name or a local weights path.
4. Adjust the detection confidence threshold.
5. For videos, set:
   - **Analyze every Nth frame** — the larger the interval, the faster the analysis
   - **Maximum sampled frames** — limits how many frames are analyzed
6. Upload a supported file.
7. Click **Analyze**.
8. Review annotated output, class counts, and detection charts.
9. Download the detection summary if needed.

The default `yolov8n.pt` is included in the repository and optimized for speed, not maximum accuracy.

## Configuration

Environment variables used by `config.py` include:

| Variable | Purpose | Default |
|---|---|---|
| `ROADGUARD_ENV` | Environment name | `development` |
| `ROADGUARD_CPU_ONLY` | Forces CPU-oriented execution | `1` |
| `ROADGUARD_YOLO_MODEL` | Default YOLO model or weights | `yolov8n.pt` |
| `ROADGUARD_YOLO_IMG_SIZE` | YOLO inference image size | `640` |

The Streamlit server is configured in `.streamlit/config.toml`:

- Usage statistics are disabled
- Maximum upload size is 500 MB
- XSRF protection is enabled

## Future and experimental work

The repository includes building blocks for a more advanced system, but some features still require implementation or integration:

- Persistent object identity across frames
- Real ByteTrack or BoT-SORT matching
- Fully populated temporal feature sequences
- Trained GRU/LSTM collision-risk weights
- Validated probability thresholds
- Dataset preparation and model training pipelines
- Automatic calibration and performance reporting
- Model and tracker unit tests
- Exported analysis reports and annotated videos

Do not interpret the values in `RISK_THRESHOLDS` or `predict_risk()` as medically, statistically, or operationally validated until a trained model and evaluation process have been established.

## Troubleshooting

### The model cannot be loaded

- Confirm that `yolov8n.pt` or the selected weights file exists.
- Verify that Ultralytics is installed.
- If downloading weights, confirm internet access and retry.
- Try an absolute local path for custom weights.

### A video cannot be opened

- Convert the video to MP4 using H.264 encoding.
- Try AVI if MP4 remains unsupported.
- Reduce the resolution or file size.
- Confirm that OpenCV and its system dependencies are installed.

### The app is slow

- Increase the video frame sampling interval.
- Lower the maximum sampled-frame count.
- Use a smaller YOLO model such as YOLOv8 Nano.
- Run on a machine with a compatible GPU if the Ultralytics environment has GPU support.

### No objects are detected

- Lower the confidence threshold.
- Confirm that the uploaded scene contains recognizable classes.
- Try a more capable YOLO weights file.
- Note that the general-purpose COCO model has a fixed set of classes.

## Contributing

Contributions are welcome. Useful contributions include:

- Fixing tracker persistence and identity matching
- Integrating the detection, tracking, feature, and temporal modules
- Adding trained and evaluated risk models
- Improving video codec compatibility
- Adding automated tests
- Adding Docker or deployment documentation
- Improving accessibility and mobile layout

Before submitting a pull request:

1. Create a feature branch.
2. Test image and video uploads locally.
3. Document new configuration variables.
4. Avoid committing model downloads, datasets, generated files, or credentials.
5. Clearly document whether any new risk or safety claim is validated.

## License

No license file is currently included. Until a license is added, the repository is not explicitly available for reuse or redistribution under an open-source license.

## Disclaimer

RoadGuard AI is intended for software development and demonstration purposes. Detection results may contain false positives, false negatives, or inaccuracies caused by image quality, occlusion, weather, lighting, camera movement, model limitations, or codec issues. It must not be used for autonomous driving decisions or real-time safety-critical operations.