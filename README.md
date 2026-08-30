# Gas Station AI

This project detects vehicles, localizes license plates, and reads plate text using computer vision and OCR.

## Overview

The pipeline combines:
- Ultralytics YOLO for vehicle and plate detection
- OpenCV for preprocessing and crop extraction
- EasyOCR for plate recognition
- tracking and matching logic for vehicle-to-plate association

## Project structure

- `main.py` — end-to-end video processing pipeline
- `test_ocr.py` — OCR test flow for an image
- `cv_engine/` — detection, tracking, validation, OCR, and plate handling modules
- `database/` — database models and access logic
- `app/` — API/server app code
- `models/` — trained model checkpoints
- `datasets/` — labeled training data
- `config/` — configuration and dependencies
- `videos/` — video inputs

## Requirements

Use Python 3.10+.

Install the project dependencies:

```bash
pip install -r config/requirements.txt
```

If the requirements file is empty in your local copy, install the needed libraries manually:

```bash
pip install opencv-python ultralytics easyocr supervision torch
```

## Running the app

### OCR test

```bash
python test_ocr.py
```

### Full video pipeline

```bash
python main.py
```

## Notes

- This repo includes large generated outputs and model files that are usually not suitable for direct GitHub commits.
- The provided `.gitignore` is intended to keep the repository clean for GitHub upload.
- If you want to keep model files in GitHub, enable Git LFS or upload the models separately.

## GitHub upload

From the project root:

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/gas-station-ai.git
git push -u origin main
```

## License

This project is intended for research and local development use unless a separate license is added by the author.
