import cv2
import easyocr
import torch
from ultralytics import YOLO

# =========================
# Load Models
# =========================

plate_model = YOLO("models/license_plate_detector.pt")

reader = easyocr.Reader(
    ['ar', 'en'],
    gpu=torch.cuda.is_available()
)

# =========================
# Load Image
# =========================

image_path = "1620.jpg"

image = cv2.imread(image_path)

if image is None:
    print("Image not found!")
    exit()

# =========================
# Detect Plate
# =========================

results = plate_model(
    image,
    conf=0.15,
    verbose=False
)

print("Plates detected:", len(results[0].boxes))

if len(results[0].boxes) == 0:
    print("No plate detected.")
    exit()

# =========================
# Process Every Plate
# =========================

for i, box in enumerate(results[0].boxes):

    x1, y1, x2, y2 = map(int, box.xyxy[0])

    margin = 20

    x1 = max(0, x1 - margin)
    y1 = max(0, y1 - margin)

    x2 = min(image.shape[1], x2 + margin)
    y2 = min(image.shape[0], y2 + margin)

    plate_crop = image[y1:y2, x1:x2]

    # تكبير الصورة
    plate_crop = cv2.resize(
        plate_crop,
        None,
        fx=4,
        fy=4,
        interpolation=cv2.INTER_CUBIC
    )

    save_path = f"plate_test_{i}.jpg"

    cv2.imwrite(save_path, plate_crop)

    print(f"Saved: {save_path}")

    # =========================
    # OCR
    # =========================

    gray = cv2.cvtColor(
        plate_crop,
        cv2.COLOR_BGR2GRAY
    )

    ocr_results = reader.readtext(gray)

    print("\nDetected Text:")

    for (_, text, confidence) in ocr_results:

        print(
            f"Text: {text} | Confidence: {confidence:.2f}"
        )

# =========================
# Show Detection
# =========================

annotated = results[0].plot()

cv2.imshow("Plate Detection", annotated)

cv2.waitKey(0)
cv2.destroyAllWindows()