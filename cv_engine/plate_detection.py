from ultralytics import YOLO


class PlateDetector:

    def __init__(self):
        self.model = YOLO(
            "models/license_plate_detector.pt"
        )

    def detect(self, image, conf=0.15):
        return self.model(
            image,
            conf=conf,
            verbose=False
        )