from ultralytics import YOLO

class VehicleDetector:

    def __init__(self):
        self.model = YOLO("yolov8s.pt")

    def detect(self, frame):
        return self.model(frame, verbose=False)[0]