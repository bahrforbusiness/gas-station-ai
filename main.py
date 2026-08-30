import cv2
import os
import supervision as sv
from cv_engine.detection import VehicleDetector
from cv_engine.tracking import VehicleTracker
from cv_engine.plate_detection import PlateDetector
from cv_engine.plate_matcher import PlateMatcher
from cv_engine.plate_saver import PlateSaver
from cv_engine.ocr_reader import OCRReader
from cv_engine.plate_validator import PlateValidator


detector = VehicleDetector()
tracker = VehicleTracker()
plate_detector = PlateDetector()
plate_saver = PlateSaver()
ocr_reader = OCRReader()
validator = PlateValidator()


os.makedirs("plates", exist_ok=True)

video = cv2.VideoCapture("videos/test4.mp4")

box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()
plate_box_annotator = sv.BoxAnnotator()

paused = False
frame = None 

while True:
    
    wait_time = 0 if paused else 1
    key = cv2.waitKey(wait_time) & 0xFF

    
    if key == ord(' '):
        paused = not paused
        print("Status: " + ("Paused" if paused else "Running"))
    
    if key == ord('q') or key == 27: 
        break
        
    if paused and key == ord('n'):
        
        pass 
    elif paused:
        
        if frame is not None:
            cv2.imshow("Tracking", frame)
        continue

    
    ret, frame = video.read()
    if not ret:
        break

    result = detector.detect(frame)
    print(type(result))
    print(len(result))
    detections = sv.Detections.from_ultralytics(result)
    

    vehicle_classes = [2, 3, 5, 7]
    mask = [cls in vehicle_classes for cls in detections.class_id]
    detections = detections[mask]
    detections = tracker.update(detections)

    plate_results = plate_detector.detect(frame)

    plate_detections = sv.Detections.from_ultralytics(
        plate_results[0]
    )

    print("Plates detected:", len(plate_detections))

    for plate_box in plate_detections.xyxy:
        vehicle_index = PlateMatcher.find_vehicle_for_plate(
            plate_box,
            detections
        )

        if vehicle_index is None:
            continue

        vehicle_id = int(detections.tracker_id[vehicle_index])
        
        plate_crop = plate_saver.save(
            frame,
            plate_box,
            vehicle_id
        )

        if plate_crop is None:
            continue

        text, confidence = ocr_reader.read(plate_crop)

        plate = validator.update(
            vehicle_id,
            text,
            confidence
            )

        if plate is None:
            continue

        print("=" * 50)
        print(f"Vehicle ID : {vehicle_id}")
        print(f"Plate      : {plate}")
        print(f"Confidence : {confidence:.2f}")
        

    frame = plate_box_annotator.annotate(
        frame,
        plate_detections
    )
    print(detections.tracker_id)

    labels = [f"ID {tracker_id}" for tracker_id in detections.tracker_id]
    frame = box_annotator.annotate(frame, detections)
    frame = label_annotator.annotate(frame, detections, labels)

    
    cv2.imshow("Tracking", frame)

video.release()
cv2.destroyAllWindows()