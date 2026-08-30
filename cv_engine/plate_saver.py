import cv2


class PlateSaver:

    def __init__(self):
        self.best_plate_area = {}

    def save(self, frame, plate_box, vehicle_id):

        x1, y1, x2, y2 = map(int, plate_box)

        margin = 10

        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)

        x2 = min(frame.shape[1], x2 + margin)
        y2 = min(frame.shape[0], y2 + margin)

        plate_crop = frame[y1:y2, x1:x2]

        if plate_crop.size == 0:
            return None

        area = (x2 - x1) * (y2 - y1)

        if vehicle_id not in self.best_plate_area:
            self.best_plate_area[vehicle_id] = 0

        if area <= self.best_plate_area[vehicle_id]:
            return None

        self.best_plate_area[vehicle_id] = area

        plate_crop = cv2.resize(
            plate_crop,
            None,
            fx=4,
            fy=4,
            interpolation=cv2.INTER_CUBIC
        )

        cv2.imwrite(
            f"plates/plate_{vehicle_id}.jpg",
            plate_crop
        )
        
        print(f"Updated best plate for Vehicle {vehicle_id}")

        return plate_crop
    
    