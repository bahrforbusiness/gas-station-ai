class PlateMatcher:

    @staticmethod
    def find_vehicle_for_plate(plate_box, vehicle_detections):

        px1, py1, px2, py2 = plate_box

        for i in range(len(vehicle_detections.xyxy)):

            vx1, vy1, vx2, vy2 = vehicle_detections.xyxy[i]

            if (
                px1 >= vx1 and
                py1 >= vy1 and
                px2 <= vx2 and
                py2 <= vy2
            ):
                return i

        return None