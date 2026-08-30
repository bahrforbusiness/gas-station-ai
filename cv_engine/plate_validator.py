import re


class PlateValidator:

    def __init__(self):
        self.best_results = {}

    def clean(self, text):

        text = text.upper().strip()

        text = re.sub(r"[^A-Z0-9\u0600-\u06FF ]", "", text)

        return text

    def update(self, vehicle_id, text, confidence):

        text = self.clean(text)

        if len(text) < 3:
            return None

        if vehicle_id not in self.best_results:

            self.best_results[vehicle_id] = {
                "text": text,
                "confidence": confidence
            }

            return text

        if confidence > self.best_results[vehicle_id]["confidence"]:

            self.best_results[vehicle_id] = {
                "text": text,
                "confidence": confidence
            }

        return self.best_results[vehicle_id]["text"]