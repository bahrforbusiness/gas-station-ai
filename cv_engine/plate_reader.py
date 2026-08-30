import easyocr

class PlateReader:

    def __init__(self):
        self.reader = easyocr.Reader(
            ['en'],
            gpu=False
        )

    def read_plate(self, image):

        results = self.reader.readtext(image)

        if not results:
            return None

        best = max(results, key=lambda x: x[2])

        return best[1]