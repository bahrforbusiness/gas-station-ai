import cv2
import easyocr
import torch
import re  


class OCRReader:
    
    def __init__(self):

        self.reader = easyocr.Reader(
            ['ar', 'en'],
            gpu=torch.cuda.is_available()
        )

    def preprocess(self, image):

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        gray = cv2.resize(
            gray,
            None,
            fx=3,
            fy=3,
            interpolation=cv2.INTER_CUBIC
        )

        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        _, thresh = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        return thresh

    def clean_text(self, text):

        text = re.sub(r"[^\w\s]", "", text)

        return text.strip()

    def read(self, image):
        
        print("OCR started")

        image = self.preprocess(image)

        results = self.reader.readtext(image)

        best_text = ""
        best_conf = 0

        for (_, text, conf) in results:

            text = self.clean_text(text)

            if conf > best_conf:

                best_conf = conf
                best_text = text

        return best_text, best_conf