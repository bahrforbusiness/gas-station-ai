import os
import cv2
from ultralytics import YOLO
import xml.etree.ElementTree as ET
from xml.dom import minidom

# 1. Load the Model
model = YOLO('yolov8n.pt') 

# 2. Settings - UPDATED PATHS
IMAGE_DIR = r'C:\Users\Admin\Downloads\gas-station-ai\datasets\dataset_plate\photos'
OUTPUT_XML = 'annotations.xml'
LABEL_NAME = 'plate' # Ensure this matches your Label name in CVAT

def create_cvat_xml(image_results):
    annotations = ET.Element('annotations')
    ET.SubElement(annotations, 'version').text = '1.1'
    
    for idx, (img_name, img_w, img_h, boxes) in enumerate(image_results):
        image_tag = ET.SubElement(annotations, 'image', {
            'id': str(idx),
            'name': img_name,
            'width': str(img_w),
            'height': str(img_h)
        })
        
        for box in boxes:
            x1, y1, x2, y2 = box
            ET.SubElement(image_tag, 'box', {
                'label': LABEL_NAME,
                'occluded': '0',
                'source': 'manual',
                'xtl': f"{x1:.2f}",
                'ytl': f"{y1:.2f}",
                'xbr': f"{x2:.2f}",
                'ybr': f"{y2:.2f}",
                'z_order': '0'
            })
            
    xml_str = minidom.parseString(ET.tostring(annotations)).toprettyxml(indent="  ")
    with open(OUTPUT_XML, "w", encoding="utf-8") as f:
        f.write(xml_str)
    print(f"\nSuccess! File saved as: {os.path.abspath(OUTPUT_XML)}")

def run_detection():
    all_results = []
    if not os.path.exists(IMAGE_DIR):
        print(f"Error: Folder not found at {IMAGE_DIR}")
        return

    image_files = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
    print(f"Processing {len(image_files)} images from your directory...")
    
    for img_name in image_files:
        img_path = os.path.join(IMAGE_DIR, img_name)
        img = cv2.imread(img_path)
        if img is None: continue
        h, w = img.shape[:2]
        
        # Detect Vehicles
        results = model.predict(img, classes=[2, 3, 5, 7], conf=0.3, verbose=False)[0]
        
        detected_plates = []
        for box in results.boxes:
            bx1, by1, bx2, by2 = map(float, box.xyxy[0])
            car_w = bx2 - bx1
            car_h = by2 - by1
            
            # Smart Plate Zone Logic:
            # We take a small rectangle at the bottom-center of the car
            p_xtl = bx1 + (car_w * 0.25)
            p_ytl = by1 + (car_h * 0.65)
            p_xbr = bx1 + (car_w * 0.75)
            p_ybr = by1 + (car_h * 0.95)
            
            detected_plates.append([p_xtl, p_ytl, p_xbr, p_ybr])
            
        all_results.append((img_name, w, h, detected_plates))

    create_cvat_xml(all_results)

if __name__ == "__main__":
    run_detection()
