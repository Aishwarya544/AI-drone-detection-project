import cv2
import os
import time
import csv
import requests
from datetime import datetime
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import platform

COOLDOWN_SECONDS = 2
SOUND_ALERT = True

def create_output_dir():
    output_dir = "captured_images"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    return output_dir                                       

def get_location_data():
    try:
        response = requests.get("http://ip-api.com/json/")
        data = response.json()
        return {
            "latitude": data.get("lat"),
            "longitude": data.get("lon"),
            "city": data.get("city"),
            "region": data.get("regionName"),
            "country": data.get("country")
        }
    except:
        return {"latitude": None, "longitude": None, "city": "Unknown", "region": "", "country": ""}

def save_metadata(filename, location, confidence, timestamp, person_count):
    with open("detection_log.csv", mode="a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([timestamp, filename, confidence, person_count, location["latitude"], location["longitude"], location["city"], location["region"], location["country"]])
                                                                        
def play_beep():                                      
    if not SOUND_ALERT:
        return
    try:
        if platform.system() == "Windows":
            import winsound
            winsound.Beep(1000, 200)
        else:
            os.system('play -nq -t alsa synth 0.2 sine 1000')
    except Exception as e:
        print(f"Beep error: {e}")

def draw_info_on_image(image_path, location, confidence, timestamp, person_crop=None, person_count=1):
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except:
        font = ImageFont.load_default()       
                                                    

    info_lines = [
        f"📍 {location['city']}, {location['region']}, India",
        f"🧭 Lat: {location['latitude']} | Lon: {location['longitude']}",
        f"⏰ {timestamp}",
        f"🎯 Confidence: {confidence:.2f}",
        f"🚨 ALERT: {person_count} Person{'s' if person_count > 1 else ''} Detected!"
    ]

    y = 10
    for line in info_lines:
        draw.text((10, y), line, font=font, fill=(255, 0, 0))
        y += 25

    if person_crop is not None:
        thumb = cv2.resize(person_crop, (100, 100))
        thumb_pil = Image.fromarray(cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB))
        img.paste(thumb_pil, (img.width - 110, 10))

    img.save(image_path)
                                                                        
def main():                                                        
    output_dir = create_output_dir()
    location_data = get_location_data()
    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    last_capture_time = 0
    detection_counter = 0

    if not os.path.exists("detection_log.csv"):
        with open("detection_log.csv", mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Timestamp", "Image Filename", "Confidence", "Person Count", "Latitude", "Longitude", "City", "Region", "Country"])

    print("📡 Monitoring started. Press 'q' to quit.")

    while True:                                                                       
         ret, frame = cap.read()                           
        if not ret:
            print("Error: Failed to capture frame.")
            break
         results = model(frame)[0]
        current_time = time.time()
        person_detected = False
        best_conf = 0
        best_crop = None
    person_count = sum(1 for box in results.boxes if model.names[int(box.cls[0])] == "person")
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]
            if label == "person":
                person_detected = True
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                if conf > best_conf:                    
                    best_conf = conf
                    best_crop = frame[y1:y2, x1:x2]
                                                                  
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{label}: {conf:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        if person_detected and (current_time - last_capture_time) > COOLDOWN_SECONDS:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(output_dir, f"person_detected_{timestamp}.jpg")
            cv2.imwrite(filename, frame)

            draw_info_on_image(
                filename,
                location_data,
                best_conf,
                timestamp,
                person_crop=best_crop,
                person_count=person_count
            )
            save_metadata(filename, location_data, best_conf, timestamp, person_count)
            play_beep()
                                                                 

 print(f"📸 Saved: {filename}")
            detection_counter += 1
            last_capture_time = current_time

        cv2.putText(frame, "Monitoring...", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"Detections: {detection_counter}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        cv2.imshow("YOLOv8 Person Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("👋 Quitting...")
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"✅ Done. Total detections: {detection_counter}")
                                                  

                                                                 
if _name_ == "_main_":
    try:
        main()
    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user.")
        cv2.destroyAllWindows()
