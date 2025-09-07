from ultralytics import YOLO
import os
from utils import read_geotiff_metadata, save_as_geotiff

# Load a model
model = YOLO("models/yolo11n-seg.pt")  # load an official model
#model = YOLO("path/to/best.pt")  # load a custom model

# Create result folder if it doesn't exist
os.makedirs("result", exist_ok=True)

# Input source - change this as needed
#source = "https://ultralytics.com/images/bus.jpg"  # predict on an image
source = "/home/adedi/Documents/Tugas_Akhir/Data/File Agisoft/atr.tif" # predict on an image
#source = "path/to/your/video.mp4"  # predict on a video
#source = 0  # webcam

# Predict with the model
results = model(source)

# Check if source is webcam (source=0) or not
is_webcam = source == 0

# Access the results
for i, result in enumerate(results):
    xywh = result.boxes.xywh  # center-x, center-y, width, height
    xywhn = result.boxes.xywhn  # normalized
    xyxy = result.boxes.xyxy  # top-left-x, top-left-y, bottom-right-x, bottom-right-y
    xyxyn = result.boxes.xyxyn  # normalized
    names = [result.names[cls.item()] for cls in result.boxes.cls.int()]  # class name of each box
    confs = result.boxes.conf  # confidence score of each box
    
    # Save result with bounding boxes
    if not is_webcam:
        # Save to result folder for non-webcam inputs
        # Find next available filename
        counter = 0
        while True:
            if counter == 0:
                filename = "result/result.jpg"
            else:
                filename = f"result/result{counter}.jpg"
            
            if not os.path.exists(filename):
                break
            counter += 1
        
        result.save(filename=filename)
        print(f"Result saved as {filename}")
    else:
        # For webcam, just show without saving
        result.show()