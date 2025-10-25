from ultralytics import YOLO

# --- Load the latest pre-trained models ---
# These models are downloaded automatically by the YOLO library
model_det = YOLO('yolov8n.pt')      # Nano (n) for Object Detection
model_seg = YOLO('yolov8n-seg.pt')  # Nano (n) for Segmentation
model_pose = YOLO('yolov8n-pose.pt')# Nano (n) for Pose Estimation

# --- Export all three to the ONNX format ---
# imgsz=640 sets the image input size; 
# MemryX can handle various sizes, but 640 is a standard for YOLO models.
print("--- Exporting YOLOv8-Detection to ONNX ---")
model_det.export(format='onnx', imgsz=640)

print("--- Exporting YOLOv8-Segmentation to ONNX ---")
model_seg.export(format='onnx', imgsz=640)

print("--- Exporting YOLOv8-Pose to ONNX ---")
model_pose.export(format='onnx', imgsz=640)

print("Export process complete. Check folder for .onnx files.")