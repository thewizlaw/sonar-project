from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(
    data="data_combined.yaml",
    epochs=5,
    imgsz=640,
    batch=4
)
