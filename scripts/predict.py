from ultralytics import YOLO

model = YOLO("models/best.pt")

model.predict(
    source="dataset_sample/test/images",
    conf=0.25,
    save=True
)
