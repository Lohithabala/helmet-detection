"""Fine-tune YOLOv8n, then evaluate on the held-out test set."""
import shutil

from ultralytics import YOLO


def main():
    model = YOLO("yolov8n.pt")  # pretrained weights
    model.train(data="data/data.yaml", epochs=30, imgsz=640, batch=16,
                patience=8, seed=42)
    shutil.copy(model.trainer.best, "best.pt")

    metrics = YOLO("best.pt").val(data="data/data.yaml", split="test")
    print(f"Test mAP@0.5: {metrics.box.map50:.3f}")
    for i, class_id in enumerate(metrics.box.ap_class_index):
        print(f"  {metrics.names[int(class_id)]}: {metrics.box.ap50[i]:.3f}")


if __name__ == "__main__":
    main()
