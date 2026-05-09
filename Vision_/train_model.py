import torch
from ultralytics import YOLO

DATA_YAML = "/Users/tanmayjaipuriar/Downloads/Dark_Pattern/Asian heart/Vision_Dataset/data.yaml"
DEVICE = 0 if torch.cuda.is_available() else "cpu"
EPOCHS = 70
IMG_SIZE = 640
BATCH_SIZE = 16 if torch.cuda.is_available() else 8
LEARNING_RATE = 0.001


def train_model():
    print("\n" + "=" * 60)
    print("Starting YOLOv8m training (Advanced Accuracy Setup)")
    print("=" * 60 + "\n")

    model = YOLO("yolov8m.pt")

    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        lr0=LEARNING_RATE,
        device=DEVICE,
        patience=20,
        workers=2,
        cache=False,
        verbose=True,
        augment=True,
        mosaic=1.0,
        degrees=10,
        translate=0.1,
        scale=0.5,
    )

    print("\nTraining metrics:")
    for key, value in results.results_dict.items():
        print(f"{key}: {value}")

    print("\nBest model saved at: runs/detect/train/weights/best.pt")
    return model, results


if __name__ == "__main__":
    train_model()
    print("\nTraining Completed Successfully!")