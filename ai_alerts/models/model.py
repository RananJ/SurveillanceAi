import argparse
from pathlib import Path
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate YOLOv11 PPE detector.")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data.yaml", help="Path to data.yaml")
    parser.add_argument(
        "--weights",
        type=Path,
        default=REPO_ROOT / "runs" / "detect" / "yolov11_custom" / "weights" / "best.pt",
        help="Starting weights path",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--name", type=str, default="yolov11_custom")
    parser.add_argument(
        "--device",
        default=0 if torch.cuda.is_available() else "cpu",
        help="CUDA device index or 'cpu'",
    )
    parser.add_argument("--skip-predict", action="store_true", help="Skip test set prediction after validation")
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"CUDA AVAILABLE: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"DEVICE: {torch.cuda.get_device_name(0)}")
        print("CUDA VRAM:", torch.cuda.get_device_properties(0).total_memory / 1e9, "GB")
    else:
        print("CUDA is not available. Using CPU.")

    data_path = args.data if args.data.is_absolute() else (REPO_ROOT / args.data)
    if not data_path.exists():
        print(f"ERROR: data.yaml file not found at {data_path}!")
        return

    weights_path = args.weights if args.weights.is_absolute() else (REPO_ROOT / args.weights)
    model = YOLO(str(weights_path))

    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        patience=10,
        imgsz=args.imgsz,
        workers=args.workers,
        device=args.device,
        pretrained=True,
        batch=args.batch,
        amp=torch.cuda.is_available(),
        name=args.name,
        verbose=True,
        cache=True,
    )

    print("--- Starting Validation ---")
    best_model = Path(results.save_dir) / "weights" / "best.pt"
    if not best_model.exists() and getattr(model, "trainer", None) is not None:
        best_model = Path(model.trainer.best)
    trained_model = YOLO(str(best_model))
    eval_results = trained_model.val()
    print("Evaluation Results:", eval_results)

    if not args.skip_predict:
        print("--- Starting Prediction on Test Set ---")
        test_dir = REPO_ROOT / "dataset" / "images" / "test"
        trained_model.predict(source=str(test_dir), conf=0.5, iou=0.7, save=True)
        print("Prediction complete. Results saved in the 'runs/detect' directory.")


if __name__ == "__main__":
    main()
