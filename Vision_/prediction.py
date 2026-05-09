import os
import argparse
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO


MODEL_DEFAULT = os.path.join("runs", "detect", "train", "weights", "best.pt")


VISION_LABEL_EXPLANATIONS = {
    "ACTIVITY MESSAGE": "The highlighted region appears to show another user's activity, which can create social pressure or perceived demand.",
    "ATTENTION DISTRACTION": "The highlighted region appears designed to draw attention away from other choices or important information.",
    "COUNTDOWN TIMER": "The highlighted region appears to contain a countdown or time-limit cue, which can pressure users into quick decisions.",
    "DEFAULT CHOICE": "The highlighted region appears to contain a preselected or visually favored option that may steer the user's choice.",
    "DISGUISED ADS": "The highlighted region appears to make promotional content look like normal content or navigation.",
    "FORCED INTERACTION": "The highlighted region appears to require interaction before the user can continue or reach the desired goal.",
    "GAMIFICATION": "The highlighted region appears to use game-like rewards, progress, or incentives to influence user behavior.",
    "HIDDEN COST": "The highlighted region appears related to extra costs, fees, or charges that may not be obvious at first.",
    "HIGH DEMAND MESSAGE": "The highlighted region appears to show high demand or popularity, which can create pressure to act quickly.",
    "LIMITED TIME MESSAGE": "The highlighted region appears to show a temporary offer or deadline, which can create urgency pressure.",
    "LOW STOCK MESSAGE": "The highlighted region appears to show limited availability or low stock, which can create scarcity pressure.",
    "NAGGING": "The highlighted region appears to repeatedly push the user toward an action or make refusal inconvenient.",
}


def label_explanation(label):
    return VISION_LABEL_EXPLANATIONS.get(
        label,
        "The highlighted region was selected because the detector found visual evidence matching this dark-pattern class.",
    )


def confidence_explanation(label, confidence):
    return (
        f"The detector assigned {confidence * 100:.1f}% confidence to {label}. "
        "This score reflects how strongly the region matched patterns learned for this visual class."
    )


def xai_explanation(label, xai_path=None):
    if xai_path:
        return (
            "The XAI heatmap highlights image areas where hiding pixels changed the detector's confidence. "
            f"Hotter areas are the regions that most supported the {label} detection."
        )
    return "XAI heatmap was not generated for this detection. Run prediction with --xai to create an occlusion-based visual explanation."


def load_model(model_path=None):
    if model_path and os.path.exists(model_path):
        mp = model_path
    elif os.path.exists(MODEL_DEFAULT):
        mp = MODEL_DEFAULT
    else:
        # fallback to pretrained backbone if no trained weights found
        mp = "yolov8n.pt"

    model = YOLO(mp)
    return model


def draw_boxes_on_image(img, boxes, labels, confs, color=(0, 255, 0)):
    for (x1, y1, x2, y2), lab, conf in zip(boxes, labels, confs):
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        caption = f"{lab} {conf:.2f}"
        (w, h), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - 18), (x1 + w + 6, y1), color, -1)
        cv2.putText(img, caption, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return img


def detection_score(results):
    """Return a simple scalar score for a prediction result.

    We use the sum of detection confidences so the occlusion map can measure
    how much the model's overall detection strength changes when a patch is hidden.
    """
    if not results:
        return 0.0

    r = results[0]
    if not hasattr(r, "boxes") or r.boxes is None or len(r.boxes) == 0:
        return 0.0

    conf = r.boxes.conf
    if hasattr(conf, "cpu"):
        conf = conf.cpu().numpy()
    else:
        conf = np.array(conf)
    return float(np.sum(conf))


def occlusion_heatmap(model, image_path, base_conf=0.25, grid_size=64, device=None):
    """Create a simple occlusion-sensitivity heatmap for one image.

    The image is divided into square patches. Each patch is temporarily hidden,
    the detector is re-run, and the confidence drop is used as importance.
    Larger values mean that patch mattered more for the model's prediction.
    """
    image_path = str(image_path)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found or unreadable: {image_path}")

    h, w = img.shape[:2]
    heatmap = np.zeros((h, w), dtype=np.float32)

    base_results = model.predict(source=image_path, imgsz=640, conf=base_conf, device=device)
    base_score = detection_score(base_results)

    # If the model finds nothing, return an empty heatmap rather than guessing.
    if base_score <= 0:
        return heatmap, base_score

    for y in range(0, h, grid_size):
        for x in range(0, w, grid_size):
            occluded = img.copy()
            y2 = min(y + grid_size, h)
            x2 = min(x + grid_size, w)
            occluded[y:y2, x:x2] = 0

            tmp_path = None
            try:
                # Run the detector on the occluded image in-memory via a temp file path.
                # Ultralytics predict supports file paths reliably, so we use a short-lived file.
                tmp_path = os.path.join(os.path.dirname(image_path), f".__occlude_{x}_{y}.jpg")
                cv2.imwrite(tmp_path, occluded)
                occluded_results = model.predict(source=tmp_path, imgsz=640, conf=base_conf, device=device)
                occluded_score = detection_score(occluded_results)
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass

            importance = max(base_score - occluded_score, 0.0)
            heatmap[y:y2, x:x2] = importance

    # Smooth and normalize for overlay.
    heatmap = cv2.GaussianBlur(heatmap, (0, 0), sigmaX=max(grid_size / 2, 1))
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()

    return heatmap, base_score


def overlay_heatmap(image, heatmap, alpha=0.4):
    heat_uint8 = np.uint8(255 * np.clip(heatmap, 0, 1))
    colored = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(image, 1 - alpha, colored, alpha, 0)
    return overlay


def predict_image(model, image_path, out_path=None, conf_thresh=0.25, show=False, xai=False, xai_grid=64, xai_alpha=0.4):
    image_path = str(image_path)
    results = model.predict(source=image_path, imgsz=640, conf=conf_thresh, device=model.device)
    if len(results) == 0:
        raise RuntimeError("No results returned from model")

    r = results[0]

    # Extract boxes, scores, classes
    boxes = []
    confs = []
    classes = []

    if hasattr(r, "boxes") and r.boxes is not None and len(r.boxes) > 0:
        xyxy = r.boxes.xyxy.cpu().numpy() if hasattr(r.boxes.xyxy, 'cpu') else np.array(r.boxes.xyxy)
        confs = (r.boxes.conf.cpu().numpy() if hasattr(r.boxes.conf, 'cpu') else np.array(r.boxes.conf)).tolist()
        cls_ids = (r.boxes.cls.cpu().numpy().astype(int) if hasattr(r.boxes.cls, 'cpu') else np.array(r.boxes.cls).astype(int)).tolist()

        names = model.names
        for box, cid, c in zip(xyxy, cls_ids, confs):
            boxes.append(box.tolist())
            classes.append(names[int(cid)])
            # confs already has

    # Load image with OpenCV and draw boxes
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found or unreadable: {image_path}")

    if boxes:
        img = draw_boxes_on_image(img, boxes, classes, confs)

    if out_path is None:
        out_path = os.path.splitext(image_path)[0] + "_pred.jpg"

    cv2.imwrite(out_path, img)

    if show:
        cv2.imshow("Prediction", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    xai_path = None

    if xai:
        heatmap, base_score = occlusion_heatmap(
            model,
            image_path,
            base_conf=conf_thresh,
            grid_size=xai_grid,
            device=model.device,
        )
        xai_img = overlay_heatmap(img, heatmap, alpha=xai_alpha)
        xai_path = os.path.splitext(out_path)[0] + "_xai.jpg"
        cv2.imwrite(xai_path, xai_img)

    # return results summary
    detections = []
    for lab, conf, box in zip(classes, confs, boxes):
        detections.append({
            "label": lab,
            "conf": float(conf),
            "confidence": float(conf),
            "box": [int(x) for x in box],
            "label_explanation": label_explanation(lab),
            "confidence_explanation": confidence_explanation(lab, float(conf)),
            "xai_explanation": xai_explanation(lab, xai_path),
        })

    return out_path, detections, xai_path


def process_path(model, path, out_dir=None, conf=0.25, show=False, xai=False, xai_grid=64, xai_alpha=0.4):
    p = Path(path)
    if out_dir is None:
        out_dir = p.parent
    else:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    if p.is_file():
        out_path, dets, xai_path = predict_image(
            model,
            p,
            out_path=str(out_dir / (p.stem + "_pred.jpg")),
            conf_thresh=conf,
            show=show,
            xai=xai,
            xai_grid=xai_grid,
            xai_alpha=xai_alpha,
        )
        print(f"Saved: {out_path}")
        print("Detections:", dets)
        if xai_path:
            print(f"XAI heatmap saved: {xai_path}")
    elif p.is_dir():
        for imgfile in sorted(p.glob("*.jpg")) + sorted(p.glob("*.png")) + sorted(p.glob("*.jpeg")):
            out_path, dets, xai_path = predict_image(
                model,
                imgfile,
                out_path=str(out_dir / (imgfile.stem + "_pred.jpg")),
                conf_thresh=conf,
                show=show,
                xai=xai,
                xai_grid=xai_grid,
                xai_alpha=xai_alpha,
            )
            print(f"Saved: {out_path}")
            print("Detections:", dets)
            if xai_path:
                print(f"XAI heatmap saved: {xai_path}")
    else:
        raise FileNotFoundError(f"Input path does not exist: {path}")


def main():
    parser = argparse.ArgumentParser(description="Run YOLOv8 prediction and save highlighted images")
    parser.add_argument("input", help="Path to image file or directory of images")
    parser.add_argument("--model", help="Path to weights file (best.pt)", default=None)
    parser.add_argument("--out", help="Output directory", default=None)
    parser.add_argument("--conf", help="Confidence threshold", type=float, default=0.25)
    parser.add_argument("--show", help="Show image windows", action="store_true")
    parser.add_argument("--xai", help="Save an occlusion-sensitivity heatmap", action="store_true")
    parser.add_argument("--xai-grid", help="Occlusion patch size in pixels", type=int, default=64)
    parser.add_argument("--xai-alpha", help="Heatmap overlay strength", type=float, default=0.4)

    args = parser.parse_args()

    model = load_model(args.model)
    process_path(
        model,
        args.input,
        out_dir=args.out,
        conf=args.conf,
        show=args.show,
        xai=args.xai,
        xai_grid=args.xai_grid,
        xai_alpha=args.xai_alpha,
    )


if __name__ == "__main__":
    main()
