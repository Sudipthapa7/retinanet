"""
predict.py  —  RetinaNet
=============================================
Runs a trained checkpoint on a single image, a folder of images, or a video.
Saves annotated outputs alongside the originals (or to --output_dir).

Usage examples
--------------
    # Single image
    python predict.py --checkpoint checkpoints/best.pth --source image.jpg

    # Folder of images  (saves *_pred.jpg next to each input)
    python predict.py --checkpoint checkpoints/best.pth --source /path/to/images/

    # Video  (saves annotated .mp4)
    python predict.py --checkpoint checkpoints/best.pth --source video.mp4

    # Override output location
    python predict.py --checkpoint checkpoints/best.pth --source image.jpg \\
        --output_dir results/

    # Tune confidence threshold
    python predict.py --checkpoint checkpoints/best.pth --source image.jpg \\
        --threshold 0.5

    # Don't resize input (use original resolution — slow, may OOM on large images)
    python predict.py --checkpoint checkpoints/best.pth --source image.jpg \\
        --img_size 0
"""

import argparse
import os
import sys
import time
import numpy

import cv2
import torch
import torchvision.transforms.functional as TF

sys.path.insert(0, os.path.dirname(__file__))
from src.dataset import CLASS_TO_IDX
from src.model   import build_model


#### Class metadata
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}
# 0, 1 , ..... for classes

# BGR colours for cv2 drawing
CLASS_COLORS = {
    0: (50,  200, 50),   
    1: (50,  100, 255),
    ### Add more as per the number of classes
}
DEFAULT_COLOR = (180, 180, 180) ## fallback for unknown class ids


##### Model loading
def load_model(checkpoint_path: str, device: torch.device) -> tuple:
    """
    Load a RetinaNet from a training checkpoint.
    Returns (model, checkpoint_dict) so callers can read metadata.

    Reads anchor_preset and num_classes from the checkpoint itself so the
    model is always rebuilt with exactly the same config it was trained with —
    no need to pass those flags manually.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu")

    # Recover training config stored inside the checkpoint
    anchor_preset = ckpt.get("anchor_preset", "small") 
    num_classes   = ckpt.get("num_classes",   len(CLASS_TO_IDX))

    print(f"Checkpoint   : {checkpoint_path}")
    print(f"Epoch        : {ckpt.get('epoch', '?')}")
    print(f"Anchor preset: {anchor_preset}")
    print(f"Num classes  : {num_classes}  {IDX_TO_CLASS}")

    if ckpt.get("metrics"):
        m = ckpt["metrics"]
        print(f"Val metrics  : loss={m.get('val_loss', '?'):.4f}  "
              f"P={m.get('precision', '?'):.3f}  "
              f"R={m.get('recall', '?'):.3f}  "
              f"F1={m.get('f1', '?'):.3f}")

    model = build_model(
        num_classes=num_classes,
        pretrained_backbone=False,   # weights come from checkpoint, not ImageNet
        anchor_preset=anchor_preset,
    )

    incompatible = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        print(f"  [WARN] Incompatible keys on load: "
              f"missing={incompatible.missing_keys}, "
              f"unexpected={incompatible.unexpected_keys}")

    model.to(device).eval()
    return model, ckpt


#### Image preprocessing

def preprocess(image_bgr: "np.ndarray", img_size: int) -> torch.Tensor:
    """
    BGR numpy array → normalised float32 tensor [1, 3, H, W] in [0, 1].
    Resizes to img_size × img_size if img_size > 0, else keeps original size.
    """
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if img_size > 0:
        rgb = cv2.resize(rgb, (img_size, img_size))
    return TF.to_tensor(rgb).unsqueeze(0)   # [1, 3, H, W]


#### Drawing  Prediction

def draw_predictions(
    canvas: "np.ndarray",
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    threshold: float,
    orig_h: int,
    orig_w: int,
    infer_h: int,
    infer_w: int,
) -> tuple:
    """
    Draw bounding boxes and labels on `canvas` (BGR, original resolution).
    Boxes are predicted in inference resolution (infer_h * infer_w) and
    scaled back to original resolution before drawing so the output image
    is always full-resolution regardless of --img_size.
    Returns (annotated_canvas, n_drawn) where n_drawn is the count of boxes
    that passed the threshold.
    """
    scale_x = orig_w / infer_w
    scale_y = orig_h / infer_h
    n_drawn = 0

    for box, score, label in zip(boxes, scores, labels):
        if score.item() < threshold:
            continue

        # Scale back to original image coordinates
        x1 = int(box[0].item() * scale_x)
        y1 = int(box[1].item() * scale_y)
        x2 = int(box[2].item() * scale_x)
        y2 = int(box[3].item() * scale_y)

        cls_id   = label.item()
        cls_name = IDX_TO_CLASS.get(cls_id, f"cls{cls_id}")
        color    = CLASS_COLORS.get(cls_id, DEFAULT_COLOR)
        text     = f"{cls_name} {score.item():.2f}"

        # Box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness=2)

        # Label background pill for readability
        (tw, th), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        label_y = max(y1 - 4, th + 4)
        cv2.rectangle(
            canvas,
            (x1, label_y - th - baseline - 2),
            (x1 + tw + 2, label_y + baseline - 2),
            color, thickness=1,
        )
        # cv2.putText(
        #     canvas, text,
        #     (x1 + 1, label_y - 1),
        #     cv2.FONT_HERSHEY_SIMPLEX, 0.45,
        #     (0, 0, 0),   # black text on coloured pill
        #     thickness=1, lineType=cv2.LINE_AA,
        # )
        n_drawn += 1

    return canvas, n_drawn


#### Per-image inference
def run_on_image(
    model: torch.nn.Module,
    image_bgr: "np.ndarray",
    device: torch.device,
    img_size: int,
    threshold: float,
) -> tuple:
    """
    Run inference on one BGR image.
    Returns (annotated_bgr, counts_dict) where counts_dict maps class_name → count.
    """
    orig_h, orig_w = image_bgr.shape[:2]

    tensor = preprocess(image_bgr, img_size).to(device)
    _, _, infer_h, infer_w = tensor.shape

    with torch.no_grad():
        output = model(tensor)[0]

    boxes  = output["boxes"].cpu()
    scores = output["scores"].cpu()
    labels = output["labels"].cpu()

    canvas          = image_bgr.copy()
    canvas, n_drawn = draw_predictions(
        canvas, boxes, scores, labels, threshold,
        orig_h, orig_w, infer_h, infer_w,
    )

    # Count detections per class
    counts = {name: 0 for name in CLASS_TO_IDX}
    for score, label in zip(scores, labels):
        if score.item() >= threshold:
            cls_name = IDX_TO_CLASS.get(label.item(), f"cls{label.item()}")
            counts[cls_name] = counts.get(cls_name, 0) + 1

    return canvas, counts


#### Output path helper
def make_output_path(src_path: str, output_dir: str | None, suffix: str = "_pred") -> str:
    """
    Build an output file path.
      - If output_dir is given, place the file there.
      - Otherwise, place it next to the source file.
    """
    base, ext = os.path.splitext(src_path)
    filename  = os.path.basename(base) + suffix + (ext if ext else ".jpg")
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        return os.path.join(output_dir, filename)
    return base + suffix + (ext if ext else ".jpg")


####3 Source handlers
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv"}


def process_image(src: str, model, device, args):
    image_bgr = cv2.imread(src)
    if image_bgr is None:
        print(f"  [SKIP] Cannot read image: {src}")
        return

    t0            = time.time()
    canvas, counts = run_on_image(model, image_bgr, device, args.img_size, args.threshold)
    elapsed       = (time.time() - t0) * 1000

    out_path = make_output_path(src, args.output_dir)
    cv2.imwrite(out_path, canvas)

    total = sum(counts.values())
    count_str = "  ".join(f"{k}={v}" for k, v in counts.items())
    print(f"  {os.path.basename(src):40s}  {count_str}  total={total}  "
          f"({elapsed:.0f} ms)  → {out_path}")


def process_folder(src: str, model, device, args):
    files = sorted([
        os.path.join(src, f) for f in os.listdir(src)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTS
    ])
    if not files:
        print(f"No images found in folder: {src}")
        return
    print(f"Found {len(files)} image(s) in {src}\n")
    for path in files:
        process_image(path, model, device, args)


def process_video(src: str, model, device, args):
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {src}")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_path = make_output_path(src, args.output_dir, suffix="_pred")
    writer   = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps, (width, height),
    )

    print(f"Video: {width}×{height}  {fps:.1f} fps  {total} frames")
    print(f"Output: {out_path}\n")

    frame_idx  = 0
    total_dets = 0
    t_start    = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        canvas, counts = run_on_image(model, frame, device, args.img_size, args.threshold)
        n = sum(counts.values())
        total_dets += n
        writer.write(canvas)
        frame_idx += 1

        if frame_idx % 50 == 0:
            elapsed = time.time() - t_start
            fps_real = frame_idx / elapsed
            count_str = "  ".join(f"{k}={v}" for k, v in counts.items())
            print(f"  Frame {frame_idx:5d}/{total}  {count_str}  "
                  f"({fps_real:.1f} fps real-time)")

    cap.release()
    writer.release()

    elapsed = time.time() - t_start
    print(f"\nDone. {frame_idx} frames in {elapsed:.1f}s  "
          f"({frame_idx/elapsed:.1f} fps)  "
          f"avg {total_dets/max(frame_idx,1):.1f} detections/frame")
    print(f"Saved → {out_path}")


#### Main Class
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device       : {device}")
    if device.type == "cuda":
        print(f"GPU          : {torch.cuda.get_device_name(device)}")

    model, _ = load_model(args.checkpoint, device)
    print(f"Score thresh : {args.threshold}")
    print(f"Infer size   : {'original' if args.img_size == 0 else args.img_size}\n")

    src = args.source
    ext = os.path.splitext(src)[1].lower()

    if os.path.isdir(src):
        process_folder(src, model, device, args)

    elif ext in IMAGE_EXTS:
        process_image(src, model, device, args)

    elif ext in VIDEO_EXTS:
        process_video(src, model, device, args)

    else:
        raise ValueError(
            f"Unrecognised source: '{src}'\n"
            f"Supported image exts : {IMAGE_EXTS}\n"
            f"Supported video exts : {VIDEO_EXTS}\n"
            f"Or pass a folder path."
        )


#### Argumnet Parse
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="RetinaNet image, folder, or video")

    parser.add_argument(
        "--checkpoint", required = True,
        help="Path to trained checkpoint (.pth), e.g. checkpoints/best.pth")

    parser.add_argument(
        "--source", required = True,
        help="Input: path to a .jpg image, a folder of images, or a .mp4 video")

    parser.add_argument(
        "--threshold", type=float, default=0.7,
        help="Confidence score threshold. Detections below this are discarded. "
             "Lower → more detections (more false positives). "
             "Higher → fewer detections (more false negatives). "
             "Default: 0.4")

    parser.add_argument(
        "--img_size", type=int, default=1024,
        help="Resize input to this square size before inference. "
             "Should match the size used during training for best accuracy. "
             "Pass 0 to use the original image resolution. Default: 1536")

    parser.add_argument(
        "--output_dir", default='/home/sudip/Desktop/OpenCV/RetinaNet/grid_ball/output',
        help="Directory to save annotated outputs. "
             "If not set, outputs are saved next to each input file.")

    main(parser.parse_args())