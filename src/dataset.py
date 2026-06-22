"""
Designed for a flat YOLO dataset where images and labels sit in the same
folder, with class IDs read directly from each .txt file.

Expected layout
---------------
    dataset/
        img001.jpg
        img001.txt
        img002.jpg
        img002.txt
        ...

Label format (YOLO normalised, one row per object):
    <class_id> <cx> <cy> <w> <h>

Class mapping used in this project:
    0 → class_1
    1 → class_2
    ...
"""

import os
import cv2
import torch
from torch.utils.data import Dataset


#### Hardcoded class map according to dataset
#### Keys are actual name of classes and values are the 0 indexed integer value
#### I am supposing class_1 and class_2 for this ..... change it as per the requirements
CLASS_TO_IDX = {
    "Class_1": 0,
    "class_2": 1,
    ### ... append as per the numbe of classes
}


#### File helpers
def _is_binary_file(path: str, peek: int = 32) -> bool:
    """Return True if the file is binary (JPEG/PNG magic bytes or null bytes).
    Guards against mislabelled label files that are actually images."""
    try:
        with open(path, "rb") as f:
            chunk = f.read(peek)
        return b"\x00" in chunk or chunk[:2] in (b"\xff\xd8", b"\x89P")
    except OSError:
        return True


#### YOLO label parser
def yolo_to_voc(label_path: str, img_w: int, img_h: int):
    """
    Parse a YOLO .txt file and return (boxes, labels).

    boxes  : list of [xmin, ymin, xmax, ymax] in pixel coords (post-resize)
    labels : list of int class IDs exactly as written in the .txt file

    Silently skips: missing files, binary files, blank lines, malformed rows.
    """
    boxes, labels = [], []

    if not os.path.exists(label_path):
        return boxes, labels

    if _is_binary_file(label_path):
        print(f"  [WARN] Skipping binary/corrupt label file: {label_path}")
        return boxes, labels

    with open(label_path, "r", encoding="utf-8-sig", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                cls, cx, cy, bw, bh = map(float, parts)
            except ValueError:
                continue

            xmin = int((cx - bw / 2) * img_w)
            ymin = int((cy - bh / 2) * img_h)
            xmax = int((cx + bw / 2) * img_w)
            ymax = int((cy + bh / 2) * img_h)

            # Clamp to image boundary
            xmin = max(0, xmin)
            ymin = max(0, ymin)
            xmax = min(img_w, xmax)
            ymax = min(img_h, ymax)

            # Skip degenerate boxes
            if xmax > xmin and ymax > ymin:
                boxes.append([xmin, ymin, xmax, ymax])
                labels.append(int(cls))

    return boxes, labels


##### Dataset
class GridBallDataset(Dataset):
    """
    All .jpg images and their matching .txt label files live in the same
    directory. The class ID is read directly from each .txt file — no
    subfolder mapping is needed.

    Args:
        root_dir     : folder containing images and labels
        class_to_idx : class-name → int mapping (default: CLASS_TO_IDX above)
        transforms   : optional callable(image_tensor, target) → (image, target)
        img_size     : square resize target in pixels (default 1536)
    """

    def __init__(
        self,
        root_dir: str,
        class_to_idx: dict = None,
        transforms=None,
        img_size: int = 1536,
    ):
        self.root_dir     = root_dir
        self.class_to_idx = class_to_idx if class_to_idx is not None else CLASS_TO_IDX
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        self.transforms   = transforms
        self.img_size     = img_size
        self.num_classes  = len(self.class_to_idx)

        # Collect all image paths
        self.img_paths = sorted([
            os.path.join(root_dir, f)
            for f in os.listdir(root_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])

        if not self.img_paths:
            raise RuntimeError(
                f"No images found in: {root_dir}\n"
                "Expected .jpg / .jpeg / .png files alongside matching .txt labels."
            )

        print(f"Classes  : {self.class_to_idx}")
        print(f"Images   : {len(self.img_paths)}  in  {root_dir}")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path   = self.img_paths[idx]
        stem       = os.path.splitext(img_path)[0]
        label_path = stem + ".txt"

        ### Load & resize 
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.img_size, self.img_size))

        #### Parse YOLO labels 
        raw_boxes, raw_labels = yolo_to_voc(label_path, self.img_size, self.img_size)

        # Drop any annotation whose class ID is outside the known range
        # (catches stray IDs from mis-exports)
        valid = [(b, l) for b, l in zip(raw_boxes, raw_labels)
                 if 0 <= l < self.num_classes]

        if valid:
            boxes  = torch.tensor([v[0] for v in valid], dtype=torch.float32)
            labels = torch.tensor([v[1] for v in valid], dtype=torch.int64)
        else:
            boxes  = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,),   dtype=torch.int64)

        target = {"boxes": boxes, "labels": labels}

        ### To tensor [C, H, W] in [0, 1]
        image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0

        if self.transforms:
            image, target = self.transforms(image, target)

        return image, target


def collate_fn(batch):
    """Required collate for variable-length target dicts in DataLoader."""
    return tuple(zip(*batch))