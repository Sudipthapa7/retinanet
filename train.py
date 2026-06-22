import argparse
import csv
import math
import os
import sys
import time
import torch
from torch.utils.data import DataLoader, random_split

sys.path.insert(0, os.path.dirname(__file__))
from src.dataset import GridBallDataset, CLASS_TO_IDX, collate_fn
from src.model   import build_model


### Learning Rate Schedule
def warmup_cosine_lr(optimizer, step, warmup_steps, total_steps, base_lr, min_lr):
    """
    Linear warmup for `warmup_steps` batches then cosine decay to `min_lr`.
    Called once per batch for a smooth LR curve.
    """
    if step < warmup_steps:
        lr = base_lr * (step + 1) / warmup_steps
    else:
        t = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * t))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr



## Save Checkpoints
def save_checkpoint(model, optimizer, sched_state, epoch, metrics, path,
                    anchor_preset=None, num_classes=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(
        {
            "epoch":                epoch,
            "model_state_dict":     model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state":      sched_state,
            "metrics":              metrics,
            # Store config so resume can detect incompatible settings early
            "anchor_preset":        anchor_preset,
            "num_classes":          num_classes,
        },
        path,
    )
    print(f"  ✓ Checkpoint → {path}")

#### Load Checkpoints
def load_checkpoint(path, model, optimizer=None):
    ckpt = torch.load(path, map_location="cpu")

    # Load state dict with strict=False first to detect mismatches
    incompatible = model.load_state_dict(ckpt["model_state_dict"], strict=False)

    # Head keys are expected to mismatch when anchor count or num_classes changed.
    # Filter those out and warn only about truly unexpected missing/unexpected keys.
    head_keys = {"head.classification_head.cls_logits.weight",
                 "head.classification_head.cls_logits.bias",
                 "head.regression_head.bbox_reg.weight",
                 "head.regression_head.bbox_reg.bias"}

    unexpected = [k for k in incompatible.unexpected_keys if k not in head_keys]
    missing    = [k for k in incompatible.missing_keys    if k not in head_keys]

    if unexpected:
        print(f"  [WARN] Unexpected keys in checkpoint (ignored): {unexpected}")
    if missing:
        print(f"  [WARN] Missing keys in checkpoint (will use random init): {missing}")

    skipped_head = [k for k in (incompatible.missing_keys + incompatible.unexpected_keys)
                    if k in head_keys]
    if skipped_head:
        print(f"  [INFO] Head weights not loaded from checkpoint "
              f"(anchor/class config changed — head re-initialised fresh). "
              f"Affected keys: {len(skipped_head)}")

    if optimizer is not None and "optimizer_state_dict" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        except ValueError:
            print("  [INFO] Optimiser state not restored (param groups changed). "
                  "Starting optimiser from scratch.")

    print(f"Resumed from {path}  (epoch {ckpt['epoch']})")
    return ckpt["epoch"] + 1, ckpt.get("metrics", {}), ckpt.get("scheduler_state", {})


##### Evaluation
def box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU between [N,4] and [M,4] boxes."""
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    ix1 = torch.max(a[:, None, 0], b[None, :, 0])
    iy1 = torch.max(a[:, None, 1], b[None, :, 1])
    ix2 = torch.min(a[:, None, 2], b[None, :, 2])
    iy2 = torch.min(a[:, None, 3], b[None, :, 3])
    inter = (ix2 - ix1).clamp(0) * (iy2 - iy1).clamp(0)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / union.clamp(min=1e-6)


def evaluate(model, loader, device, score_thresh, iou_thresh, eval_topk=500):
    """
    Two-pass validation:
      Pass 1 (train mode) → val loss   [RetinaNet only gives losses in train()]
      Pass 2 (eval  mode) → P / R / F1 [RetinaNet only gives boxes in eval()]

    eval_topk: temporarily lower topk_candidates during eval to prevent NMS
    from hanging on dense predictions. Raise it if recall drop.
    """
    n_batches = len(loader)
    model.train()
    total_loss, n = 0.0, 0
    with torch.no_grad():
        for images, targets in loader:
            images  = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict   = model(images, targets)
            total_loss += sum(v.item() for v in loss_dict.values())
            n += 1
            if n % 10 == 0 or n == n_batches:
                print(f"\r  Evaluating val loss   ({n}/{n_batches} batches)",
                      end="", flush=True)
    avg_loss = total_loss / max(n, 1)
    print() ## new line
    original_topk = model.topk_candidates
    model.topk_candidates = eval_topk

    # Pass 2 — precision / recall
    print(f"  Evaluating P/R/F1     (0/{n_batches} batches)", end="", flush=True)
    model.eval()
    tp = fp = fn = 0
    n = 0
    with torch.no_grad():
        for images, targets in loader:
            images  = [img.to(device) for img in images]
            outputs = model(images)
            for out, tgt in zip(outputs, targets):
                pred_boxes = out["boxes"][out["scores"] >= score_thresh].cpu()
                gt_boxes   = tgt["boxes"].cpu()

                if len(gt_boxes) == 0 and len(pred_boxes) == 0:
                    continue
                if len(gt_boxes) == 0:
                    fp += len(pred_boxes)
                    continue
                if len(pred_boxes) == 0:
                    fn += len(gt_boxes)
                    continue

                iou = box_iou(pred_boxes, gt_boxes)
                matched_gt = set()
                for p in range(len(pred_boxes)):
                    best_iou, best_g = iou[p].max(0)
                    if best_iou.item() >= iou_thresh and best_g.item() not in matched_gt:
                        tp += 1
                        matched_gt.add(best_g.item())
                    else:
                        fp += 1
                fn += len(gt_boxes) - len(matched_gt)

            n += 1
            if n % 10 == 0 or n == n_batches:
                print(f"\r  Evaluating P/R/F1     ({n}/{n_batches} batches)",
                      end="", flush=True)

    # Restore original topk for training
    model.topk_candidates = original_topk
    print()   # newline after progress

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    return {"val_loss": avg_loss, "precision": prec, "recall": rec, "f1": f1}


### Main Function

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device : {device}")
    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
        cap  = torch.cuda.get_device_capability(device)
        vram = torch.cuda.get_device_properties(device).total_memory / 1024**3
        print(f"GPU          : {name}  (cc {cap[0]}.{cap[1]},  {vram:.1f} GB VRAM)")

    ### Load dataset
    full_dataset = GridBallDataset(
        root_dir=args.data_path,
        img_size=args.img_size,
    )

    train_n = int(args.train_split * len(full_dataset))
    val_n   = len(full_dataset) - train_n
    train_ds, val_ds = random_split(
        full_dataset, [train_n, val_n],
        generator=torch.Generator().manual_seed(42),
    )
    print(f"Split        : train={len(train_ds)}  val={len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=(args.workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=(args.workers > 0),
    )

    num_classes = len(full_dataset.class_to_idx)   
    model = build_model(
        num_classes=num_classes,
        pretrained_backbone=not args.no_pretrain,
        anchor_preset=args.anchor_preset,
        detections_per_img=args.detections_per_img,
        topk_candidates=args.topk_candidates,
    )
    model.to(device)
    print(f"Classes      : {full_dataset.class_to_idx}")
    print(f"Anchor preset: {args.anchor_preset}")

    #### Backbone freezing
    # Freeze the ResNet-50 backbone for the first N epochs so the randomly
    # initialised detection head can stabilise before disturbing pretrained weights.
    def set_backbone_grad(requires_grad: bool):
        for name, param in model.named_parameters():
            if "backbone" in name:
                param.requires_grad_(requires_grad)

    backbone_frozen = args.freeze_epochs > 0
    if backbone_frozen:
        set_backbone_grad(False)
        print(f"Backbone : frozen for first {args.freeze_epochs} epoch(s)")

    #### Optimiser
    def make_optimizer(lr_scale: float = 1.0):
        return torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr * lr_scale,
            weight_decay=args.weight_decay,
        )

    optimizer = make_optimizer()

    #### LR schedule
    total_steps  = args.epochs * len(train_loader)
    warmup_steps = args.warmup_epochs * len(train_loader)
    global_step  = 0

    #### Resume
    start_epoch = 0
    best_val    = float("inf")
    if args.resume and os.path.isfile(args.resume):
        # Warn if anchor preset or class count differs from the saved checkpoint
        probe = torch.load(args.resume, map_location="cpu")
        ckpt_preset  = probe.get("anchor_preset")
        ckpt_classes = probe.get("num_classes")
        if ckpt_preset and ckpt_preset != args.anchor_preset:
            print(f"  [WARN] Checkpoint anchor_preset='{ckpt_preset}' differs from "
                  f"current '{args.anchor_preset}'. Head will be re-initialised.")
        if ckpt_classes and ckpt_classes != num_classes:
            print(f"  [WARN] Checkpoint num_classes={ckpt_classes} differs from "
                  f"current {num_classes}. Head will be re-initialised.")
        del probe

        start_epoch, prev_metrics, sched_state = load_checkpoint(
            args.resume, model, optimizer)
        best_val    = prev_metrics.get("val_loss", float("inf"))
        global_step = sched_state.get("global_step", 0)

    ##### CSV metrics log
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    metrics_path = os.path.join(args.checkpoint_dir, "metrics.csv")
    csv_file     = open(metrics_path, "w", newline="")
    csv_writer   = csv.writer(csv_file)
    csv_writer.writerow(["epoch", "lr", "train_loss", "val_loss",
                         "precision", "recall", "f1"])

    #### Training loop
    for epoch in range(start_epoch, args.epochs):
        # Unfreeze backbone after freeze_epochs at a lower LR
        if backbone_frozen and epoch == args.freeze_epochs:
            set_backbone_grad(True)
            # Rebuild optimiser so unfrozen backbone params are included.
            # Use 10× lower LR for backbone — pretrained features need gentle nudging.
            optimizer = make_optimizer(lr_scale=0.1)
            backbone_frozen = False
            print(f"\nEpoch {epoch+1}: backbone unfrozen  "
                  f"(backbone LR = {args.lr * 0.1:.2e})")

        model.train()
        epoch_loss = 0.0
        current_lr = args.lr
        t0         = time.time()

        for batch_idx, (images, targets) in enumerate(train_loader):
            images  = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            # Update LR (warmup → cosine decay, per-batch)
            current_lr = warmup_cosine_lr(
                optimizer, global_step, warmup_steps, total_steps,
                base_lr=args.lr, min_lr=args.min_lr,
            )

            optimizer.zero_grad()

            loss_dict = model(images, targets)
            loss      = torch.tensor(0.0, device=device)
            for v in loss_dict.values():
                loss = loss + v

            loss.backward()

            # Clip gradients — important during warmup when LR is ramping up
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)

            optimizer.step()
            global_step += 1
            epoch_loss  += loss.item()

            if (batch_idx + 1) % args.log_interval == 0:
                print(
                    f"  Epoch [{epoch+1}/{args.epochs}]  "
                    f"Batch [{batch_idx+1}/{len(train_loader)}]  "
                    f"Loss: {loss.item():.4f}  LR: {current_lr:.2e}"
                )

        avg_train = epoch_loss / len(train_loader)
        metrics   = evaluate(model, val_loader, device,
                             score_thresh=args.score_thresh,
                             iou_thresh=args.iou_thresh,
                             eval_topk=args.eval_topk)
        elapsed   = time.time() - t0

        print(
            f"\nEpoch {epoch+1}/{args.epochs}  |  LR: {current_lr:.2e}  |  "
            f"Train: {avg_train:.4f}  |  Val: {metrics['val_loss']:.4f}  |  "
            f"P: {metrics['precision']:.4f}  |  R: {metrics['recall']:.4f}  |  "
            f"F1: {metrics['f1']:.4f}  |  Time: {elapsed:.1f}s\n"
        )

        #### Log
        csv_writer.writerow([
            epoch + 1, f"{current_lr:.2e}", f"{avg_train:.6f}",
            f"{metrics['val_loss']:.6f}", f"{metrics['precision']:.6f}",
            f"{metrics['recall']:.6f}",   f"{metrics['f1']:.6f}",
        ])
        csv_file.flush()

        sched_state = {"global_step": global_step}

        ### Checkpoints
        save_checkpoint(model, optimizer, sched_state, epoch, metrics,
                        path=os.path.join(args.checkpoint_dir, "latest.pth"),
                        anchor_preset=args.anchor_preset, num_classes=num_classes)

        avg_val = metrics["val_loss"]
        if avg_val < best_val:
            best_val = avg_val
            save_checkpoint(model, optimizer, sched_state, epoch, metrics,
                            path=os.path.join(args.checkpoint_dir, "best.pth"),
                            anchor_preset=args.anchor_preset, num_classes=num_classes)
            print(f"  ★ New best — Val: {best_val:.4f}  "
                  f"P: {metrics['precision']:.3f}  "
                  f"R: {metrics['recall']:.3f}  "
                  f"F1: {metrics['f1']:.3f}")

        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(
                model, optimizer, sched_state, epoch, metrics,
                path=os.path.join(args.checkpoint_dir, f"epoch_{epoch+1:03d}.pth"),
                anchor_preset=args.anchor_preset, num_classes=num_classes,
            )

    csv_file.close()
    print("\nTraining complete.")
    print(f"Best val loss  : {best_val:.4f}")
    print(f"Checkpoints    : {args.checkpoint_dir}/")
    print(f"Metrics log    : {metrics_path}")


##### Argument parser for easy CLI

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train RetinaNet")

    # Paths
    parser.add_argument("--data_path",      required=True,
                        help="Folder containing .jpg images and .txt labels")
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    parser.add_argument("--resume",         default=None,
                        help="Path to checkpoint to resume from")

    # Data
    parser.add_argument("--img_size",       type=int,   default=1024,
                        help="Square resize resolution. RTX 4050 handles 1536 "
                             "comfortably at batch_size=2.")
    parser.add_argument("--train_split",    type=float, default=0.8)
    parser.add_argument("--workers",        type=int,   default=4,
                        help="DataLoader worker processes.")
    parser.add_argument("--batch_size",     type=int,   default=1,
                        help="2 is safe at 1536px on 6 GB VRAM. "
                             "Use 4 at 640px.")

    # Training
    parser.add_argument("--epochs",         type=int,   default=30)
    parser.add_argument("--log_interval",   type=int,   default=50)
    parser.add_argument("--save_every",     type=int,   default=10)

    # LR / optimiser
    parser.add_argument("--lr",             type=float, default=1e-4,
                        help="Peak AdamW LR. 1e-4 is well-suited for "
                             "fine-tuning a pretrained backbone.")
    parser.add_argument("--min_lr",         type=float, default=1e-6,
                        help="LR floor at end of cosine decay.")
    parser.add_argument("--warmup_epochs",  type=int,   default=2,
                        help="Linear LR warmup before cosine decay begins.")
    parser.add_argument("--freeze_epochs",  type=int,   default=3,
                        help="Keep backbone frozen for this many epochs. "
                             "Lets the detection head stabilise first.")
    parser.add_argument("--weight_decay",   type=float, default=1e-4)
    parser.add_argument("--clip_grad",      type=float, default=1.0,
                        help="Max gradient norm (prevents warmup spikes).")

    # Eval thresholds
    parser.add_argument("--score_thresh",   type=float, default=0.3,
                        help="Min confidence score for P/R evaluation.")
    parser.add_argument("--iou_thresh",     type=float, default=0.5,
                        help="IoU threshold for TP/FP matching.")

    # Model / anchor flags
    parser.add_argument("--anchor_preset",      default="small",
                        choices=["default", "small"],
                         )
    parser.add_argument("--detections_per_img", type=int, default=1000,
                        )
    parser.add_argument("--topk_candidates",    type=int, default=2000,
                        )
    parser.add_argument("--eval_topk",          type=int, default=2000,
                        help="topk_candidates used during EVALUATION only. "
                             )
    parser.add_argument("--no_pretrain",        action="store_true",
                        )

    args = parser.parse_args()
    main(args)