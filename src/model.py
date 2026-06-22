import torch
from functools import partial
from torchvision.models.detection import retinanet_resnet50_fpn
from torchvision.models.detection.retinanet import (
    RetinaNetClassificationHead,
    RetinaNetRegressionHead,
)
from torchvision.models.detection.anchor_utils import AnchorGenerator


### Anchor presets───────────────────────────────────────────────────────────
ANCHORS_DEFAULT = {
    # Standard RetinaNet anchors. Good for objects >= 32px at 512px resolution.
    "sizes":         ((32,),  (64,),  (128,), (256,), (512,)),
    "aspect_ratios": ((0.5, 1.0, 2.0),) * 5,
}

ANCHORS_SMALL = {
    # Tuned for tiny/dense objects (balls, grid cells, screws, coins).
    #
    # Size rationale at 1536px input:
    #   P2 stride=8  → 1 anchor pixel covers 8 real pixels. Sizes (8,11,16)
    #                  cover objects that are 8–16px wide in the 1536px image,
    #                  which corresponds to objects as small as ~0.5% image width.
    #   P3 stride=16 → covers 16–32px objects
    #   P4 stride=32 → covers 32–64px objects
    #   P5 stride=64 → covers 64–128px objects
    #   P6 stride=128→ covers 128–256px objects (ball rolling towards camera etc.)
    #
    # Aspect ratio rationale:
    #   0.25, 0.5            → tall grid lines / vertical bars
    #   1.0                  → circular balls, square cells
    #   2.0, 4.0             → wide grid lines / horizontal bars
    #
    # Total anchors per image at 1536px:
    #   P2: 192×192×15 = 552,960
    #   P3:  96× 96×15 = 138,240
    #   P4:  48× 48×15 =  34,560
    #   P5:  24× 24×15 =   8,640
    #   P6:  12× 12×15 =   2,160
    #   Total ≈ 736,560 anchors   (vs ~2.7M with 3 scales — controlled by topk)
    "sizes": (
        (8,  11, 16),    # P2
        (16, 22, 32),    # P3
        (32, 45, 64),    # P4
        (64, 90, 128),   # P5
        (128, 181, 256), # P6
    ),
    "aspect_ratios": ((0.25, 0.5, 1.0, 2.0, 4.0),) * 5,
}


def build_model(
    num_classes: int,
    pretrained_backbone: bool = True,
    anchor_preset: str = "default",
    score_thresh: float = 0.05,
    nms_thresh: float = 0.5,
    detections_per_img: int = 2000,
    topk_candidates: int = 2000,
) -> torch.nn.Module:
    """
    Build a RetinaNet with ResNet-50 FPN backbone.

    We intentionally pass weights=None to retinanet_resnet50_fpn and load
    the backbone separately. Passing weights="DEFAULT" causes torchvision to
    call model.load_state_dict(coco_weights) on the fully-constructed model,
    which crashes when our custom anchor generator has changed the head shape
    (COCO head: 9 anchors * 91 classes; ours: 15 anchors * num_classes).

    Loading the backbone independently avoids that collision entirely.
    """
    assert num_classes >= 1, "num_classes must be >= 1"
    assert anchor_preset in ("default", "small"), \
        f"anchor_preset must be 'default' or 'small', got '{anchor_preset}'"

    preset     = ANCHORS_DEFAULT if anchor_preset == "default" else ANCHORS_SMALL
    anchor_gen = AnchorGenerator(
        sizes=preset["sizes"],
        aspect_ratios=preset["aspect_ratios"],
    )
    num_anchors = anchor_gen.num_anchors_per_location()[0]

    # Build with weights=None so torchvision never tries to load the COCO head.
    # weights_backbone is also None here — we load backbone weights manually below.
    model = retinanet_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        anchor_generator=anchor_gen,
        score_thresh=score_thresh,
        nms_thresh=nms_thresh,
        detections_per_img=detections_per_img,
        topk_candidates=topk_candidates,
    )

    # Load pretrained ImageNet backbone weights into the ResNet-50 only.
    # This copies every key that matches by name and shape — backbone layers
    # all match; the FPN and head layers don't exist in the backbone checkpoint
    # and are simply skipped (strict=False).
    if pretrained_backbone:
        from torchvision.models import ResNet50_Weights
        backbone_state = ResNet50_Weights.IMAGENET1K_V1.get_state_dict(progress=True)
        missing, unexpected = model.backbone.body.load_state_dict(
            backbone_state, strict=False
        )
        # Only FPN projection keys will be missing — that is expected and fine.
        backbone_only_unexpected = [
            k for k in unexpected if not k.startswith("fc.")
        ]
        if backbone_only_unexpected:
            print(f"  [WARN] Unexpected backbone keys: {backbone_only_unexpected}")
        print(f"  Pretrained ResNet-50 backbone loaded "
              f"({len(backbone_state) - len(missing)} / {len(backbone_state)} keys matched).")

    # Replace the classification and regression heads to match our anchor
    # count and number of classes. These are freshly randomly initialised.
    model.head.classification_head = RetinaNetClassificationHead(
        in_channels=256,
        num_anchors=num_anchors,
        num_classes=num_classes,
        norm_layer=partial(torch.nn.GroupNorm, 32),
    )
    model.head.regression_head = RetinaNetRegressionHead(
        in_channels=256,
        num_anchors=num_anchors,
        norm_layer=partial(torch.nn.GroupNorm, 32),
    )

    return model