# Retina Net
RetinaNet is single-stage object detection model that managed to close the gap, achieving the speed of a one-stage detector while matching or exceeding the accuracy of contemporary two-stage detectors.

- The main reason one-stage detectors used to perform poorly compared to two-stage detectors is extreme foreground-background class imbalance.
- During a single pass scan of an image, around 100000 candidate locations(Anchor Box) most of them are background only.
- Standard cross-entropy loss treats all errors equally.

To solve this problem, RetinaNet introduce Focal Loss
- Focal Loass adds a modulating factor $(1 - p_t)^\gamma$ to the standard cross-entropy loss:
$$FL(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
- p_t = estimated probability <br>
- $\gamma$ = focusing parameter(usually 2)


# Architecture
## Backbone
- It uses a standard deep convolutional network (typically ResNet) to extract rich, multi-scale feature maps from the input image.

## Feature Pyramid Network (FPN)
- FPN enhances the standard feature hierarchy by adding a top-down pathway and lateral connections to detect objects of widely varying sizes.

## Subnetworks
- Classification subnets : Predicts the probability of object presence at each anchor position
- Bounding Box Regression Subnet : Regresses the offset from the anchor boxes to the nearby ground-truth object target.


## Getting started
### 1. Clone the repository and navigate inside it
```bash
# Clone the repository
git clone [https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git)

# Navigate into the project root directory
cd YOUR_REPOSITORY_NAME

```

### 2. Create the virtual environment and activate it

```bash
# Using Conda
conda create -n retinanet python=3.10 -y
conda activate retinanet

# Using standard python venv
python3 -m venv retinanet
source retinanet/bin/activate
```
### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Directory preparation
```bash
# Make sure there exist checkpoints and output folder
mkdir -p checkpoints output
```
The folder structure looks similar to 
```bash
retinanet/
├── checkpoints/          # Stores your model weights (.pth)
├── output/               # Default directory for inference results
├── src/
├── predict.py            # Script for running predictions
├── readme.md
├── requirements.txt      # Project dependencies
└── train.py              # Script for training the model
```

### 5.Dataset Preperation
```bash
# The dataset must looks like:
dataset/
├── img1.jpg
├── img1.txt
├── img2.jpg
├── img2.txt
.
.
.....
Label format (YOLO normalised, one row per object):
    <class_id> <cx> <cy> <w> <h>
```

### 6. Training
```bash
python train.py --data_path /path/to/your/dataset

# Resuming Training from a Checkpoint:
python train.py --data_path /path/to/data --resume checkpoints/epoch_10.pth
# Make sure the path of dataset and checkpoints are valid

### Available Training Arguments
| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--data_path` | `str` | *Required* | Folder path containing `.jpg` images and `.txt` labels. |
| `--checkpoint_dir`| `str` | `checkpoints` | Directory where trained weights are saved. |
| `--resume` | `str` | `None` | Path to an existing checkpoint `.pth` file to resume from. |
| `--img_size` | `int` | `1024` | Square resize resolution (e.g., 1024, 1536). |
| `--batch_size` | `int` | `1` | Mini-batch size. Use `2` at `1536px` or `4` at `640px`. |
| `--epochs` | `int` | `30` | Total training epochs. |
| `--lr` | `float` | `1e-4` | Peak AdamW learning rate. |
| `--warmup_epochs` | `int` | `2` | Number of linear warmup epochs. |
| `--freeze_epochs` | `int` | `3` | Number of epochs to keep the backbone frozen. |
| `--anchor_preset` | `str` | `small` | Anchor configuration selector: `["default", "small"]`. |
| `--no_pretrain` | `flag`| `False` | Disables loading pre-trained backbone weights. |

---
```

### 7. predict
```bash
python predict.py --checkpoints /path/to/checkpoints --source /path/to/preict_file_source
## predict file can be image, image folder of .mp4 video

# Make sure checkpoints and source are valid
```
#### For more training and prediction argument with their detail check train.py and predict file respectively
#### To make training and predict command short and easier, you can change the checkpoints and source argument from required true to default to actual file path