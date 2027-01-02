# GoPro Large deblurring dataset

Extract the GoPro Large archive to `data/raw/GOPRO_Large`. Its source layout is:

```text
data/raw/GOPRO_Large/
├── train/<sequence>/
│   ├── blur/
│   ├── blur_gamma/
│   └── sharp/
└── test/<sequence>/
    ├── blur/
    ├── blur_gamma/
    └── sharp/
```

Use the images under `blur` as deblurring inputs and the matching filenames
under `sharp` as targets. `blur_gamma` contains alternate blurry inputs. The
archive contains 2,103 training and 1,111 test frames per image category. The
test sequences are never used for training or validation.

The raw dataset is excluded from Git by `.gitignore` because it requires about
9.5 GB when extracted. The ZIP archive is not copied into the repository.

Create a small manifest without copying the images:

```powershell
python data\scripts\prepare_gopro.py
```

The script holds out two complete training sequences for validation by default
(seed `42`) and keeps all official test sequences separate. It writes
`data/processed/gopro_manifest.csv` with 1,923 training, 180 validation, and
1,111 test pairs.

## Loading and training

Load GoPro batches from the repository root with:

```python
from scripts.gopro_dataset import build_gopro_dataloader

train_loader = build_gopro_dataloader("train", batch_size=4, crop_size=256, augment=True)
batch = next(iter(train_loader))
blurred, sharp = batch["input"], batch["target"]
```

Validation and test loaders use full-resolution images (set `crop_size=None`
for train to do the same). The images are returned as RGB float tensors in
`[0, 1]`. Only training pairs are randomized: both images of a pair get the same
crop and, with `augment=True`, the same flips and 90° rotation.

Install the project's dependencies, then train NAFNet from scratch:

```powershell
python -m pip install -r requirements.txt
python scripts\train_nafnet.py --device auto --num-workers 2
```

The best checkpoint is saved to `weights/nafnet-gopro-w32-scratch.pth`; if that
file already exists, training stops instead of overwriting it, so choose another
name with `--output`. Checkpoints are excluded from Git. The default run of 208
epochs took about 51 hours on our laptop's Intel integrated GPU and can be
paused and continued with `--resume` (see the main README).

The project uses NAFNet for image restoration and Random Forest to classify
blur severity. Train the Random Forest classifier after preparing the manifest:

```powershell
python scripts\train_blur_classifier.py
```

This trains from paired blur/sharp images and saves
`checkpoints/random_forest_blur_classifier.joblib`. Its severity labels are
derived from paired-image MSE using thresholds fitted on the train split.

After training NAFNet and Random Forest, evaluate both on the same GoPro test
images:

```powershell
python scripts\evaluate_deblurring.py --method both
```

The CSV outputs contain PSNR/SSIM for NAFNet and accuracy/Macro-F1 for the
Random Forest classifier. These metrics measure different tasks and should not
be compared as if both methods produced restored images.

## Exploratory data analysis

After creating `gopro_manifest.csv`, run:

```powershell
python data\scripts\eda_gopro.py            # all 3,214 pairs
python data\scripts\eda_gopro.py --limit 20 # quick check: 20 pairs per split
```

For every blur/sharp pair the script computes MSE, PSNR of the blurred input
against its sharp target, the variance of the Laplacian (sharpness) of both
images and the mean luminance. It applies the Random Forest labelling rule
(train-split MSE terciles) to show the blur-severity distribution per split.
Summary CSVs, `eda_report.txt` and plots are written to
`data/processed/eda_gopro` (excluded from Git with the processed data).

## Legacy: Unsplash super-resolution data

The project first used Unsplash LR/HR pairs (3,762 pairs: 3,009 train, 375
validation, 378 test). They are not used by the current models, and the images
are no longer kept in this repository. `data/scripts/prepare_super_resolution.py`
and `archive/legacy_super_resolution/eda.py` remain for reference only; they do
not run on GoPro.
