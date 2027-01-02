
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATASET_PATH = ROOT / "data" / "raw" / "GOPRO_Large"

TRAIN_PATH = DATASET_PATH / "train"
TEST_PATH = DATASET_PATH / "test"
MANIFEST_PATH = ROOT / "data" / "processed" / "gopro_manifest.csv"

CHECKPOINT_PATH = ROOT / "checkpoints"
RESULTS_PATH = ROOT / "results"
IMAGE_OUTPUT_PATH = ROOT / "docs" / "images"
REPORT_PATH = ROOT / "docs" / "report"

# Block layouts copied from the official NAFNet configs
# (options/test/GoPro/NAFNet-width32.yml and options/test/SIDD/NAFNet-width32.yml).
NAFNET_ARCHS = {
    "gopro-w32": {
        "width": 32,
        "enc_blk_nums": [1, 1, 1, 28],
        "middle_blk_num": 1,
        "dec_blk_nums": [1, 1, 1, 1],
    },
    "sidd-w32": {
        "width": 32,
        "enc_blk_nums": [2, 2, 4, 8],
        "middle_blk_num": 12,
        "dec_blk_nums": [2, 2, 2, 2],
    },
}

# Checkpoint used by the app and the evaluation script, with the layout it was
# trained with: trained by us from scratch on GoPro for 208 epochs. The earlier
# run, NAFNet-run7-ep23.pth, needs the "sidd-w32" layout.
NAFNET_CHECKPOINT_PATH = ROOT / "weights" / "nafnet-gopro-w32-scratch.pth"
NAFNET_CHECKPOINT_ARCH = "gopro-w32"

# Defaults for new training runs.
NAFNET_TRAIN_ARCH = "gopro-w32"
NAFNET_TRAIN_OUTPUT = ROOT / "weights" / "nafnet-gopro-w32-scratch.pth"
RANDOM_FOREST_CHECKPOINT_PATH = (
    ROOT / "checkpoints" / "random_forest_blur_classifier.joblib"
)

IMAGE_SIZE = 128

BATCH_SIZE = 1

EPOCHS = 5

LEARNING_RATE = 0.0001

NUM_WORKERS = 0

DEVICE = "cpu"
