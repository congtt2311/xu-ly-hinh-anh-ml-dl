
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
NAFNET_CHECKPOINT_PATH = ROOT / "weights" / "NAFNet-GoPro-width32.pth"
RANDOM_FOREST_CHECKPOINT_PATH = (
    ROOT / "checkpoints" / "random_forest_blur_classifier.joblib"
)

IMAGE_SIZE = 128

BATCH_SIZE = 1

EPOCHS = 5

LEARNING_RATE = 0.0001

NUM_WORKERS = 0

DEVICE = "cpu"
