import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image

from scripts.gopro_dataset import GoProDeblurDataset, augment_pair


class GoProDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        (self.root / "data" / "raw").mkdir(parents=True)
        self.blur = np.arange(8 * 10 * 3, dtype=np.uint8).reshape(8, 10, 3)
        self.sharp = np.flip(self.blur, axis=1).copy()
        Image.fromarray(self.blur).save(self.root / "data" / "raw" / "blur.png")
        Image.fromarray(self.sharp).save(self.root / "data" / "raw" / "sharp.png")
        self.manifest = self.root / "manifest.csv"
        with self.manifest.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(
                csv_file, fieldnames=("split", "sequence", "blur", "sharp", "blur_gamma")
            )
            writer.writeheader()
            writer.writerow(
                {
                    "split": "train",
                    "sequence": "sequence_1",
                    "blur": "data/raw/blur.png",
                    "sharp": "data/raw/sharp.png",
                    "blur_gamma": "1.0",
                }
            )

    def test_training_crop_matches_full_image_float_conversion(self) -> None:
        with patch("scripts.gopro_dataset.ROOT", self.root):
            dataset = GoProDeblurDataset("train", self.manifest, crop_size=4)
            with patch(
                "scripts.gopro_dataset.torch.randint",
                side_effect=(torch.tensor(2), torch.tensor(3)),
            ):
                sample = dataset[0]

        expected_blur = self.blur[2:6, 3:7].astype(np.float32) / 255.0
        expected_sharp = self.sharp[2:6, 3:7].astype(np.float32) / 255.0
        torch.testing.assert_close(
            sample["input"],
            torch.from_numpy(expected_blur.transpose(2, 0, 1).copy()),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            sample["target"],
            torch.from_numpy(expected_sharp.transpose(2, 0, 1).copy()),
            rtol=0,
            atol=0,
        )
        self.assertEqual(sample["sequence"], "sequence_1")
        self.assertEqual(sample["filename"], "blur.png")

    def test_uncropped_images_keep_full_resolution(self) -> None:
        with patch("scripts.gopro_dataset.ROOT", self.root):
            dataset = GoProDeblurDataset("train", self.manifest)
            sample = dataset[0]

        self.assertEqual(tuple(sample["input"].shape), (3, 8, 10))
        torch.testing.assert_close(
            sample["input"],
            torch.from_numpy((self.blur.astype(np.float32) / 255.0).transpose(2, 0, 1).copy()),
            rtol=0,
            atol=0,
        )

    def test_augmentation_moves_both_images_together(self) -> None:
        blur = torch.rand(3, 6, 6)
        seen = set()
        for seed in range(100):
            torch.manual_seed(seed)
            new_blur, new_sharp = augment_pair(blur, blur * 2)
            torch.testing.assert_close(new_sharp, new_blur * 2, rtol=0, atol=0)
            seen.add(tuple(new_blur.flatten().tolist()))
        self.assertEqual(len(seen), 8)

    def test_images_are_not_augmented_by_default(self) -> None:
        with patch("scripts.gopro_dataset.ROOT", self.root):
            self.assertFalse(GoProDeblurDataset("train", self.manifest).augment)


if __name__ == "__main__":
    unittest.main()
