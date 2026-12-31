import csv
import math
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image

from scripts import train_nafnet


def small_model(device: torch.device, arch: str) -> torch.nn.Module:
    from models.algorithms.NAFNetarch import NAFNet

    return NAFNet(
        width=4, enc_blk_nums=[1, 1, 1, 1], middle_blk_num=1, dec_blk_nums=[1, 1, 1, 1]
    ).to(device)


class PSNRLossTests(unittest.TestCase):
    def test_loss_is_the_negative_mean_psnr_of_each_image(self) -> None:
        targets = torch.zeros(2, 3, 8, 8)
        outputs = torch.stack(
            (torch.full((3, 8, 8), 0.1), torch.full((3, 8, 8), 0.01))
        )
        loss = train_nafnet.psnr_loss(outputs, targets).item()
        self.assertAlmostEqual(loss, -(20 + 40) / 2, places=2)

    def test_perfect_output_gives_a_finite_loss(self) -> None:
        image = torch.rand(1, 3, 8, 8)
        self.assertTrue(math.isfinite(train_nafnet.psnr_loss(image, image).item()))


class TrainingRunTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)
        random = np.random.default_rng(0)
        self.manifest = self.root / "manifest.csv"
        with self.manifest.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(("split", "sequence", "blur", "sharp", "blur_gamma"))
            for index in range(6):
                names = []
                for kind in ("blur", "sharp"):
                    name = f"{kind}{index}.png"
                    pixels = random.integers(0, 256, (40, 48, 3), dtype=np.uint8)
                    Image.fromarray(pixels).save(self.root / name)
                    names.append(name)
                split = "train" if index < 5 else "valid"
                writer.writerow((split, f"scene_{index}", *names, ""))
        for target in (
            patch("scripts.gopro_dataset.ROOT", self.root),
            patch.object(train_nafnet, "make_model", small_model),
            patch("builtins.print"),
        ):
            target.start()
            self.addCleanup(target.stop)

    def arguments(self, name: str, **changes: object) -> Namespace:
        values = dict(
            manifest=self.manifest,
            output=self.root / name / "net.pth",
            resume=None,
            history_dir=self.root / name,
            stop_after_epochs=0,
            arch="gopro-w32",
            epochs=4,
            batch_size=2,
            crop_size=32,
            learning_rate=1e-3,
            min_learning_rate=1e-7,
            weight_decay=1e-3,
            grad_clip=0.01,
            valid_every=2,
            num_threads=1,
            num_workers=0,
            seed=42,
            device="cpu",
        )
        values.update(changes)
        return Namespace(**values)

    def test_resumed_run_matches_an_uninterrupted_run(self) -> None:
        train_nafnet.train(self.arguments("full"))
        train_nafnet.train(self.arguments("parts", stop_after_epochs=2))
        # Wrong settings on purpose: --resume must take them from the checkpoint.
        train_nafnet.train(
            self.arguments(
                "parts",
                resume=self.root / "parts" / "net-latest.pth",
                epochs=99,
                learning_rate=1.0,
            )
        )

        full, parts = (
            torch.load(self.root / name / "net-latest.pth", weights_only=True)
            for name in ("full", "parts")
        )
        self.assertEqual(parts["epoch"], 4)
        for key, value in full["params"].items():
            torch.testing.assert_close(parts["params"][key], value, rtol=0, atol=0)
        for name in ("learning_rate", "train_psnr", "valid_psnr"):
            self.assertEqual(
                [row[name] for row in parts["history"]],
                [row[name] for row in full["history"]],
            )
        self.assertAlmostEqual(
            full["scheduler"]["_last_lr"][0], 1e-7, places=12
        )  # one cosine schedule that ends at the minimum

    def test_run_writes_best_checkpoint_history_and_curve(self) -> None:
        train_nafnet.train(self.arguments("run"))
        folder = self.root / "run"
        best = torch.load(folder / "net.pth", weights_only=True)
        self.assertEqual(best["arch"], "gopro-w32")
        with (folder / "net_history.csv").open(encoding="utf-8") as csv_file:
            rows = list(csv.DictReader(csv_file))
        self.assertEqual([row["epoch"] for row in rows], ["1", "2", "3", "4"])
        self.assertEqual([bool(row["valid_psnr"]) for row in rows], [False, True] * 2)
        self.assertAlmostEqual(
            best["valid_psnr"],
            max(float(row["valid_psnr"]) for row in rows if row["valid_psnr"]),
            places=3,
        )
        self.assertTrue((folder / "net_history.png").is_file())

    def test_new_run_does_not_replace_an_old_one(self) -> None:
        train_nafnet.train(self.arguments("run", epochs=1))
        with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
            train_nafnet.train(self.arguments("run", epochs=1))

    def test_resume_rejects_a_weights_only_checkpoint(self) -> None:
        train_nafnet.train(self.arguments("run", epochs=1))
        with self.assertRaisesRegex(ValueError, "no optimizer state"):
            train_nafnet.train(
                self.arguments("run", resume=self.root / "run" / "net.pth")
            )


if __name__ == "__main__":
    unittest.main()
