import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from config import NAFNET_CHECKPOINT_ARCH, NAFNET_CHECKPOINT_PATH
from data.scripts import prepare_gopro
from models.algorithms.NAFNet import NAFNetDeblurrer
from scripts.evaluate_deblurring import load_nafnet
from scripts.train_nafnet import make_model, predict, train


class NAFNetArchitectureTests(unittest.TestCase):
    def test_training_model_preserves_shape_and_supports_gradients(self) -> None:
        model = make_model(torch.device("cpu"))
        inputs = torch.rand(1, 3, 17, 19)

        outputs = model(inputs)
        self.assertEqual(outputs.shape, inputs.shape)
        outputs.mean().backward()
        self.assertIsNotNone(model.intro.weight.grad)
        self.assertTrue(torch.isfinite(model.intro.weight.grad).all())

    def test_training_checkpoint_loads_for_inference(self) -> None:
        model = make_model(torch.device("cpu"))
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "nafnet.pth"
            torch.save({"params": model.state_dict()}, checkpoint)
            loaded_model = load_nafnet(checkpoint, torch.device("cpu"), "gopro-w32")

        with torch.inference_mode():
            output = loaded_model(torch.rand(1, 3, 17, 19))
        self.assertEqual(tuple(output.shape), (1, 3, 17, 19))

    def test_single_image_inference_saves_original_image_size(self) -> None:
        model = make_model(torch.device("cpu"))
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            checkpoint = directory / "nafnet.pth"
            input_path = directory / "blur.png"
            output_path = directory / "restored.png"
            torch.save({"params": model.state_dict()}, checkpoint)
            Image.fromarray(np.zeros((17, 19, 3), dtype=np.uint8)).save(input_path)

            deblurrer = NAFNetDeblurrer(
                str(checkpoint), use_gpu=False, arch="gopro-w32"
            )
            restored = deblurrer.deblur_image(str(input_path), str(output_path))

            self.assertTrue(output_path.is_file())
            self.assertEqual(restored.shape, (17, 19, 3))


class NAFNetLayoutTests(unittest.TestCase):
    def test_parameter_counts_identify_each_layout(self) -> None:
        for arch, expected in (("gopro-w32", 17_111_907), ("sidd-w32", 29_159_715)):
            model = make_model(torch.device("cpu"), arch)
            self.assertEqual(sum(p.numel() for p in model.parameters()), expected)

    def test_training_uses_the_gopro_layout_by_default(self) -> None:
        model = make_model(torch.device("cpu"))
        self.assertEqual([len(stage) for stage in model.encoders], [1, 1, 1, 28])
        self.assertEqual(len(model.middle_blks), 1)
        self.assertEqual([len(stage) for stage in model.decoders], [1, 1, 1, 1])

    def test_unknown_layout_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown NAFNet arch"):
            make_model(torch.device("cpu"), "missing")

    def test_checkpoint_with_another_layout_is_rejected(self) -> None:
        model = make_model(torch.device("cpu"), "gopro-w32")
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "nafnet.pth"
            torch.save({"params": model.state_dict()}, checkpoint)
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_nafnet(checkpoint, torch.device("cpu"), "sidd-w32")

    @unittest.skipUnless(NAFNET_CHECKPOINT_PATH.is_file(), "project checkpoint missing")
    def test_project_checkpoint_matches_its_declared_layout(self) -> None:
        load_nafnet(NAFNET_CHECKPOINT_PATH, torch.device("cpu"), NAFNET_CHECKPOINT_ARCH)

    def test_training_never_overwrites_an_existing_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "existing.pth"
            output.write_bytes(b"keep")
            with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
                train(
                    SimpleNamespace(
                        crop_size=256,
                        output=output,
                        resume=None,
                        history_dir=Path(temporary_directory),
                    )
                )
            self.assertEqual(output.read_bytes(), b"keep")


class PaddingTests(unittest.TestCase):
    class Recorder(torch.nn.Module):
        padder_size = 16

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            self.seen = inputs
            return inputs

    def test_aligned_images_are_not_padded(self) -> None:
        model, image = self.Recorder(), torch.rand(1, 3, 32, 48)
        torch.testing.assert_close(predict(model, image), image, rtol=0, atol=0)
        self.assertEqual(tuple(model.seen.shape), (1, 3, 32, 48))

    def test_other_sizes_are_reflected_to_a_multiple_of_16(self) -> None:
        model, image = self.Recorder(), torch.rand(1, 3, 24, 40)
        torch.testing.assert_close(predict(model, image), image, rtol=0, atol=0)
        self.assertEqual(tuple(model.seen.shape), (1, 3, 32, 48))
        torch.testing.assert_close(
            model.seen[..., 24:, :40], image[..., 15:23, :].flip(-2), rtol=0, atol=0
        )

    def test_images_smaller_than_the_padding_still_work(self) -> None:
        model, image = self.Recorder(), torch.rand(1, 3, 3, 5)
        torch.testing.assert_close(predict(model, image), image, rtol=0, atol=0)
        self.assertEqual(tuple(model.seen.shape), (1, 3, 16, 16))


class GoProManifestTests(unittest.TestCase):
    def test_collect_sequences_uses_requested_dataset_split(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dataset = root / "raw" / "GOPRO_Large"
            sequence = dataset / "train" / "scene_1"
            (sequence / "blur").mkdir(parents=True)
            (sequence / "sharp").mkdir()
            (sequence / "blur" / "000001.png").touch()
            (sequence / "sharp" / "000001.png").touch()

            with (
                patch.object(prepare_gopro, "ROOT", root),
                patch.object(prepare_gopro, "DATASET", dataset),
            ):
                result = prepare_gopro.collect_sequences("train")

        self.assertEqual(list(result), ["scene_1"])
        self.assertEqual(len(result["scene_1"]), 1)


if __name__ == "__main__":
    unittest.main()
