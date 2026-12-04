import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from data.scripts import prepare_gopro
from models.algorithms.NAFNet import NAFNetDeblurrer
from scripts.evaluate_deblurring import load_nafnet
from scripts.train_nafnet import make_model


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
            loaded_model = load_nafnet(checkpoint, torch.device("cpu"))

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

            deblurrer = NAFNetDeblurrer(str(checkpoint), use_gpu=False)
            restored = deblurrer.deblur_image(str(input_path), str(output_path))

            self.assertTrue(output_path.is_file())
            self.assertEqual(restored.shape, (17, 19, 3))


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
