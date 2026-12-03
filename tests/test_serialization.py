import os
import sys
import tempfile
import unittest
import zipfile
import numpy as np
import torch
import torch.nn as nn

SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from pyforgeai import SimpleNN_Pytorch, get_weights_np, inspect_checkpoint, load_model, save_model


class TestSerialization(unittest.TestCase):
    def test_auto_architecture_detection_on_load(self):
        net = SimpleNN_Pytorch(input_size=8, output_size=4, hidden_sizes=[24, 12], activation="tanh", output_activation="sigmoid")
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "auto_arch.pyforge")
            save_model(net, path, best_score=42.5, metadata={"game": "Snake"})

            info = inspect_checkpoint(path)
            self.assertEqual(info["best_score"], 42.5)
            self.assertEqual(info["metadata"]["game"], "Snake")

            loaded = load_model(path)
            self.assertEqual(loaded.input_size, 8)
            self.assertEqual(loaded.output_size, 4)
            self.assertEqual(loaded.hidden_sizes, [24, 12])
            self.assertEqual(loaded.activation_name, "tanh")
            self.assertEqual(loaded.output_activation_name, "sigmoid")

    def test_legacy_npz_content_detection_into_pytorch(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "weights_only.npz")
            w1 = np.ones((6, 10), dtype=np.float32)
            b1 = np.zeros((10,), dtype=np.float32)
            w2 = np.ones((10, 2), dtype=np.float32) * 0.5
            b2 = np.zeros((2,), dtype=np.float32)
            np.savez(path, w1, b1, w2, b2)

            loaded = load_model(path, backend="Pytorch")
            self.assertEqual(loaded.input_size, 6)
            self.assertEqual(loaded.output_size, 2)
            self.assertEqual(loaded.hidden_sizes, [10])
            np.testing.assert_allclose(loaded.hidden_layers[0].weight.detach().numpy(), w1.T)
            np.testing.assert_allclose(loaded.output_layer.weight.detach().numpy(), w2.T)

    def test_legacy_pth_zip_raw_state_dict_loads_and_preserves_weights(self):
        net = SimpleNN_Pytorch(input_size=6, output_size=3, hidden_sizes=[12, 8])
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "model_zip.pth")
            torch.save(net.state_dict(), path)

            self.assertTrue(zipfile.is_zipfile(path))
            self.assertEqual(inspect_checkpoint(path)["format"], "legacy_pth")

            loaded = load_model(path)
            self.assertEqual(loaded.input_size, 6)
            self.assertEqual(loaded.output_size, 3)
            self.assertEqual(loaded.hidden_sizes, [12, 8])
            for w_orig, w_loaded in zip(get_weights_np(net), get_weights_np(loaded)):
                np.testing.assert_allclose(w_orig, w_loaded)

    def test_legacy_pth_zip_wrapped_checkpoint_preserves_activations(self):
        net = SimpleNN_Pytorch(
            input_size=5,
            output_size=2,
            hidden_sizes=[10],
            activation="tanh",
            output_activation="sigmoid",
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "wrapped_zip.pth")
            torch.save(
                {
                    "model_state_dict": net.state_dict(),
                    "architecture": {"activation": "tanh", "output_activation": "sigmoid"},
                },
                path,
            )

            self.assertTrue(zipfile.is_zipfile(path))
            loaded = load_model(path)
            self.assertEqual(loaded.activation_name, "tanh")
            self.assertEqual(loaded.output_activation_name, "sigmoid")
            for w_orig, w_loaded in zip(get_weights_np(net), get_weights_np(loaded)):
                np.testing.assert_allclose(w_orig, w_loaded)

    def test_legacy_pth_zip_loads_into_custom_model_instance(self):
        class CustomNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(4, 6)
                self.fc2 = nn.Linear(6, 2)

            def forward(self, x):
                return self.fc2(torch.relu(self.fc1(x)))

        src_net = CustomNet()
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "custom_zip.pth")
            torch.save(src_net.state_dict(), path)

            self.assertTrue(zipfile.is_zipfile(path))
            with self.assertRaises(ValueError):
                load_model(path)

            target_custom = CustomNet()
            load_model(path, model=target_custom)
            for w_orig, w_loaded in zip(get_weights_np(src_net), get_weights_np(target_custom)):
                np.testing.assert_allclose(w_orig, w_loaded)

    def test_legacy_pth_non_zip_pickle_format_loads(self):
        net = SimpleNN_Pytorch(input_size=4, output_size=2, hidden_sizes=[6])
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "legacy_pickle.pth")
            torch.save(net.state_dict(), path, _use_new_zipfile_serialization=False)

            self.assertFalse(zipfile.is_zipfile(path))
            loaded = load_model(path)
            self.assertEqual(loaded.input_size, 4)
            self.assertEqual(loaded.output_size, 2)
            self.assertEqual(loaded.hidden_sizes, [6])
            for w_orig, w_loaded in zip(get_weights_np(net), get_weights_np(loaded)):
                np.testing.assert_allclose(w_orig, w_loaded)


if __name__ == "__main__":
    unittest.main()
