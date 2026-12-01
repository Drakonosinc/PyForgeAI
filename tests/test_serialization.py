import os
import sys
import tempfile
import unittest
import numpy as np

SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from pyforgeai import SimpleNN_Pytorch, inspect_checkpoint, load_model, save_model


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


if __name__ == "__main__":
    unittest.main()
