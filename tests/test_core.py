"""快速检查匹配约束、网络学习和模型保存。"""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from codes.dqn import QNetwork
from codes.common import load_config
from codes.data import synthetic
from codes.environment import benchmark
from codes.matching import Candidate, km


class CoreTests(unittest.TestCase):
    def test_km(self):
        c = Candidate(np.arange(2)[:, None], -np.array([[1., 10.], [10., 1.]]), np.zeros((2, 2, 1)), np.ones(2))
        self.assertEqual(set(km(c, "regular")), {(0, 0), (1, 1)})

    def test_network(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(32, 3)).astype(np.float32)
        a = np.zeros(32, int)
        y = x[:, 0] * 2
        net = QNetwork(3, 16, 3)
        before = np.mean((net.predict(x)[:, 0] - y) ** 2)
        for _ in range(150):
            net.update(x, a, y)
        after = np.mean((net.predict(x)[:, 0] - y) ** 2)
        self.assertLess(after, before)
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "model.npz"
            net.save(p)
            np.testing.assert_allclose(net.predict(x), QNetwork.load(p).predict(x))

    def test_windows(self):
        cfg = load_config("config/demo.json")
        cfg.update(mode="pool", max_nodes=12, timing_repeats=1)
        for split in ["train", "valid", "test"]:
            w = next(synthetic(cfg, split))
            rows = benchmark(w, cfg)
            for row in rows:
                self.assertLessEqual(row["completed"], row["assigned"])
                self.assertLessEqual(row["assigned"], row["requests"])
                self.assertTrue(np.isfinite(row["objective"]))


if __name__ == "__main__":
    unittest.main()
