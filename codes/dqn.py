"""使用NumPy训练Q网络；论文的折扣因子为零，不需要自举目标网络。"""
import numpy as np


class Replay:
    def __init__(self, capacity, size, rng):
        self.x = np.empty((capacity, size), np.float32)
        self.a = np.empty(capacity, int)
        self.r = np.empty(capacity, np.float32)
        self.capacity, self.count, self.pos, self.rng = capacity, 0, 0, rng

    def push(self, x, action, reward):
        self.x[self.pos], self.a[self.pos], self.r[self.pos] = x, action, reward
        self.pos = (self.pos + 1) % self.capacity
        self.count = min(self.count + 1, self.capacity)

    def sample(self, size):
        ids = self.rng.choice(self.count, min(size, self.count), replace=False)
        return self.x[ids], self.a[ids], self.r[ids]


class QNetwork:
    def __init__(self, size, hidden=64, seed=0, lr=0.001):
        rng = np.random.default_rng(seed)
        dims = [size, hidden, hidden, 3]
        self.params = {}
        for i, (a, b) in enumerate(zip(dims, dims[1:])):
            self.params[f"w{i}"] = (rng.normal(size=(a, b)) * np.sqrt(2 / a)).astype(np.float32)
            self.params[f"b{i}"] = np.zeros(b, np.float32)
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step, self.lr = 0, lr
        self.mean, self.std = np.zeros(size), np.ones(size)

    def fit_scaler(self, x):
        self.mean = x.mean(axis=0)
        self.std = np.maximum(x.std(axis=0), 1e-6)

    def forward(self, x):
        x = (np.atleast_2d(x) - self.mean) / self.std
        z1 = x @ self.params["w0"] + self.params["b0"]
        h1 = np.maximum(z1, 0)
        z2 = h1 @ self.params["w1"] + self.params["b1"]
        h2 = np.maximum(z2, 0)
        q = h2 @ self.params["w2"] + self.params["b2"]
        return q, (x, z1, h1, z2, h2)

    def predict(self, x):
        return self.forward(x)[0]

    def update(self, x, actions, targets=None, imitation=False):
        q, (x, z1, h1, z2, h2) = self.forward(x)
        n = len(x)
        if imitation:
            logits = q - q.max(axis=1, keepdims=True)
            prob = np.exp(logits)
            prob /= prob.sum(axis=1, keepdims=True)
            loss = -np.log(np.maximum(prob[np.arange(n), actions], 1e-12)).mean()
            grad = prob.copy()
            grad[np.arange(n), actions] -= 1
            grad /= n
        else:
            error = q[np.arange(n), actions] - targets
            loss = np.mean(error ** 2)
            grad = np.zeros_like(q)
            grad[np.arange(n), actions] = 2 * error / n
        gradients = {"w2": h2.T @ grad, "b2": grad.sum(axis=0)}
        g2 = (grad @ self.params["w2"].T) * (z2 > 0)
        gradients.update(w1=h1.T @ g2, b1=g2.sum(axis=0))
        g1 = (g2 @ self.params["w1"].T) * (z1 > 0)
        gradients.update(w0=x.T @ g1, b0=g1.sum(axis=0))
        norm = np.sqrt(sum(np.sum(g * g) for g in gradients.values()))
        scale = min(1, 10 / (norm + 1e-9))
        self.step += 1
        for key, g in gradients.items():
            g = g * scale
            self.m[key] = 0.9 * self.m[key] + 0.1 * g
            self.v[key] = 0.999 * self.v[key] + 0.001 * g * g
            m = self.m[key] / (1 - 0.9 ** self.step)
            v = self.v[key] / (1 - 0.999 ** self.step)
            self.params[key] -= self.lr * m / (np.sqrt(v) + 1e-8)
        return float(loss)

    def save(self, path):
        np.savez_compressed(path, **self.params, mean=self.mean, std=self.std,
                            step=self.step, lr=self.lr,
                            **{f"adam_m_{k}": v for k, v in self.m.items()},
                            **{f"adam_v_{k}": v for k, v in self.v.items()})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            obj = cls(data["w0"].shape[0], data["w0"].shape[1], lr=float(data["lr"]))
            for k in obj.params:
                obj.params[k] = data[k].copy()
                obj.m[k] = data[f"adam_m_{k}"].copy()
                obj.v[k] = data[f"adam_v_{k}"].copy()
            obj.mean, obj.std, obj.step = data["mean"].copy(), data["std"].copy(), int(data["step"])
        return obj
