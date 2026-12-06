"""预计算真实匹配反馈，然后训练窗口级DQN选择器。"""
import argparse
from pathlib import Path
import numpy as np
from .common import load_config, run_paths, save_json, save_csv, metadata
from .data import windows
from .environment import state, benchmark
from .dqn import QNetwork, Replay


def collect(cfg, split, output):
    features, rewards, rows, keys = [], [], [], []
    for i, window in enumerate(windows(cfg, split)):
        features.append(state(window, cfg))
        records = benchmark(window, cfg, i)
        rewards.append([r["train_reward"] for r in records])
        rows.extend(records)
        keys.append(window.key)
        if (i + 1) % 50 == 0:
            print(f"{split}：已完成 {i + 1} 个窗口", flush=True)
    if not features:
        raise ValueError("没有可用匹配窗口。")
    save_csv(output / f"{split}_windows.csv", rows)
    save_json(output / f"{split}_ids.json", keys)
    return np.stack(features), np.asarray(rewards), rows


def train(cfg):
    model_dir, result_dir = run_paths(cfg)
    if (model_dir / "best.npz").exists():
        raise FileExistsError("模型已存在。请更改配置中的实验名称，避免覆盖已有实验。")
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    save_json(result_dir / "config.json", metadata(cfg))
    x, rewards, _ = collect(cfg, "train", result_dir)
    vx, _, valid_rows = collect(cfg, "valid", result_dir)
    valid_obj = np.array([r["objective"] for r in valid_rows]).reshape(-1, 3)
    network = QNetwork(x.shape[1], cfg["hidden"], cfg["seed"], cfg["learning_rate"])
    network.fit_scaler(x)
    rng = np.random.default_rng(cfg["seed"])
    replay = Replay(cfg["replay_size"], x.shape[1], rng)
    best, history = -np.inf, []
    warm = cfg["warm_steps"]
    if warm >= cfg["steps"]:
        raise ValueError("总训练步数必须大于预训练步数。")
    for step in range(cfg["steps"]):
        if step < warm:
            ids = rng.choice(len(x), min(len(x), cfg["batch_size"]), replace=False)
            # Oracle标签仅从训练窗口生成，测试集不进入这一过程。
            labels = rewards[ids].argmax(axis=1)
            loss = network.update(x[ids], labels, imitation=True)
            episode_reward, epsilon, phase = None, None, "warm"
        else:
            epsilon = max(cfg["epsilon_end"], 1 - (step - warm) / max(1, (cfg["steps"] - warm) * 0.8))
            index = int(rng.integers(len(x)))
            action = int(rng.integers(3)) if rng.random() < epsilon else int(network.predict(x[index]).argmax())
            episode_reward = float(rewards[index, action])
            replay.push(x[index], action, episode_reward)
            bx, ba, br = replay.sample(cfg["batch_size"])
            loss = network.update(bx, ba, br)
            phase = "dqn"
        val = None
        if (step + 1) % cfg["validate_every"] == 0 or step == cfg["steps"] - 1:
            actions = network.predict(vx).argmax(axis=1)
            val = float(valid_obj[np.arange(len(vx)), actions].mean())
            # 最终模型至少经过一次Q学习，不能只保存预训练分类器。
            if phase == "dqn" and val > best:
                best = val
                network.save(model_dir / "best.npz")
                save_json(model_dir / "best.json", {**metadata(cfg), "step": step + 1, "validation_objective": best})
        history.append({"step": step + 1, "phase": phase, "loss": loss,
                        "reward_scaled": episode_reward, "epsilon": epsilon, "validation_objective": val})
    network.save(model_dir / "last.npz")
    save_csv(result_dir / "training.csv", history)
    print(f"训练结束，最优验证目标值：{best:.4f}；模型：{model_dir}")
    return model_dir, result_dir


def main():
    parser = argparse.ArgumentParser(description="训练论文算法选择器")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    train(load_config(args.config))


if __name__ == "__main__":
    main()
