"""只绘制运行产生的记录，不生成或平滑伪造的训练数据。"""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from codes.common import load_config, run_paths


def plot(cfg):
    _, folder = run_paths(cfg)
    out = folder / "figures"
    out.mkdir(parents=True, exist_ok=True)
    training = pd.read_csv(folder / "training.csv")
    fig, ax = plt.subplots()
    ax.plot(training.step, training.loss, alpha=0.35)
    ax.plot(training.step, training.loss.rolling(100, min_periods=1).mean())
    ax.set(xlabel="Step", ylabel="Loss", title="Training loss")
    fig.tight_layout()
    fig.savefig(out / "loss.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots()
    valid = training.dropna(subset=["validation_objective"])
    ax.plot(valid.step, valid.validation_objective)
    ax.set(xlabel="Step", ylabel="Objective", title="Validation objective")
    fig.tight_layout()
    fig.savefig(out / "validation.png", dpi=180)
    plt.close(fig)
    summary = pd.read_csv(folder / "summary.csv")
    fig, ax = plt.subplots()
    ax.bar(summary.method, summary.objective)
    ax.tick_params(axis="x", rotation=25)
    ax.set(ylabel="Objective", title="Independent test windows")
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=180)
    plt.close(fig)
    actions = pd.read_csv(folder / "actions.csv")
    fig, ax = plt.subplots()
    counts = actions.action.value_counts().reindex([0, 1, 2], fill_value=0)
    ax.bar(["Greedy", "KM", "GS"], counts / len(actions))
    ax.set(ylabel="Selection ratio", title="Test actions")
    fig.tight_layout()
    fig.savefig(out / "actions.png", dpi=180)
    plt.close(fig)
    print(f"图已写入：{out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="绘制本次实验图表")
    parser.add_argument("--config", required=True)
    plot(load_config(parser.parse_args().config))
