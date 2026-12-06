"""统一运行入口。"""
import argparse
import subprocess
import sys
from pathlib import Path
from codes.common import ROOT, load_config


def main():
    parser = argparse.ArgumentParser(description="运行单项实验或配置目录中的整套实验")
    parser.add_argument("--config", default="config/regular_5.json")
    parser.add_argument("--suite", help="批量运行的配置子目录")
    parser.add_argument("--stage", choices=["all", "train", "evaluate", "plot"], default="all")
    args = parser.parse_args()
    paths = sorted((ROOT / args.suite).glob("*.json")) if args.suite else [Path(args.config)]
    if not paths:
        raise ValueError("没有找到实验配置。")
    for path in paths:
        cfg = load_config(path)
        if cfg.get("task") == "patience":
            if args.stage not in ["all", "train"]:
                raise ValueError("耐心回归通过train阶段一次完成训练、验证和评估。")
            modules = ["codes.patience"]
        else:
            modules = {"all": ["codes.train", "evaluate.run", "evaluate.plot"],
                       "train": ["codes.train"], "evaluate": ["evaluate.run"], "plot": ["evaluate.plot"]}[args.stage]
        for module in modules:
            subprocess.run([sys.executable, "-m", module, "--config", str(path)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
