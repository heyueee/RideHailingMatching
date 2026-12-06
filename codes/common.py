"""路径、配置和结果写入。"""
from pathlib import Path
import csv
import hashlib
import json
import platform
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if cfg.get("gamma", 0) != 0:
        raise ValueError("本实现采用论文的独立窗口即时收益，gamma 必须为 0。")
    return cfg


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def metadata(cfg):
    return {"config": cfg, "config_hash": fingerprint(cfg), "python": sys.version,
            "platform": platform.platform(), "numpy": np.__version__}


def run_paths(cfg):
    name = cfg["name"]
    if Path(name).name != name:
        raise ValueError("实验名称不能包含目录分隔符。")
    suffix = f"seed_{cfg['seed']}"
    return ROOT / "models" / name / suffix, ROOT / "results" / name / suffix
