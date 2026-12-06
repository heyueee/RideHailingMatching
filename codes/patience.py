"""第三章耐心回归实验；默认构造数据的规则是显式新增假设。"""
import argparse
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from .common import ROOT, load_config, save_csv, save_json, metadata

FEATURES = ["age", "gender", "frequency", "weather", "weekend", "origin_x", "origin_y", "dest_x", "dest_y", "minute", "distance"]
TARGETS = ["delay_patience", "wait_patience"]


def make_data(cfg):
    rng = np.random.default_rng(cfg["seed"])
    n = cfg["samples"]
    df = pd.DataFrame({"age": rng.integers(18, 75, n), "gender": rng.integers(0, 2, n),
                       "frequency": rng.poisson(12, n), "weather": rng.integers(1, 6, n),
                       "weekend": rng.integers(0, 2, n), "minute": rng.integers(1, 1441, n)})
    for col in ["origin_x", "origin_y", "dest_x", "dest_y"]:
        df[col] = rng.integers(1, 101, n)
    df["distance"] = (abs(df.origin_x - df.dest_x) + abs(df.origin_y - df.dest_y)) * 0.04
    rush = ((df.minute.between(420, 540)) | (df.minute.between(1020, 1140))).astype(int)
    # 没有原始标签生成公式，因此明确采用可修改的合成关系，不拟合论文得分。
    df["delay_patience"] = np.clip(18 + 0.12 * df.frequency + 2 * df.weekend - 3 * rush - (df.weather == 2) * 2 + rng.normal(0, cfg["delay_noise"], n), 1, 60)
    df["wait_patience"] = np.clip(180 + 12 * df.distance + 0.3 * df.age + 15 * df.weekend - 25 * rush + rng.normal(0, cfg["wait_noise"], n), 30, 600)
    return df


def run(cfg):
    folder = ROOT / "results" / cfg["name"] / f"seed_{cfg['seed']}"
    model_dir = ROOT / "models" / cfg["name"] / f"seed_{cfg['seed']}"
    if (folder / "scores.csv").exists():
        raise FileExistsError("实验结果已存在，请更改名称后重跑。")
    folder.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / cfg["csv"]) if cfg.get("csv") else make_data(cfg)
    if not set(FEATURES + TARGETS).issubset(df.columns):
        raise ValueError("输入表缺少指定的特征或耐心标签。")
    rng = np.random.default_rng(cfg["seed"])
    ids = rng.permutation(len(df))
    a, b = int(len(df) * 0.6), int(len(df) * 0.8)
    splits = {"train": ids[:a], "valid": ids[a:b], "test": ids[b:]}
    data_path = ROOT / "dataset" / "processed" / cfg["name"] / f"seed_{cfg['seed']}"
    data_path.mkdir(parents=True, exist_ok=True)
    for name, subset in splits.items():
        df.iloc[subset].assign(row_id=subset).to_csv(data_path / f"{name}.csv", index=False)
    x, y = df[FEATURES].to_numpy(), df[TARGETS].to_numpy()
    rows, predictions = [], []
    for name in ["Bagging", "RandomForest", "DecisionTree"]:
        best_score, best_model, best_depth = -np.inf, None, None
        for depth in cfg["depths"]:
            tree = DecisionTreeRegressor(max_depth=depth, random_state=cfg["seed"])
            if name == "Bagging":
                model = BaggingRegressor(estimator=tree, n_estimators=cfg["trees"], random_state=cfg["seed"])
            elif name == "RandomForest":
                model = RandomForestRegressor(max_depth=depth, n_estimators=cfg["trees"], random_state=cfg["seed"], n_jobs=1)
            else:
                model = tree
            model.fit(x[splits["train"]], y[splits["train"]])
            score = r2_score(y[splits["valid"]], model.predict(x[splits["valid"]]))
            if score > best_score:
                best_score, best_model, best_depth = score, model, depth
        pred = best_model.predict(x[splits["test"]])
        for col, target in enumerate(TARGETS):
            truth = y[splits["test"], col]
            rows.append({"model": name, "target": target, "depth": best_depth,
                         "r2": r2_score(truth, pred[:, col]), "mae": mean_absolute_error(truth, pred[:, col]),
                         "rmse": np.sqrt(mean_squared_error(truth, pred[:, col])), "validation_r2": best_score})
        for row_id, actual, guess in zip(splits["test"], y[splits["test"]], pred):
            predictions.append({"model": name, "row_id": int(row_id), "delay_true": actual[0], "delay_pred": guess[0], "wait_true": actual[1], "wait_pred": guess[1]})
        with (model_dir / f"{name}.pkl").open("wb") as stream:
            pickle.dump(best_model, stream)
    save_csv(folder / "scores.csv", rows)
    save_csv(folder / "predictions.csv", predictions)
    save_json(folder / "config.json", metadata(cfg))
    print(f"耐心回归实验完成：{folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练和测试三种耐心回归模型")
    parser.add_argument("--config", default="config/patience.json")
    run(load_config(parser.parse_args().config))
