"""构建独立匹配窗口；原始数据和评估结果不参与状态标签。"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .common import ROOT


@dataclass
class Window:
    key: str
    origins: np.ndarray
    destinations: np.ndarray
    drivers: np.ndarray
    delay: np.ndarray
    delay_patience: np.ndarray
    wait_patience: np.ndarray
    passenger_rate: float
    driver_rate: float
    pickup_km: np.ndarray | None = None


def clipped_normal(rng, values, n):
    mean, std, low, high = values
    return np.clip(rng.normal(mean, std, n), low, high)


def make_window(key, origins, drivers, rng, cfg, destinations=None, pickup_km=None):
    n, m = len(origins), len(drivers)
    if destinations is None:
        destinations = rng.uniform(0, cfg["map_km"], (n, 2))
    delay = clipped_normal(rng, cfg["delay"], n)
    dp = clipped_normal(rng, cfg["delay_patience"], n)
    wp = clipped_normal(rng, cfg["wait_patience"], n)
    if cfg.get("patience_source") == "cancel_curve":
        import pandas as pd
        curve = pd.read_csv(ROOT / cfg["cancel_curve"])
        times = curve["wait_s"].to_numpy(float)
        cdf = curve["cancel_probability"].to_numpy(float)
        if len(cdf) < 2 or np.any(np.diff(times) <= 0) or np.any(np.diff(cdf) < 0):
            raise ValueError("耐心标定表必须按时间递增，取消概率必须非递减。")
        if not (np.isclose(cdf[0], 0) and np.isclose(cdf[-1], 1)):
            raise ValueError("标定表需覆盖从0到1的完整分布，不能默默外推。")
        wp = np.interp(rng.random(n), cdf, times)
    seconds = cfg["window_seconds"]
    return Window(str(key), np.asarray(origins, float), np.asarray(destinations, float),
                  np.asarray(drivers, float), delay, dp, wp, n / seconds, m / seconds, pickup_km)


def synthetic(cfg, split):
    offset = {"train": 0, "valid": 1_000_000, "test": 2_000_000}[split]
    rng = np.random.default_rng(cfg["seed"] + offset)
    for i in range(cfg[f"{split}_windows"]):
        rp = max(0, rng.normal(cfg["passenger_rate"], cfg["rate_std"] * cfg["passenger_rate"]))
        rd = max(0, rng.normal(cfg["driver_rate"], cfg["rate_std"] * cfg["driver_rate"]))
        n = rng.poisson(rp * cfg["window_seconds"])
        m = rng.poisson(rd * cfg["window_seconds"])
        cap = cfg.get("max_nodes")
        if cap:
            n, m = min(n, cap), min(m, cap)
        size, grid = cfg["map_km"], cfg["grid"]
        points = lambda k: rng.integers(0, grid, (k, 2)) * size / (grid - 1)
        yield make_window(f"{split}_{i}", points(n), points(m), rng, cfg, points(n))


def split_bounds(total, cfg, split):
    # 验证窗口来自训练时间段尾部，测试窗口从不参与调参。
    end_train = int(total * cfg["train_fraction"])
    end_fit = int(end_train * (1 - cfg["valid_fraction"]))
    bounds = {"train": (0, end_fit), "valid": (end_fit, end_train), "test": (end_train, total)}
    lo, hi = bounds[split]
    if hi <= lo:
        raise ValueError("数据太少，无法建立互不重叠的训练、验证和测试划分。")
    return lo, hi


def didi(cfg, split):
    import pandas as pd
    source = ROOT / cfg["data_path"]
    demand_files = sorted(source.glob("demand_*.csv"))
    if not demand_files:
        raise FileNotFoundError(f"没有找到滴滴需求数据：{source}")
    windows = [(p, hour) for p in demand_files for hour in range(24)]
    lo, hi = split_bounds(len(windows), cfg, split)
    cache = {}
    for index in range(lo, hi):
        p, hour = windows[index]
        if p.name not in cache:
            frames = []
            for file in [p, p.with_name(p.name.replace("demand_", "distribute_"))]:
                frame = pd.read_csv(file)
                frame = frame.dropna(subset=["longitude", "latitude", "value", "hour"])
                box = cfg["bbox"]
                frame = frame[frame.longitude.between(box[0], box[1]) & frame.latitude.between(box[2], box[3])]
                frame = frame[frame.value > 0]
                frames.append(frame)
            cache[p.name] = frames
        dem, supply = [f[f.hour == hour] for f in cache[p.name]]
        rng = np.random.default_rng(cfg["seed"] + index)
        n = int(round(dem.value.sum() * cfg["demand_scale"]))
        m = int(round(supply.value.sum() * cfg["driver_scale"]))
        if cfg.get("max_nodes"):
            n, m = min(n, cfg["max_nodes"]), min(m, cfg["max_nodes"])
        def sample(frame, count):
            if count == 0 or frame.empty:
                return np.empty((0, 2))
            prob = frame.value.to_numpy(float)
            rows = frame.iloc[rng.choice(len(frame), count, p=prob / prob.sum())]
            return np.column_stack(((rows.longitude - 104.06) * 96, (rows.latitude - 30.67) * 111))
        origins, drivers = sample(dem, n), sample(supply, m)
        # 公开供需格网没有订单终点；方向只能由显式代理假设构建。
        destinations = sample(dem, n)
        yield make_window(f"{p.stem}_{hour:02d}", origins, drivers, rng, cfg, destinations)


def nyc(cfg, split):
    import pandas as pd
    from scipy.sparse.csgraph import shortest_path
    path = ROOT / cfg["data_path"]
    columns = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID", "DOLocationID", "trip_distance"]
    df = pd.read_parquet(path, columns=columns).dropna()
    df = df[(df.trip_distance > 0) & (df.trip_distance < 200)]
    df = df[(df.tpep_dropoff_datetime >= df.tpep_pickup_datetime)]
    month = pd.Period(cfg["month"])
    df = df[df.tpep_pickup_datetime.dt.to_period("M") == month]
    df["window"] = df.tpep_pickup_datetime.dt.floor("5min")
    df["drop_window"] = df.tpep_dropoff_datetime.dt.floor("5min")
    all_keys = np.sort(df.window.unique())
    if cfg.get("sample_windows"):
        all_keys = all_keys[np.linspace(0, len(all_keys) - 1, cfg["sample_windows"], dtype=int)]
    lo, hi = split_bounds(len(all_keys), cfg, split)
    fit_end = int(int(len(all_keys) * cfg["train_fraction"]) * (1 - cfg["valid_fraction"]))
    # 距离统计仅使用训练截止时间之前已经结束的订单。
    cutoff = pd.Timestamp(all_keys[fit_end - 1]) + pd.Timedelta(minutes=5)
    fit = df[(df.tpep_pickup_datetime < cutoff) & (df.tpep_dropoff_datetime < cutoff)]
    med = fit.groupby(["PULocationID", "DOLocationID"]).trip_distance.median() * 1.609344
    distance = np.full((266, 266), np.inf)
    for (a, b), km in med.items():
        if 1 <= a <= 265 and 1 <= b <= 265:
            distance[int(a), int(b)] = km
    np.fill_diagonal(distance, 0)
    missing = ~np.isfinite(distance)
    routes = shortest_path(distance, directed=True)
    distance[missing] = routes[missing]
    pickups = {k: v for k, v in df.groupby("window")}
    drops = {k: v for k, v in df.groupby("drop_window")}
    for index in range(lo, hi):
        key = pd.Timestamp(all_keys[index])
        passengers = pickups[key]
        drivers = drops.get(key - pd.Timedelta(minutes=5), df.iloc[:0])
        rng = np.random.default_rng(cfg["seed"] + index)
        cap = cfg.get("max_nodes")
        if cap:
            passengers = passengers.iloc[rng.choice(len(passengers), min(cap, len(passengers)), replace=False)]
            drivers = drivers.iloc[rng.choice(len(drivers), min(cap, len(drivers)), replace=False)]
        pz = passengers.PULocationID.to_numpy(int)
        dz = drivers.DOLocationID.to_numpy(int)
        if np.any((pz < 1) | (pz > 265)) or np.any((dz < 1) | (dz > 265)):
            raise ValueError("遇到不支持的NYC区域编号，请清洗后重试。")
        # 区域编号不当作坐标；匹配只使用训练期估计的区域距离矩阵。
        km = distance[dz[None, :], pz[:, None]]
        yield make_window(str(key), np.zeros((len(pz), 2)), np.zeros((len(dz), 2)), rng, cfg, pickup_km=km)


def windows(cfg, split):
    if cfg.get("patience_source") == "cancel_curve" and not (ROOT / cfg["cancel_curve"]).exists():
        raise FileNotFoundError("缺少滴滴取消概率标定表。请补充数据，或明确使用已提供的proxy配置。")
    source = cfg["source"]
    if source == "synthetic":
        return synthetic(cfg, split)
    if source == "didi":
        return didi(cfg, split)
    if source == "nyc":
        return nyc(cfg, split)
    raise ValueError(f"未知数据来源：{source}")
