"""窗口状态、实际匹配评价和运行时间记录。"""
from time import perf_counter_ns
import numpy as np
from .matching import build_candidates, match, pickup_distances, REGULAR, POOL


def state(window, cfg):
    km = pickup_distances(window)
    finite = km[np.isfinite(km)]
    n, m = len(window.origins), len(window.drivers)
    counts = [n, m, window.passenger_rate, window.driver_rate]
    spatial = [finite.mean() if finite.size else 0, finite.std() if finite.size else 0, n / (m + 1)]
    if cfg["mode"] == "regular":
        return np.asarray(counts + spatial, dtype=np.float32)
    # 特征只依赖窗口输入，不访问算法收益或测试窗口的最优动作。
    points = window.origins[:64]
    direction = (window.destinations - window.origins)[:64]
    if len(points) > 1:
        i, j = np.triu_indices(len(points), 1)
        dist = np.abs(points[i] - points[j]).sum(axis=1)
        angles = np.arctan2(direction[:, 1], direction[:, 0])
        gap = np.abs(angles[i] - angles[j])
        sim = 1 / (1 + dist + cfg["direction_weight"] * np.minimum(gap, 2 * np.pi - gap))
        similarity = [sim.mean(), sim.std()]
        detour = [dist.mean(), dist.std()]
    else:
        similarity, detour = [0, 0], [0, 0]
    # 耐心未知时使用分布先验，不能将每位乘客的隐藏耐心输入模型。
    patience = [cfg["delay_patience"][0], cfg["wait_patience"][0]]
    if cfg["patience_known"] and n:
        patience = [window.delay_patience.mean(), window.wait_patience.mean()]
    features = cfg["features"]
    values = {"F1": counts, "F2": counts + spatial,
              "F3": counts + spatial + similarity + detour + patience,
              "F4": counts + spatial + detour + patience}
    return np.asarray(values[features], dtype=np.float32)


def score(window, candidates, pairs, cfg):
    n = len(window.origins)
    delay = np.minimum(window.delay, window.delay_patience) if cfg["patience_known"] else window.delay
    quality = -float(np.minimum(delay, window.delay_patience).sum())
    assigned, completed, waits, all_waits = 0, 0, [], []
    used_p, used_d = set(), set()
    for group, driver in pairs:
        passengers = candidates.groups[group]
        if set(passengers) & used_p or driver in used_d:
            raise AssertionError("匹配中存在重复乘客或司机。")
        used_p.update(passengers)
        used_d.add(driver)
        for slot, passenger in enumerate(passengers):
            assigned += 1
            pickup = float(candidates.times[group, driver, slot])
            success = pickup <= window.wait_patience[passenger]
            cost = pickup if success else float(window.wait_patience[passenger])
            quality += cfg["base_reward"] * success - cost
            all_waits.append(delay[passenger] + cost)
            if success:
                completed += 1
                waits.append(delay[passenger] + pickup)
    return {"requests": n, "assigned": assigned, "completed": completed,
            "response_rate": assigned / n if n else 0,
            "success_rate": completed / assigned if assigned else 0,
            "completion_rate": completed / n if n else 0,
            "wait_s": float(np.mean(waits)) if waits else 0,
            "wait_assigned_s": float(np.mean(all_waits)) if all_waits else 0,
            "quality_total": quality}


def benchmark(window, cfg, window_index=0):
    records = []
    names = POOL if cfg["mode"] == "pool" else REGULAR
    # 各算法分别承担候选构建开销；轮换计时顺序，减轻固定顺序偏差。
    for action in [(window_index + k) % 3 for k in range(3)]:
        timings, candidates, pairs = [], None, None
        for _ in range(cfg["timing_repeats"]):
            start = perf_counter_ns()
            candidates = build_candidates(window, cfg)
            pairs = match(candidates, action, cfg["mode"])
            timings.append((perf_counter_ns() - start) / 1e6)
        row = score(window, candidates, pairs, cfg)
        row.update(action=action, method=names[action], runtime_ms=float(np.median(timings)), window=window.key)
        records.append(row)
    records.sort(key=lambda row: row["action"])
    runtimes = np.array([r["runtime_ms"] for r in records])
    norm = (runtimes - runtimes.min()) / (np.ptp(runtimes) + 1e-9)
    for row, value in zip(records, norm):
        row["runtime_norm"] = float(value)
        row["objective"] = row["quality_total"] - cfg["eval_penalty"] * value
        row["train_reward"] = (row["quality_total"] - cfg["train_penalty"] * value) / cfg["reward_scale"]
    return records
