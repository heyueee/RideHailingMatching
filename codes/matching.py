"""常规匹配与双人拼车；返回真实的乘客和司机分配。"""
from collections import deque
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from scipy.optimize import linear_sum_assignment

REGULAR = ["DSNN", "GMPA-KM", "PPDA-GS"]
POOL = ["GUG-PA", "CG-MWA-KM", "PGDA-GS"]


@dataclass
class Candidate:
    groups: np.ndarray
    scores: np.ndarray
    times: np.ndarray
    similarity: np.ndarray


def manhattan(a, b):
    return np.abs(a[:, None, :] - b[None, :, :]).sum(axis=2)


def pickup_distances(window):
    return window.pickup_km if window.pickup_km is not None else manhattan(window.origins, window.drivers)


def build_candidates(window, cfg):
    known = cfg["patience_known"]
    delay = np.minimum(window.delay, window.delay_patience) if known else window.delay
    active = np.flatnonzero(delay <= window.delay_patience)
    km = pickup_distances(window)
    seconds = km * 3600 / cfg["speed_kmh"]
    if cfg["mode"] == "regular":
        groups = active[:, None]
        times = seconds[active, :, None]
        scores = -seconds[active]
        feasible = np.isfinite(scores)
        if known:
            feasible &= seconds[active] <= window.wait_patience[active, None]
        scores = np.where(feasible, scores, -np.inf)
        return Candidate(groups, scores, times, np.ones(len(groups)))
    if window.pickup_km is not None:
        raise ValueError("区域距离版NYC目前仅支持常规匹配。")
    groups = np.array(list(combinations(active, 2)), dtype=int).reshape(-1, 2)
    if not len(groups):
        return Candidate(groups, np.empty((0, len(window.drivers))), np.empty((0, len(window.drivers), 2)), np.empty(0))
    a, b = groups.T
    between = np.abs(window.origins[a] - window.origins[b]).sum(axis=1) * 3600 / cfg["speed_kmh"]
    pa, pb = seconds[a], seconds[b]
    # 两种接驾顺序都计算，选择可行且总等待较小的一种。
    first_a = np.stack((pa, pa + between[:, None]), axis=2)
    first_b = np.stack((pb + between[:, None], pb), axis=2)
    cost_a, cost_b = first_a.sum(axis=2), first_b.sum(axis=2)
    if known:
        patience = window.wait_patience[groups][:, None, :]
        cost_a = np.where((first_a <= patience).all(axis=2), cost_a, np.inf)
        cost_b = np.where((first_b <= patience).all(axis=2), cost_b, np.inf)
    choose_a = cost_a <= cost_b
    times = np.where(choose_a[:, :, None], first_a, first_b)
    cost = np.minimum(cost_a, cost_b)
    scores = 2 * cfg["base_reward"] - cost
    scores = np.where(np.isfinite(cost) & (scores > 0), scores, -np.inf)
    direction = window.destinations - window.origins
    angle = np.arctan2(direction[:, 1], direction[:, 0])
    gap = np.abs(angle[a] - angle[b])
    gap = np.minimum(gap, 2 * np.pi - gap)
    similarity = 1 / (1 + between * cfg["speed_kmh"] / 3600 + cfg["direction_weight"] * gap)
    return Candidate(groups, scores, times, similarity)


def greedy(c, mode):
    n, m = c.scores.shape
    result, used = [], set()
    if mode == "regular":
        for driver in range(m):
            order = np.argsort(-c.scores[:, driver], kind="stable")
            for group in order:
                if np.isfinite(c.scores[group, driver]) and not (set(c.groups[group]) & used):
                    result.append((int(group), driver))
                    used.update(c.groups[group])
                    break
    else:
        free = set(range(m))
        for group in np.argsort(-c.similarity, kind="stable"):
            if set(c.groups[group]) & used or not free:
                continue
            driver = max(sorted(free), key=lambda d: c.scores[group, d])
            if np.isfinite(c.scores[group, driver]):
                result.append((int(group), driver))
                used.update(c.groups[group])
                free.remove(driver)
    return result


def km(c, mode):
    n, m = c.scores.shape
    if not n or not m:
        return []
    finite = c.scores[np.isfinite(c.scores)]
    if not len(finite):
        return []
    # 常规匹配先最大化可行分配数，再最小化距离；拼车允许放弃负收益组合。
    score = c.scores.copy()
    if mode == "regular":
        score += (abs(finite).max() + 1) * (min(n, m) + 1)
    score = np.where(np.isfinite(score), score, -1e15)
    # 行是司机，额外的虚拟列允许司机不匹配，避免强制选择不可行边。
    padded = np.concatenate((score.T, np.zeros((m, m))), axis=1)
    drivers, groups = linear_sum_assignment(padded, maximize=True)
    pairs = [(int(g), int(d)) for d, g in zip(drivers, groups) if g < n and np.isfinite(c.scores[g, d])]
    if mode == "pool":
        pairs.sort(key=lambda pair: (-c.scores[pair], pair))
    used, result = set(), []
    for group, driver in pairs:
        if not (set(c.groups[group]) & used):
            result.append((group, driver))
            used.update(c.groups[group])
    return result


def gs(c):
    n, m = c.scores.shape
    if not n or not m:
        return []
    prefs = np.argsort(-c.scores, axis=1, kind="stable")
    next_choice = np.zeros(n, dtype=int)
    queue = deque(range(n))
    held, owners = {}, {}
    while queue:
        group = queue.popleft()
        if next_choice[group] >= m:
            continue
        driver = int(prefs[group, next_choice[group]])
        next_choice[group] += 1
        if not np.isfinite(c.scores[group, driver]):
            continue
        previous = held.get(driver)
        occupied = {owners[p] for p in c.groups[group] if p in owners}
        if occupied - ({previous} if previous is not None else set()):
            if next_choice[group] < m:
                queue.append(group)
            continue
        if previous is None or c.scores[group, driver] > c.scores[previous, driver]:
            if previous is not None:
                for p in c.groups[previous]:
                    owners.pop(p, None)
                queue.append(previous)
            held[driver] = group
            for p in c.groups[group]:
                owners[p] = group
        elif next_choice[group] < m:
            queue.append(group)
    return [(group, driver) for driver, group in sorted(held.items())]


def match(c, action, mode):
    if action == 0:
        return greedy(c, mode)
    if action == 1:
        return km(c, mode)
    if action == 2:
        return gs(c)
    raise ValueError("动作必须为0、1或2。")
