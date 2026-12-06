"""加载训练模型，在独立测试窗口比较固定算法、选择器和Oracle。"""
import argparse
import json
from time import perf_counter_ns
import numpy as np
from codes.common import load_config, run_paths, save_csv, save_json, fingerprint
from codes.data import windows
from codes.environment import state, benchmark
from codes.dqn import QNetwork


def evaluate(cfg):
    model_dir, result_dir = run_paths(cfg)
    meta = json.loads((model_dir / "best.json").read_text(encoding="utf-8"))
    if meta["config_hash"] != fingerprint(cfg):
        raise ValueError("当前配置与模型训练配置不同，请使用原配置。")
    model = QNetwork.load(model_dir / "best.npz")
    rows, decisions = [], []
    for i, window in enumerate(windows(cfg, "test")):
        start = perf_counter_ns()
        features = state(window, cfg)
        q = model.predict(features)[0]
        action = int(q.argmax())
        decision_ms = (perf_counter_ns() - start) / 1e6
        # 动作先确定，随后才计算各基线和Oracle用于比较。
        fixed = benchmark(window, cfg, i)
        selected = dict(fixed[action])
        selected.update(method="RL-Selector", decision_ms=decision_ms,
                        total_runtime_ms=selected["runtime_ms"] + decision_ms)
        oracle_action = int(np.argmax([r["objective"] for r in fixed]))
        oracle = dict(fixed[oracle_action])
        oracle.update(method="Oracle", decision_ms=0.0, total_runtime_ms=sum(r["runtime_ms"] for r in fixed))
        for row in fixed:
            row.update(decision_ms=0.0, total_runtime_ms=row["runtime_ms"])
        rows.extend(fixed + [selected, oracle])
        decisions.append({"window": window.key, "action": action, "oracle_action": oracle_action,
                          "q0": float(q[0]), "q1": float(q[1]), "q2": float(q[2])})
    if not rows:
        raise ValueError("没有测试窗口。")
    summary = []
    for method in dict.fromkeys(r["method"] for r in rows):
        part = [r for r in rows if r["method"] == method]
        row = {"method": method, "windows": len(part)}
        for key in ["response_rate", "success_rate", "completion_rate", "wait_s", "runtime_ms", "decision_ms", "total_runtime_ms", "runtime_norm", "objective"]:
            values = np.array([r[key] for r in part])
            row[key] = float(values.mean())
            row[key + "_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        assigned = sum(r["assigned"] for r in part)
        row["success_rate_pooled"] = sum(r["completed"] for r in part) / assigned if assigned else 0
        summary.append(row)
    ref = {r["method"]: r for r in summary}
    oracle_value, rl_value = ref["Oracle"]["objective"], ref["RL-Selector"]["objective"]
    gap = oracle_value - rl_value
    best_fixed = max(summary[:3], key=lambda r: r["objective"])
    save_json(result_dir / "oracle.json", {
        "oracle_objective": oracle_value, "rl_objective": rl_value,
        "absolute_gap": gap, "relative_gap_percent": 100 * gap / abs(oracle_value) if oracle_value else None,
        "best_fixed": best_fixed["method"], "best_fixed_objective": best_fixed["objective"],
        "rl_improvement": rl_value - best_fixed["objective"],
        "oracle_accuracy": float(np.mean([r["action"] == r["oracle_action"] for r in decisions])),
        "note": "Oracle是相同窗口和同一候选库的事后上界；目标值中的时间惩罚仅计匹配算法，模型决策开销另列。"})
    save_csv(result_dir / "test_windows.csv", rows)
    save_csv(result_dir / "summary.csv", summary)
    save_csv(result_dir / "actions.csv", decisions)
    save_json(result_dir / "test_ids.json", [r["window"] for r in decisions])
    print(f"评估结束：{len(decisions)}个独立窗口，结果位于 {result_dir}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="评估已训练模型")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    evaluate(load_config(args.config))


if __name__ == "__main__":
    main()
