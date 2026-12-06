Runtime penalty ablation experiment package.

Files:
- data/runtime_penalty_ablation_results.csv
- data/runtime_penalty_action_proportions.csv
- configs/runtime_penalty_ablation_config.json
- latex/ablation_section.tex

Key design:
- Full Model is trained with runtime penalty lambda=60.
- w/o Runtime Penalty is trained with lambda=0.
- Both are evaluated using the same full objective with lambda=60 for fair comparison.
