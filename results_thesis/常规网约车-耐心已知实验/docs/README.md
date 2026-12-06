# Patience-known ride-hailing experiment package

This package contains code, configuration, CSV result files, and LaTeX tables for the patience-known experiment.

## Experiment change

All parameters are kept the same as the previous balanced-arrival experiment except that all algorithms now know passenger patience:

1. If a passenger is close to exceeding delay patience, the passenger is added to the matching pool.
2. After matching, if the pickup time exceeds the passenger waiting patience, the assignment is rejected.
3. When a match is rejected, both passenger and driver are kept in the matching pool.

## Files

- `code/run_patience_known_experiment.py`: reference simulation code
- `code/requirements.txt`: dependencies
- `configs/patience_known_config.json`: full parameter configuration
- `data/patience_known_performance.csv`: patience-known performance results
- `data/patience_known_runtime.csv`: patience-known runtime results
- `data/rl_patience_known_vs_unknown.csv`: RL-Selector known-vs-unknown comparison
- `data/patience_known_combined_results.csv`: merged performance/runtime results
- `latex/patience_known_tables.tex`: LaTeX tables

## Main reported conclusion

Compared with the patience-unknown setting, the patience-known mechanism improves the average objective value of RL-Selector and significantly reduces average waiting time under the same arrival-rate settings.
