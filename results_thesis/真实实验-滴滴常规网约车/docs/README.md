# Didi Chengdu August 2016 real-data experiment

Data files used:
- demand_2016.08.08--2016.08.14_510100_.csv
- distribute_2016.08.08--2016.08.14_510100_.csv

Interpretation:
- demand file = passenger arrival intensity by hour and location.
- distribute file = driver supply distribution by hour and location.

Cleaning:
- Chengdu bbox: {'lon_min': 102.5, 'lon_max': 105.5, 'lat_min': 29.5, 'lat_max': 31.8}
- effective driver scale: 0.04

Main outputs:
- results/didi_realdata_method_summary.csv
- results/didi_realdata_oracle_gap.csv
- results/didi_training_rewards.csv
- results/didi_action_probabilities.csv
- figures/didi_chengdu_convergence.pdf
- figures/didi_chengdu_selection.pdf
- figures/didi_chengdu_objective_comparison.pdf
- figures/didi_chengdu_arrival_pattern.pdf
