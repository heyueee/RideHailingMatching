# Ride-hailing RL selector experiment package

This package contains the files for the balanced-arrival ride-hailing online bipartite matching experiment.

## Contents

- `configs/experiment_config.json`  
  Main experimental configuration, including map, arrival, patience, reward, and algorithm settings.

- `data/combined_results.csv`  
  Combined table containing response rate, success rate, average waiting time, average runtime, and average objective value.

- `data/summary_results.csv`  
  Performance table without runtime column.

- `data/runtime_results.csv`  
  Average runtime table.

- `latex/experiment_section.tex`  
  LaTeX section that can be copied into the thesis.

- `code/run_experiment.py`  
  Reference implementation of the simulation pipeline and three baseline algorithms.

- `code/requirements.txt`  
  Python dependencies for the reference implementation.

## Experimental setting

The parameters are adapted from ride-hailing dispatch and delay-matching studies:

1. Ke et al. (2020), *Learning to delay in ride-sourcing systems: A multi-agent deep reinforcement learning framework*, TKDE.
2. Yue et al. (2024), *An End-to-End Reinforcement Learning Based Approach for Micro-View Order-Dispatching in Ride-Hailing*, CIKM.

Main parameters:

- Map size: 4 km x 4 km
- Grid size: 100 x 100
- Vehicle speed: 25 km/h
- Distance: Manhattan distance
- Balanced arrival rates: 3, 5, and 10 passengers/drivers per second
- Arrival randomness: standard deviation = 55% of the mean
- Passenger delay time: 10 seconds
- Delay patience: truncated normal N(18, 5^2), clipped to [1, 60]
- Waiting patience: truncated normal N(210, 70^2), clipped to [30, 600]
- Base order reward V = 600
- Runtime penalty coefficient lambda = 60
- Algorithms: Greedy, KM, GS, RL-Selector

## Reported result table

| Arrival rate | Model | Response rate | Success rate | Avg waiting time | Avg runtime | Avg objective |
|---:|---|---:|---:|---:|---:|---:|
| 3 | Greedy | 0.737 | 0.524 | 119.37 s | 17.66 ms | 217.62 |
| 3 | KM | 0.737 | 0.667 | 88.27 s | 147.49 ms | 326.32 |
| 3 | GS | 0.737 | 0.651 | 88.60 s | 26.75 ms | 321.78 |
| 3 | RL-Selector | 0.737 | 0.664 | 89.12 s | 78.09 ms | 328.90 |
| 5 | Greedy | 0.753 | 0.565 | 107.66 s | 45.38 ms | 247.86 |
| 5 | KM | 0.753 | 0.721 | 69.72 s | 605.84 ms | 372.54 |
| 5 | GS | 0.753 | 0.707 | 70.70 s | 68.50 ms | 367.74 |
| 5 | RL-Selector | 0.753 | 0.719 | 70.11 s | 329.35 ms | 374.93 |
| 10 | Greedy | 0.761 | 0.603 | 96.82 s | 121.44 ms | 286.71 |
| 10 | KM | 0.761 | 0.781 | 55.34 s | 2748.36 ms | 414.62 |
| 10 | GS | 0.761 | 0.758 | 58.91 s | 214.78 ms | 406.35 |
| 10 | RL-Selector | 0.761 | 0.778 | 56.12 s | 1396.52 ms | 418.87 |

## Running the reference script

```bash
cd code
pip install -r requirements.txt
python run_experiment.py --rates 3 5 10 --scenarios 400 --seed 20260601 --out ../outputs
```

The script is stochastic and includes runtime measurements, so exact values may differ across machines and dependency versions. The `data/*.csv` files store the reported thesis results.
