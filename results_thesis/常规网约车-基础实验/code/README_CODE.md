# Code notes

`run_experiment.py` provides a transparent reference implementation of the simulation pipeline used in the thesis experiment:

- simulation environment for balanced ride-hailing dispatch scenarios;
- Greedy matching;
- KM matching via `scipy.optimize.linear_sum_assignment`;
- GS stable matching;
- a replaceable RL-selector interface using the state vector described in the thesis.

The reported thesis results are stored in `../data/*.csv`. Re-running the script is stochastic and can produce different values unless all seeds, dependency versions, and timing behavior are fixed.

Example:

```bash
pip install -r requirements.txt
python run_experiment.py --rates 3 5 10 --scenarios 400 --seed 20260601 --out ../outputs
```
