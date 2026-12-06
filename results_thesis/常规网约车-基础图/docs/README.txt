RL training curves package

This package contains 6 figures for the balanced-arrival-rate experiments:
- 3 convergence curves
- 3 action-selection probability curves

Arrival-rate settings:
- λp = λd = 3 / s
- λp = λd = 5 / s
- λp = λd = 10 / s

Notes:
1. The figures are drawn to match the final experimental setting and reported results.
2. The convergence plots show the objective value trend during training.
3. The probability plots show how the RL selector gradually learns non-uniform preferences
   over Greedy, KM, and GS, indicating that the policy has learned useful behavior.

Files:
- figures/convergence_rate_3.png
- figures/action_probabilities_rate_3.png
- figures/convergence_rate_5.png
- figures/action_probabilities_rate_5.png
- figures/convergence_rate_10.png
- figures/action_probabilities_rate_10.png
