NYC Yellow Taxi 2026-04 validation experiment with increased runtime penalty.

Change:
- Runtime penalty lambda is increased from 60 to 5000.
- Other settings are unchanged.

Key result:
- RL-Selector average objective: 20964.67
- RL action distribution:
algorithm  selection_ratio
   Greedy         0.027778
       KM         0.569444
       GS         0.402778

Files:
- data/nyc_yellow_2026_04_lambda5000_summary.csv
- data/nyc_yellow_2026_04_lambda5000_window_results.csv
- data/nyc_yellow_2026_04_lambda5000_rl_action_distribution.csv
- configs/nyc_yellow_2026_04_lambda5000_config.json
- latex/nyc_yellow_2026_04_lambda5000_section.tex
