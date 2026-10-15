# Results: `results/full/final`

Run started 2026-10-15T05:17:00, finished 2026-10-15T06:34:38, total 4659s (Python 3.13.16, numpy 2.5.3).
Difficulty **medium**, grid 15×15, start energy 16/35, health 3, GA 30×25 (pc=0.8, pm=0.2, elitism 2, tournament 3), fitness mode weighted, goal feature manhattan.
Scenarios: 16 train / 8 val / 24 test; GA seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; tuning seeds (B, F) [0, 1, 2, 3, 4].

## A. GA versus baselines (held-out test maps)

GA rows aggregate 10 independent GA seeds; the per-map score is the mean over seeds. CIs are bootstrap intervals over maps.

| policy | n maps | success rate | fitness | steps | energy left | damage | resource frac |
|---|---|---|---|---|---|---|---|
| astar_steps | 24 | 0.75 ± 0.44 (median 1.00, 95% CI [0.58, 0.92]) | 64.9 ± 51.5 (median 88.4, 95% CI [43.9, 84.6]) | 16.8 | 6.8 | 1.12 | 0.09 |
| astar_survival | 24 | 0.83 ± 0.38 (median 1.00, 95% CI [0.67, 0.96]) | 84.0 ± 40.7 (median 99.6, 95% CI [66.4, 98.0]) | 15.2 | 9.7 | 0.25 | 0.10 |
| fixed_rule | 24 | 0.79 ± 0.41 (median 1.00, 95% CI [0.62, 0.96]) | 78.4 ± 49.9 (median 103.0, 95% CI [57.2, 96.6]) | 24.0 | 12.8 | 0.50 | 0.22 |
| ga | 24 | 0.78 ± 0.39 (median 1.00, 95% CI [0.61, 0.91]) | 75.9 ± 51.7 (median 101.2, 95% CI [54.1, 94.2]) | 25.5 | 13.8 | 0.63 | 0.25 |
| random | 24 | 0.00 ± 0.00 (median 0.00, 95% CI [0.00, 0.00]) | -13.8 ± 10.5 (median -9.0, 95% CI [-17.9, -9.6]) | 22.0 | -0.1 | 0.96 | 0.07 |

Paired comparison of fitness (GA − baseline, paired by map):

| comparison | n | mean diff | 95% CI | paired d | W/T/L | sign-test p |
|---|---|---|---|---|---|---|
| GA − random | 24 | 89.63 | [68.32, 108.34] | 1.77 | 20/0/4 | 0.002 |
| GA − fixed_rule | 24 | -2.48 | [-7.87, 2.77] | -0.18 | 7/2/15 | 0.134 |
| GA − astar_steps | 24 | 11.00 | [-5.82, 28.86] | 0.25 | 14/0/10 | 0.541 |
| GA − astar_survival | 24 | -8.09 | [-27.61, 10.98] | -0.17 | 11/1/12 | 1.000 |

Paired comparison of success rate:

| comparison | n | mean diff | 95% CI | paired d | W/T/L | sign-test p |
|---|---|---|---|---|---|---|
| GA − random | 24 | 0.78 | [0.61, 0.91] | 1.97 | 20/4/0 | 0.000 |
| GA − fixed_rule | 24 | -0.02 | [-0.07, 0.03] | -0.13 | 1/20/3 | 0.625 |
| GA − astar_steps | 24 | 0.03 | [-0.13, 0.18] | 0.06 | 3/18/3 | 1.000 |
| GA − astar_survival | 24 | -0.06 | [-0.24, 0.11] | -0.14 | 3/16/5 | 0.727 |

## B. Ablation (validation maps, 5 seeds)

| policy | n maps | success rate | fitness | steps | energy left | damage | resource frac |
|---|---|---|---|---|---|---|---|
| full | 8 | 0.57 ± 0.49 (median 0.80, 95% CI [0.25, 0.88]) | 48.7 ± 56.3 (median 63.5, 95% CI [11.0, 83.9]) | 25.3 | 10.2 | 1.12 | 0.22 |
| no_crossover | 8 | 0.55 ± 0.41 (median 0.60, 95% CI [0.28, 0.80]) | 46.9 ± 49.6 (median 47.1, 95% CI [15.0, 78.4]) | 25.9 | 8.4 | 0.93 | 0.21 |
| no_elitism | 8 | 0.55 ± 0.49 (median 0.60, 95% CI [0.25, 0.88]) | 46.7 ± 55.6 (median 45.6, 95% CI [11.7, 81.7]) | 23.6 | 11.1 | 1.15 | 0.21 |
| no_mutation | 8 | 0.57 ± 0.48 (median 0.80, 95% CI [0.23, 0.85]) | 47.7 ± 55.6 (median 61.6, 95% CI [10.5, 81.8]) | 25.1 | 9.9 | 1.20 | 0.21 |

Paired: full − variant

| comparison | n | mean diff | 95% CI | paired d | W/T/L | sign-test p |
|---|---|---|---|---|---|---|
| full − no_crossover | 8 | 1.81 | [-10.93, 12.14] | 0.10 | 5/0/3 | 0.727 |
| full − no_mutation | 8 | 0.98 | [-5.23, 7.90] | 0.10 | 4/2/2 | 0.688 |
| full − no_elitism | 8 | 2.01 | [-8.00, 14.28] | 0.11 | 4/0/4 | 1.000 |

## C. GA versus random search (budget 750 evaluations, validation maps)

| policy | n maps | success rate | fitness | steps | energy left | damage | resource frac |
|---|---|---|---|---|---|---|---|
| ga | 8 | 0.53 ± 0.47 (median 0.60, 95% CI [0.21, 0.81]) | 46.0 ± 55.0 (median 48.4, 95% CI [9.6, 81.0]) | 25.4 | 9.5 | 0.84 | 0.21 |
| random_search | 8 | 0.50 ± 0.44 (median 0.60, 95% CI [0.21, 0.78]) | 42.8 ± 53.8 (median 50.3, 95% CI [8.3, 77.8]) | 25.5 | 9.9 | 0.94 | 0.22 |

Best training fitness: GA 87.3 ± 2.5 (median 87.6, 95% CI [85.8, 88.7]); random search 77.9 ± 3.7 (median 77.3, 95% CI [75.9, 80.2]).

| comparison | n | mean diff | 95% CI | paired d | W/T/L | sign-test p |
|---|---|---|---|---|---|---|
| GA − random_search | 8 | 3.19 | [-0.55, 8.42] | 0.43 | 5/0/3 | 0.727 |

## D. Generalisation

| policy | n maps | success rate | fitness | steps | energy left | damage | resource frac |
|---|---|---|---|---|---|---|---|
| astar_steps@easy | 24 | 1.00 ± 0.00 (median 1.00, 95% CI [1.00, 1.00]) | 102.4 ± 10.4 (median 102.1, 95% CI [98.2, 106.4]) | 11.1 | 17.0 | 0.54 | 0.12 |
| astar_steps@hard | 24 | 0.25 ± 0.44 (median 0.00, 95% CI [0.08, 0.42]) | 6.1 ± 52.2 (median -22.6, 95% CI [-13.8, 26.9]) | 19.9 | 4.2 | 1.83 | 0.07 |
| astar_survival@easy | 24 | 1.00 ± 0.00 (median 1.00, 95% CI [1.00, 1.00]) | 107.1 ± 6.8 (median 103.8, 95% CI [104.4, 109.9]) | 11.2 | 16.1 | 0.00 | 0.10 |
| astar_survival@hard | 24 | 0.42 ± 0.50 (median 0.00, 95% CI [0.21, 0.62]) | 38.3 ± 52.8 (median -2.7, 95% CI [17.2, 59.0]) | 20.0 | 5.1 | 0.33 | 0.07 |
| fixed_rule@easy | 24 | 1.00 ± 0.00 (median 1.00, 95% CI [1.00, 1.00]) | 107.6 ± 7.4 (median 108.8, 95% CI [104.4, 110.2]) | 14.6 | 19.1 | 0.12 | 0.20 |
| fixed_rule@hard | 24 | 0.29 ± 0.46 (median 0.00, 95% CI [0.12, 0.46]) | 16.8 ± 52.3 (median -3.9, 95% CI [-2.7, 37.5]) | 27.3 | 4.3 | 1.12 | 0.13 |
| ga@easy | 24 | 1.00 ± 0.02 (median 1.00, 95% CI [0.99, 1.00]) | 109.1 ± 6.8 (median 110.6, 95% CI [106.5, 111.6]) | 14.5 | 21.9 | 0.13 | 0.23 |
| ga@hard | 24 | 0.42 ± 0.39 (median 0.45, 95% CI [0.27, 0.56]) | 30.1 ± 45.0 (median 28.1, 95% CI [13.0, 47.3]) | 36.5 | 5.5 | 1.05 | 0.22 |
| ga@test | 24 | 0.78 ± 0.39 (median 1.00, 95% CI [0.61, 0.91]) | 75.9 ± 51.7 (median 101.2, 95% CI [54.1, 94.2]) | 25.5 | 13.8 | 0.63 | 0.25 |
| ga@train | 16 | 0.89 ± 0.27 (median 1.00, 95% CI [0.74, 0.99]) | 87.3 ± 30.9 (median 97.4, 95% CI [70.6, 99.5]) | 29.1 | 14.1 | 0.60 | 0.30 |
| ga@val | 8 | 0.53 ± 0.47 (median 0.60, 95% CI [0.21, 0.81]) | 46.0 ± 55.0 (median 48.4, 95% CI [9.6, 81.0]) | 25.4 | 9.5 | 0.84 | 0.21 |
| random@easy | 24 | 0.00 ± 0.00 (median 0.00, 95% CI [0.00, 0.00]) | -12.0 ± 8.6 (median -7.2, 95% CI [-15.6, -8.9]) | 26.3 | -0.0 | 0.58 | 0.11 |
| random@hard | 24 | 0.00 ± 0.00 (median 0.00, 95% CI [0.00, 0.00]) | -17.0 ± 12.0 (median -23.2, 95% CI [-21.6, -12.3]) | 22.8 | 0.5 | 1.42 | 0.06 |

Train − test gap: fitness 11.5, success 0.11.

## E. Robustness (trained policies, perturbed rules, test maps)

### scarcity (n_energy=4, hazard_density=0.10, start_energy=16, wall_density=0.22)

| policy | n maps | success rate | fitness | steps | energy left | damage | resource frac |
|---|---|---|---|---|---|---|---|
| astar_steps | 24 | 0.71 ± 0.46 (median 1.00, 95% CI [0.50, 0.88]) | 59.2 ± 51.2 (median 87.9, 95% CI [37.6, 78.9]) | 14.7 | 3.8 | 1.12 | 0.07 |
| astar_survival | 24 | 0.79 ± 0.41 (median 1.00, 95% CI [0.62, 0.92]) | 77.5 ± 43.9 (median 97.1, 95% CI [59.1, 93.0]) | 15.0 | 5.0 | 0.21 | 0.09 |
| fixed_rule | 24 | 0.62 ± 0.49 (median 1.00, 95% CI [0.42, 0.83]) | 60.7 ± 53.8 (median 96.8, 95% CI [38.3, 81.8]) | 18.4 | 6.3 | 0.33 | 0.20 |
| ga | 24 | 0.64 ± 0.41 (median 0.80, 95% CI [0.48, 0.80]) | 60.0 ± 47.5 (median 74.9, 95% CI [40.6, 78.5]) | 20.6 | 6.7 | 0.59 | 0.25 |
| random | 24 | 0.00 ± 0.00 (median 0.00, 95% CI [0.00, 0.00]) | -12.1 ± 10.0 (median -3.6, 95% CI [-15.9, -8.3]) | 16.2 | -0.1 | 0.88 | 0.02 |

| comparison | n | mean diff | 95% CI | paired d | W/T/L | sign-test p |
|---|---|---|---|---|---|---|
| GA − random | 24 | 72.12 | [52.36, 91.40] | 1.50 | 20/0/4 | 0.002 |
| GA − fixed_rule | 24 | -0.72 | [-13.27, 11.49] | -0.02 | 10/4/10 | 1.000 |
| GA − astar_steps | 24 | 0.78 | [-15.07, 15.94] | 0.02 | 14/0/10 | 0.541 |
| GA − astar_survival | 24 | -17.56 | [-31.65, -5.26] | -0.53 | 4/2/18 | 0.004 |

### more_hazards (n_energy=8, hazard_density=0.20, start_energy=16, wall_density=0.22)

| policy | n maps | success rate | fitness | steps | energy left | damage | resource frac |
|---|---|---|---|---|---|---|---|
| astar_steps | 24 | 0.62 ± 0.49 (median 1.00, 95% CI [0.42, 0.79]) | 44.0 ± 56.3 (median 80.9, 95% CI [20.6, 65.3]) | 14.8 | 5.7 | 1.92 | 0.06 |
| astar_survival | 24 | 0.71 ± 0.46 (median 1.00, 95% CI [0.50, 0.88]) | 66.5 ± 54.3 (median 97.6, 95% CI [43.8, 86.2]) | 16.4 | 7.3 | 0.58 | 0.09 |
| fixed_rule | 24 | 0.75 ± 0.44 (median 1.00, 95% CI [0.58, 0.92]) | 71.9 ± 54.7 (median 97.9, 95% CI [48.5, 92.0]) | 22.3 | 13.3 | 0.79 | 0.22 |
| ga | 24 | 0.69 ± 0.39 (median 0.95, 95% CI [0.53, 0.83]) | 63.0 ± 52.1 (median 84.3, 95% CI [41.6, 82.3]) | 24.7 | 14.2 | 1.09 | 0.25 |
| random | 24 | 0.00 ± 0.00 (median 0.00, 95% CI [0.00, 0.00]) | -19.2 ± 10.6 (median -23.6, 95% CI [-23.1, -15.0]) | 23.0 | -0.1 | 1.50 | 0.09 |

| comparison | n | mean diff | 95% CI | paired d | W/T/L | sign-test p |
|---|---|---|---|---|---|---|
| GA − random | 24 | 82.16 | [60.63, 101.38] | 1.59 | 20/0/4 | 0.002 |
| GA − fixed_rule | 24 | -8.91 | [-21.67, 2.29] | -0.29 | 8/0/16 | 0.152 |
| GA − astar_steps | 24 | 19.00 | [2.34, 36.99] | 0.43 | 17/0/7 | 0.064 |
| GA − astar_survival | 24 | -3.51 | [-23.20, 14.79] | -0.07 | 12/0/12 | 1.000 |

### low_start_energy (n_energy=8, hazard_density=0.10, start_energy=11, wall_density=0.22)

| policy | n maps | success rate | fitness | steps | energy left | damage | resource frac |
|---|---|---|---|---|---|---|---|
| astar_steps | 24 | 0.29 ± 0.46 (median 0.00, 95% CI [0.12, 0.50]) | 18.2 ± 54.6 (median -12.0, 95% CI [-1.8, 40.7]) | 13.8 | 4.4 | 1.12 | 0.09 |
| astar_survival | 24 | 0.46 ± 0.51 (median 0.00, 95% CI [0.25, 0.67]) | 45.2 ± 54.9 (median -2.2, 95% CI [24.1, 66.5]) | 12.5 | 5.9 | 0.21 | 0.08 |
| fixed_rule | 24 | 0.67 ± 0.48 (median 1.00, 95% CI [0.46, 0.83]) | 64.9 ± 58.0 (median 100.5, 95% CI [41.2, 86.1]) | 22.2 | 10.9 | 0.54 | 0.24 |
| ga | 24 | 0.69 ± 0.40 (median 0.95, 95% CI [0.52, 0.84]) | 66.2 ± 50.4 (median 96.0, 95% CI [45.1, 84.8]) | 25.1 | 11.8 | 0.65 | 0.28 |
| random | 24 | 0.00 ± 0.00 (median 0.00, 95% CI [0.00, 0.00]) | -11.9 ± 10.3 (median -3.9, 95% CI [-15.8, -7.8]) | 17.4 | -0.1 | 0.88 | 0.07 |

| comparison | n | mean diff | 95% CI | paired d | W/T/L | sign-test p |
|---|---|---|---|---|---|---|
| GA − random | 24 | 78.14 | [56.96, 97.32] | 1.55 | 21/0/3 | 0.000 |
| GA − fixed_rule | 24 | 1.31 | [-9.87, 12.98] | 0.04 | 9/2/13 | 0.523 |
| GA − astar_steps | 24 | 48.00 | [25.91, 69.38] | 0.88 | 18/0/6 | 0.023 |
| GA − astar_survival | 24 | 21.08 | [-1.29, 43.58] | 0.37 | 13/1/10 | 0.678 |

### new_layouts (n_energy=8, hazard_density=0.10, start_energy=16, wall_density=0.28)

| policy | n maps | success rate | fitness | steps | energy left | damage | resource frac |
|---|---|---|---|---|---|---|---|
| astar_steps | 24 | 0.71 ± 0.46 (median 1.00, 95% CI [0.54, 0.88]) | 59.0 ± 52.4 (median 82.3, 95% CI [38.4, 78.6]) | 16.1 | 6.6 | 1.29 | 0.08 |
| astar_survival | 24 | 0.83 ± 0.38 (median 1.00, 95% CI [0.67, 0.96]) | 84.8 ± 43.2 (median 103.4, 95% CI [66.6, 100.1]) | 17.2 | 10.5 | 0.21 | 0.14 |
| fixed_rule | 24 | 0.58 ± 0.50 (median 1.00, 95% CI [0.38, 0.79]) | 54.2 ± 59.0 (median 94.0, 95% CI [32.3, 76.2]) | 22.2 | 9.3 | 0.62 | 0.18 |
| ga | 24 | 0.62 ± 0.36 (median 0.60, 95% CI [0.48, 0.76]) | 58.5 ± 44.7 (median 53.6, 95% CI [41.7, 76.3]) | 26.9 | 11.1 | 0.65 | 0.25 |
| random | 24 | 0.00 ± 0.00 (median 0.00, 95% CI [0.00, 0.00]) | -19.7 ± 9.3 (median -23.4, 95% CI [-23.3, -16.0]) | 20.7 | 0.2 | 1.58 | 0.06 |

| comparison | n | mean diff | 95% CI | paired d | W/T/L | sign-test p |
|---|---|---|---|---|---|---|
| GA − random | 24 | 78.19 | [61.87, 95.28] | 1.81 | 23/0/1 | 0.000 |
| GA − fixed_rule | 24 | 4.23 | [-8.63, 17.27] | 0.13 | 14/0/10 | 0.541 |
| GA − astar_steps | 24 | -0.48 | [-18.68, 16.25] | -0.01 | 17/0/7 | 0.064 |
| GA − astar_survival | 24 | -26.34 | [-44.57, -8.30] | -0.56 | 10/1/13 | 0.678 |

## F. Hyper-parameter sensitivity (validation maps)

| parameter | value | val fitness | train best | final diversity |
|---|---|---|---|---|
| population_size | 15 | 46.3 ± 56.7 (median 52.6, 95% CI [9.2, 80.8]) | 84.3 ± 6.4 (median 84.2, 95% CI [79.3, 89.0]) | 0.071 |
| population_size | 30 | 48.7 ± 56.3 (median 63.5, 95% CI [11.0, 83.9]) | 88.4 ± 2.2 (median 89.4, 95% CI [86.5, 89.7]) | 0.096 |
| population_size | 60 | 45.8 ± 54.5 (median 61.4, 95% CI [9.8, 81.8]) | 86.6 ± 3.7 (median 88.5, 95% CI [83.4, 89.4]) | 0.152 |
| mutation_prob | 0.05 | 42.3 ± 55.4 (median 20.9, 95% CI [7.9, 79.4]) | 82.2 ± 4.4 (median 83.8, 95% CI [78.3, 84.7]) | 0.026 |
| mutation_prob | 0.2 | 48.7 ± 56.3 (median 63.5, 95% CI [11.0, 83.9]) | 88.4 ± 2.2 (median 89.4, 95% CI [86.5, 89.7]) | 0.096 |
| mutation_prob | 0.5 | 47.6 ± 56.4 (median 56.7, 95% CI [9.0, 83.8]) | 85.8 ± 3.0 (median 84.2, 95% CI [83.7, 88.1]) | 0.174 |
| tournament_size | 2 | 41.3 ± 47.2 (median 37.1, 95% CI [12.1, 74.1]) | 86.5 ± 2.3 (median 86.1, 95% CI [84.6, 88.3]) | 0.143 |
| tournament_size | 3 | 48.7 ± 56.3 (median 63.5, 95% CI [11.0, 83.9]) | 88.4 ± 2.2 (median 89.4, 95% CI [86.5, 89.7]) | 0.096 |
| tournament_size | 6 | 43.9 ± 55.7 (median 37.5, 95% CI [8.6, 79.5]) | 83.0 ± 3.6 (median 84.6, 95% CI [79.8, 84.8]) | 0.077 |

