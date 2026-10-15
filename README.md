# PROJECT EVOLVE — evolving a survival agent with a custom Genetic Algorithm

A research-oriented, software-only AI project. An autonomous agent must cross a
grid world containing walls, energy cells, hazards, rough terrain and an exit
while managing limited energy and health. A **custom Genetic Algorithm** (no GA
library) evolves the six weights of the agent's decision policy. The project
compares the evolved policy with random, fixed-rule and A\* baselines, runs
ablations, random-search and robustness studies, and reports paired statistics.
A Pygame desktop app shows the agent, the evolution and the comparisons live.

No website, no external AI APIs, no cloud inference, no pre-trained models.

---

## 1. Installation

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # numpy, pygame, matplotlib, pytest
python -m pytest                     # ~15 s, 75 tests
```

Python ≥ 3.10 is required (tested on 3.13). Pygame needs a display for the GUI;
every other script is headless.

## 2. Run commands

| What | Command |
|---|---|
| Desktop simulator | `python scripts/run_gui.py [--difficulty easy\|medium\|hard] [--chromosome file.json]` |
| Train the GA (headless) | `python scripts/run_ga.py --seeds 0 1 2 --generations 25 --population 30` |
| Full experiment suite A–F | `python scripts/run_experiments.py --seeds 10 --tuning-seeds 5 --name final` |
| Smoke run of the suite (minutes) | `python scripts/run_experiments.py --quick` |
| Replay a policy on a map | `python scripts/replay.py --policy astar_survival --seed 3042 --ascii` |
| Replay an evolved chromosome | `python scripts/replay.py --chromosome results/ga/<run>/best_seed0.json --ascii` |
| PNG charts from a results dir | `python scripts/plot_results.py results/full/<run>` |
| Markdown tables from a results dir | `python scripts/summarize_results.py results/full/<run> > docs/RESULTS.md` |
| Headless GUI smoke test | `python scripts/run_gui.py --headless` |

### GUI controls

Buttons (hot-keys in brackets): **Start/Pause** (space), **Step** (n), **Reset** (r),
**Speed −/+** (−/=), **Policy** cycle (p), **Map >** (m), **Difficulty** (d),
**Evolve** (e), **Stop GA** (s), **Compare** (c), **Eval test** (t), **Save best** (w),
Esc quits.

* *Simulate*: watch random / fixed-rule / A\*(steps) / A\*(survival) / evolved
  act on the current map. The numbers next to the agent are the policy's action
  scores for each candidate move.
* *Evolve*: runs the GA (20×20 by default in the GUI) in a worker process; the
  grid replays the best-so-far chromosome on a training map while the fitness,
  success-rate/diversity and component charts update each generation.
* *Compare*: every policy is run on the held-out test maps in the worker and
  summarised in a table with 95 % bootstrap CIs; the grid overlays each
  policy's trajectory on the current map.
* *Eval test*: evaluates the current best chromosome on train / val / test and
  fills the generalisation chart.

All displayed values are computed at run time.

## 3. Project structure

```
evolve/
  config.py        EnvConfig, PolicyConfig, FitnessConfig, GAConfig, ExperimentConfig (+ JSON I/O, presets)
  environment.py   GridMap generation (seeded, reachability-validated), GridWorld simulator, rules
  agent.py         Observation, AgentState, legal-action filtering, deterministic argmax, Policy ABC, Agent
  knowledge.py     rule-based knowledge base (At/Hazard/Resource/...) and logical safety rules R1-R3
  search.py        BFS, A* (survival-aware cost model, admissible heuristic, path reconstruction, stats)
  baselines.py     RandomPolicy, FixedRulePolicy, AStarPolicy (steps | survival)
  policy.py        six-gene EvolvedPolicy: feature vectors, signed weighted score
  fitness.py       weighted fitness F = 100S + 20e + 10r - 20p - 30d, lexicographic alternative
  ga.py            custom GA: init, tournament, 3 crossovers, bounded mutation, elitism, diversity, random search
  evaluation.py    scenarios and splits, episode runner, per-episode metrics
  stats.py         mean/SD/median/bootstrap CI, paired bootstrap, paired Cohen's d, sign test
  persistence.py   CSV/JSON export, run directories, manifests, chromosome files
  experiments.py   experiments A-F and the run_all driver
  plots.py         matplotlib charts (headless Agg)
  gui/app.py       Pygame application;  gui/worker.py  worker process + message queue
scripts/           run_gui.py, run_ga.py, run_experiments.py, replay.py, plot_results.py, summarize_results.py
tests/             75 pytest tests incl. end-to-end evolution and headless GUI
docs/              REPORT_TEMPLATE.md, COURSE_ALIGNMENT.md, RESULTS.md (generated from a real run)
results/           written by the scripts (CSV, JSON, PNG, manifests)
```

The simulation and AI code (`evolve/*.py`) never imports Pygame; the GUI is a
client of the same functions the headless scripts use.

## 4. The environment (`evolve/environment.py`)

* Grid cells: `EMPTY`, `WALL`, `ENERGY`, `HAZARD`, `ROUGH`. Start and goal are
  empty cells at least `min_goal_distance` apart.
* Actions `UP, RIGHT, DOWN, LEFT`. Moving into a wall or off-grid is illegal and
  raises `IllegalActionError` (policies only ever see legal actions).
* Costs: entering a cell costs `move_cost` (1) energy, `rough_cost` (2) for rough
  cells. Entering a hazard costs `hazard_damage` (1) health; hazards persist.
* `ENERGY` cells add `energy_value` (12) energy, clipped to `max_energy`, and are
  consumed (one-shot ⇒ no farming). Energy that is clipped away is *not* useful.
* Step order: move → pay energy → cell effect → goal? → health ≤ 0? → energy ≤ 0? →
  step budget? Reaching the goal wins even if energy hits 0 on that move.
* Outcomes: `success`, `dead`, `energy_depleted`, `timeout`.
* Map generation is a pure function of `(EnvConfig, seed)`; candidates whose goal
  is unreachable (BFS) are rejected.
* Difficulty presets (`easy`, `medium`, `hard`) set size, densities and energy.
  Starting energy (16 on medium) is deliberately below the typical start–goal
  distance, so a pure path follower must collect energy to survive.

## 5. The agent and policy

`AgentState` = position, energy, health, step counter, a local observation
window (radius 2, border seen as wall, goal direction known), and the set of
visited cells with visit counts. The `Agent` computes the legal actions, applies
the optional logical safety rules, asks the policy for one action, verifies it is
in the candidate set and steps the world.

**Chromosome** `g = (g_goal, g_res, g_haz, g_move, g_revisit, g_mob) ∈ [0,1]^6`.

For each candidate action the policy computes six normalised features:

| feature | range | meaning | sign |
|---|---|---|---|
| `f_goal` | [−1, 1] | decrease in goal distance (Manhattan by default; BFS optional) | + |
| `f_res` | [0, 1] | `(1 − energy/max) × {1 on a resource, 0.5 approaching a visible one, 0}` | + |
| `f_mob` | [0, 1] | passable exits of the target cell (other than where we came from) / 3 | + |
| `f_haz` | [0, 1] | 1 on a hazard, else 0.5 × hazard neighbours / 4 | − |
| `f_move` | (0, 1] | energy cost of the target / `rough_cost` | − |
| `f_revisit` | [0, 1] | min(visits, 3) / 3 | − |

`score(a) = g_goal·f_goal + g_res·f_res + g_mob·f_mob − g_haz·f_haz − g_move·f_move − g_revisit·f_revisit`.
Highest score wins; exact ties resolve in enum order `UP, RIGHT, DOWN, LEFT`.
Genes are weights only — the sign of every term is fixed by the feature's
meaning, so cost features can only reduce a score. Nothing in the chromosome
encodes a fixed route.

**Safety rules** (`evolve/knowledge.py`, applied to *every* policy): R1 never
enter a hazard that would kill you, R2 never enter a cell if the cost would
leave 0 energy — unless the cell is the goal. If the rules would leave no
action, the full legal set is used.

## 6. Core AI algorithms

* **BFS** and **A\*** over the position state space with explicit frontier,
  visited/closed sets, parent pointers, path reconstruction and statistics
  (nodes expanded/generated, max frontier, path length and cost).
* A\* heuristic: `h = move_cost × Manhattan` — admissible and consistent because
  every move costs at least `move_cost`. Cost models: `steps` (unit) and
  `survival` (energy cost + 10 × hazard damage), so the survival variant trades
  steps for safety.
* **A\* is a pathfinding baseline, not a survival optimum.** It plans a path and
  never detours for energy, so it can starve on maps whose cheapest path is
  longer than the starting energy allows. The real task is a resource-constrained
  problem; A\* answers only the routing sub-problem.
* **Fixed-rule baseline**: hand-written priorities (seek visible energy when
  below 50 %, reduce goal distance, avoid hazards/rough, avoid revisits).
* **Random baseline**: uniform over the candidate actions, seeded per
  `(policy seed, map seed)` so paired comparisons are reproducible.

## 7. Genetic algorithm (`evolve/ga.py`)

Generational GA with uniform random initialisation inside the gene box,
tournament selection (size 3), crossover (`uniform` default; `one_point`,
`arithmetic` available) with probability 0.8, per-gene Gaussian mutation
(p = 0.2, σ = 0.15) clipped to bounds, elitism (2), generational replacement,
stopping on generation count / patience / target fitness, and diversity
tracking (mean pairwise distance normalised by the box diameter). Fitness is
cached within a generation so elites are not re-simulated. A seeded uniform
random search with the same evaluation budget is provided for experiment C.

## 8. Fitness (`evolve/fitness.py`)

`F = 100·S + 20·e + 10·r − 20·p − 30·d` with `S` = success, `e` = remaining
energy / max, `r` = useful energy collected / total resource energy on the map,
`p` = steps / budget, `d` = min(1, damage / max health). Range [−50, 130]; a
success with the worst secondary components (50) still beats the best failure
(30), which is tested (`test_success_dominates_secondary_components`).
`r` cannot be farmed: resources are consumed on first entry and clipped pickups
earn nothing. The **lexicographic** mode compares `(S, alive, −d, e, r, −p)`
after averaging each component over the training maps. A policy's fitness is
always the mean over several training maps, never one map.

## 9. Experiment methodology

Scenario seeds: train = `base+1000+i`, val = `base+2000+i`, test = `base+3000+i`
(disjoint). Defaults: 16 / 8 / 24 maps, 10 independent GA seeds, GA 30 × 25.
The training-set size was chosen on the *validation* maps (8 vs 16 training
maps: 0.47 vs 0.63 validation success over 4 seeds); the test maps played no
part in that choice.

| exp | question | data used | notes |
|---|---|---|---|
| A | GA vs random / fixed-rule / A\* | **test** | 10 GA seeds; per-map mean over seeds, paired by map |
| B | ablation: no crossover / mutation / elitism | val | tuning-type study, never touches test |
| C | GA vs random search, equal budget (`pop × gens`) | val | curves on the evaluation axis |
| D | generalisation train → val → test, plus unseen easy/hard maps | all splits | no retraining |
| E | robustness: half the resources, double hazards, 70 % start energy, new layouts | test | perturbed rules, same trained chromosomes |
| F | sensitivity: population size (budget-matched), mutation rate, tournament size | val | |

Statistics (`evolve/stats.py`): mean, sample SD, median, min/max, 95 % bootstrap
percentile CI over maps; paired comparisons use the paired bootstrap CI of the
mean difference, paired Cohen's d, win/tie/loss counts and an exact two-sided
sign test. Assumptions: maps are i.i.d. samples from the generator; with 24
test maps the intervals are still wide — treat borderline results as inconclusive.

Every run writes `manifest.json` (config, seeds, versions, runtime),
`*_episodes.csv` (one row per episode: success, outcome, steps, energy, health,
damage, resources, fitness components, runtime, errors), `*_generations.csv`
(per generation: best/mean/std/median fitness, success rates, diversity, best
chromosome, cumulative evaluations and runtime) and `*_summary.json`.

Re-run any experiment exactly with `python scripts/run_experiments.py --config
results/<exp>/<run>/config.json`.

### Interpreting results

* Success rate is the primary metric; fitness folds in efficiency and safety.
* The GA sees only Manhattan goal distance and a 5×5 window; A\* sees the whole
  map. A\* winning on routing-dominated maps and losing on energy-starved ones is
  the expected pattern, not a bug.
* A GA − baseline CI that excludes 0 with a clear win/loss majority is reasonable
  evidence; anything else should be reported as "no significant difference".
* Quick runs (`*_quick`) are smoke tests. They are labelled as such in the
  manifest and summary and must not be reported.

`docs/RESULTS.md` is generated by `scripts/summarize_results.py` from the real
run in `results/full/final` that ships with the repository.

### Findings from the shipped run (`results/full/final`, 10 GA seeds, medium difficulty)

All numbers below are copied from `docs/RESULTS.md`; CIs are 95 % bootstrap
intervals over the 24 held-out test maps unless stated otherwise.

* **GA vs random**: success 0.78 [0.61, 0.91] vs 0.00; paired fitness
  difference +89.6 [68.3, 108.3], paired d = 1.77, 20 wins / 4 losses,
  sign-test p = 0.002. The evolved policy is unambiguously better than chance.
* **GA vs hand-written and A\* baselines on the standard test maps**: no
  significant difference. GA 0.78, fixed-rule 0.79, A\*(survival) 0.83,
  A\*(steps) 0.75 success; every paired fitness CI includes zero
  (e.g. GA − fixed-rule −2.5 [−7.9, 2.8]). The GA matches a hand-tuned rule
  system without any human tuning of the weights, but it does not beat it.
* **Where the GA wins**: under 70 % starting energy (experiment E) it keeps
  0.69 [0.52, 0.84] success while A\*(steps) drops to 0.29 and A\*(survival)
  to 0.46; GA − A\*(steps) = +48.0 [25.9, 69.4], 18/6 wins, p = 0.023. This
  is the expected failure mode of a pure path planner (no energy detours).
  On unseen *hard* maps (experiment D) the GA reaches 0.42 [0.27, 0.56]
  vs 0.29 for fixed-rule and 0.25 for A\*(steps), tied with A\*(survival).
* **Where the GA loses**: with half the resources or new wall layouts,
  A\*(survival) is better (e.g. new layouts: GA − A\*(survival) = −26.3
  [−44.6, −8.3]); full-map knowledge pays off when energy is less binding.
* **Generalisation gap**: train 0.89 → test 0.78 success (validation 0.53;
  the 8 validation maps are harder for every policy — fixed-rule gets 0.38
  there).
* **Ablation / random search (validation)**: removing crossover, mutation or
  elitism changes mean fitness by 1–2 points with CIs spanning zero, and
  random search with the same 750-evaluation budget is only 3.2 [−0.6, 8.4]
  fitness points worse. With a six-dimensional, fairly smooth search space
  the GA's operators matter little at this budget — an honest negative
  result worth discussing in the report.
* **Hyper-parameters**: the defaults (pop 30, p_m 0.2, tournament 3) sit on
  the plateau; p_m = 0.05 collapses diversity (0.026 at the end) and scores
  lowest.
* **Evolved genes** (mean ± SD over 10 seeds): goal 0.16 ± 0.03,
  resource 0.92 ± 0.10, hazard 0.51 ± 0.25, move 0.52 ± 0.21,
  revisit 0.86 ± 0.12, mobility 0.47 ± 0.16. Every seed converged to
  "seek resources, avoid revisits, weak direct goal pull" — the goal feature
  is kept small because a strong Manhattan pull walks into dead ends.


## 10. Limitations

* Only six real-valued genes: the policy is interpretable but cannot learn
  multi-step plans; features are hand-designed.
* The goal-direction feature assumes the agent knows where the exit is.
* Maps are random, not adversarial; 16 test maps give coarse CIs.
* Fitness weights are hand-chosen (the lexicographic mode is the alternative).
* Single-process evaluation; a full A–F run takes roughly 40–60 minutes on a
  laptop (10 seeds, 5 tuning seeds).
* The GUI GA (20×20, 6 maps) is smaller than the research configuration.

## 11. Troubleshooting

| symptom | fix |
|---|---|
| `pygame.error: No available video device` | run with a display, or use `--headless` / `SDL_VIDEODRIVER=dummy` for tests |
| ALSA warnings on Linux | harmless; set `SDL_AUDIODRIVER=dummy` |
| `MapGenerationError` | wall density too high for the grid size; lower `wall_density` or raise `max_attempts` |
| GUI feels slow during Evolve | the GA runs in a separate process; lower generations/population in `App.__init__` or wait — rendering stays responsive |
| Results differ between machines | floating-point ties are broken deterministically; differences should be nil. Check numpy versions in `manifest.json` |
| `ModuleNotFoundError: evolve` | run scripts from the project root or `pip install -e .`-style `PYTHONPATH=.` |

## 12. Ethics

The agent is a toy, but the design choices mirror real ones: safety rules are
hard constraints outside the learned objective, so no fitness weight can make
the agent choose a lethal move; results are reported with uncertainty and
without tuning on the test set; and every number in the docs is traceable to a
seeded run. See `docs/REPORT_TEMPLATE.md` for the ethics discussion template.
