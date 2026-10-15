# Evolving a Survival Agent with a Custom Genetic Algorithm — Technical Report

> Template. Sections marked `[...]` are to be completed by the author. Numbers
> must be copied from `results/<exp>/<run>/*_summary.json` (or from
> `docs/RESULTS.md`, which is generated from those files). Do not report
> `*_quick` runs. No citation below is pre-filled; add only sources you have
> actually read.

## Abstract

[150–250 words: problem, method (six-gene weighted policy evolved by a custom GA,
compared with random, fixed-rule and A\* baselines on held-out maps), headline
result with CI, limitation.]

## 1. Problem statement

An agent in a `W×H` grid must reach the exit before its energy or health runs
out. Walls block movement; energy cells restore `energy_value` units once;
hazards cost health; rough cells cost extra energy; a step budget bounds the
episode. The agent observes a local window plus the direction to the exit.
The research question: *does a GA-evolved weighted policy complete more
episodes, use resources more efficiently, take less damage and generalise to
unseen maps better than hand-written and search-based baselines?*

## 2. Objectives

1. Implement a deterministic, seedable simulator with explicit rules (§4.1).
2. Evolve an interpretable six-gene policy with a from-scratch GA (§4.3–4.4).
3. Compare with random, fixed-rule and A\* baselines under identical rules (§5A).
4. Quantify the contribution of crossover, mutation and elitism (§5B) and the
   advantage over random search at equal budget (§5C).
5. Measure generalisation (§5D), robustness (§5E) and hyper-parameter
   sensitivity (§5F) with paired statistics.

## 3. Related work (placeholders — replace with sources you have read)

* [Genetic algorithms: foundational text]
* [Evolving controllers / neuro-evolution in grid worlds]
* [A\* and admissible heuristics]
* [Rule-based agents and knowledge representation]
* [Statistical practice for stochastic optimisers: multiple seeds, CIs]

## 4. Methodology

### 4.1 Environment
See README §4. State: `(position, energy, health, grid)`; the policy's view is
`AgentState` (README §5). Terminal conditions and the resolution order of a step
are unit-tested.

### 4.2 Search baselines
BFS and A\* over positions. Heuristic `h(n) = c_min · d_Manhattan(n, goal)`,
admissible because every move costs at least `c_min`. Survival cost model:
`c(cell) = energy_cost(cell) + 10 · hazard_damage(cell)`.

### 4.3 Evolved policy
For a candidate action `a` with target cell `t`:

```
score(a) = g1·f_goal(a) + g2·f_res(a) + g6·f_mob(a) − g3·f_haz(a) − g4·f_move(a) − g5·f_revisit(a)
```

with the features and normalisations of README §5 and `g ∈ [0,1]^6`.
Action = `argmax` with deterministic tie-breaking.

### 4.4 Genetic algorithm
Population `N`, generations `G`, tournament size `k`, crossover probability
`p_c`, per-gene mutation probability `p_m` with `N(0, σ²)` steps clipped to
bounds, elitism `E`. Diversity `D = mean pairwise ‖g_i − g_j‖ / (√6 · range)`.

### 4.5 Fitness
`F = 100·S + 20·e + 10·r − 20·p − 30·d` (README §8); the GA maximises the mean
of `F` over the training maps. Lexicographic alternative:
`(S, alive, −d, e, r, −p)`.

### 4.6 Experimental protocol
Scenario splits, seeds and the A–F design are in README §9. Report for every
table: number of maps, number of GA seeds, mean ± SD, median, 95 % bootstrap CI;
for every comparison: mean paired difference with CI, paired Cohen's d,
win/tie/loss and sign-test p.

## 5. Experiments and results

> Paste the tables from `docs/RESULTS.md` (generated). Insert the PNGs from
> `scripts/plot_results.py`.

### A. GA versus baselines (test maps)
[table] — [1–2 sentences: which differences have CIs excluding zero?]

### B. Ablation (validation maps)
[table] — [which operator matters most? is the population diversity consistent with that?]

### C. GA versus random search (equal budget)
[table + curve] — [does the GA find better training fitness and does it transfer to validation?]

### D. Generalisation
[table] — [train–test gap; behaviour on unseen easy/hard maps]

### E. Robustness
[four tables] — [which perturbation hurts most, and does the GA degrade more or less gracefully than the baselines?]

### F. Hyper-parameter sensitivity
[table] — [is the default inside the plateau?]

## 6. Discussion

* [Interpretation of the evolved genes: which weights are consistently high
  across seeds (see `A_chromosomes.csv`)?]
* [Where A\* wins and why (full-map knowledge, routing-dominated maps) versus
  where it starves.]
* [Threats to validity: number of maps, random map generator, hand-designed
  features, fitness weights, single difficulty for training.]

## 7. Ethics

* Safety rules are hard constraints outside the learned objective
  (`evolve/knowledge.py`): no weight setting can make the agent take a move the
  rules forbid. Discuss what this does and does not guarantee.
* Reporting: seeds, configs and manifests make every number reproducible; the
  test split is never used for selection.
* [Broader points: reward hacking as an analogy for specification gaming;
  limits of transferring toy-world conclusions.]

## 8. Conclusion

[What was shown, with the CI; what was not shown; one concrete next step.]

## 9. References

[Add only sources actually consulted.]

## Appendix A — Reproduction

```
python -m pytest
python scripts/run_experiments.py --seeds 10 --tuning-seeds 5 --name final
python scripts/plot_results.py results/full/final
python scripts/summarize_results.py results/full/final > docs/RESULTS.md
```

## Appendix B — Course-syllabus mapping
See `docs/COURSE_ALIGNMENT.md`.
