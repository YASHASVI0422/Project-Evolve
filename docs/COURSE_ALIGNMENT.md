# Mapping of PROJECT EVOLVE to an Artificial Intelligence course syllabus

| Syllabus topic | Where it appears | What to look at |
|---|---|---|
| Intelligent agents (PEAS, agent types) | `evolve/agent.py` | `Observation` (percepts), `AgentState`, `Policy` (agent function), `Agent` (agent program with legality/safety filtering). Performance measure = fitness (`evolve/fitness.py`); environment = `GridWorld`; actuators = four moves; sensors = 5×5 window + goal direction. The evolved agent is a *model-based reflex agent with learned utility weights*; A\* is a *goal-based* agent with full knowledge. |
| State-space representation | `evolve/search.py` module docstring | States = positions, actions = 4 moves, transition = neighbour cells, goal test, step cost models. |
| Uninformed search — BFS | `search.bfs` | FIFO frontier, visited set, parent pointers, path reconstruction, statistics (`SearchStats`). Also used for map reachability validation (`environment.bfs_distances`). |
| Informed search — A\*, heuristics | `search.astar`, `make_cost_fn` | Manhattan heuristic with admissibility/consistency argument; `steps` vs `survival` cost models; tests show A\*(steps) matches BFS length and expands no more nodes. |
| Heuristic reasoning / utility-based choice | `evolve/policy.py` | Six normalised features combined into an action utility; argmax with documented tie-breaking. |
| Knowledge representation & logic | `evolve/knowledge.py` | Ground atoms `At(agent, p)`, `Hazard(p)`, `Resource(p)`, `Wall(p)`, `Goal(p)`, `Energy(e)`, `Health(h)`; forward rules R1–R3 derive `Unsafe(p)`; `explain_action` gives a logical justification. Deliberately not a general theorem prover. |
| Logical safety rules / constraints | `knowledge.safe_actions` + `Agent.candidate_actions` | Hard constraints applied to every policy before learned preferences. |
| Genetic algorithms / evolutionary computation | `evolve/ga.py` | Representation (real vector), initialisation, fitness, tournament selection, uniform/one-point/arithmetic crossover, bounded Gaussian mutation, elitism, generational replacement, stopping criteria, diversity. All from scratch, unit-tested operator by operator. |
| Learning & evaluation methodology | `evolve/evaluation.py`, `evolve/experiments.py` | Train/validation/test splits with disjoint seeds, no tuning on test, 10 independent seeds, ablations, random-search control, generalisation and robustness studies. |
| Statistics for empirical AI | `evolve/stats.py` | Bootstrap CIs, paired bootstrap, paired effect size, sign test; assumptions documented. |
| Reward design / specification gaming | `evolve/fitness.py` | One-shot resources and "useful energy" prevent reward farming; the success-dominance property is tested; lexicographic alternative. |
| Ethics of autonomous agents | README §12, `docs/REPORT_TEMPLATE.md` §7 | Safety constraints outside the objective, honest reporting, limits of toy-world conclusions. |
| Software engineering for AI | whole repo | Separation of simulation / AI / GUI, type hints, docstrings, meaningful exceptions, seeded RNGs, 75 tests including headless GUI. |
