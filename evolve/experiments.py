"""Experiments A-F.

Each ``experiment_*`` function takes an :class:`ExperimentConfig`, a
:class:`RunDir` and a progress callback, runs *real* simulations, writes
CSV/JSON files and returns a summary dictionary.  Nothing in this module
contains pre-computed numbers.

Methodology
-----------
* The GA is trained on the training scenarios only.  Validation scenarios
  are used for ablations and hyper-parameter sensitivity (B, F).  Held-out
  test scenarios are used only for the final comparisons (A, D, E) and are
  never used to select anything.
* Every policy is run on the identical scenario objects, so comparisons
  are paired by scenario.  For the GA, the per-scenario score is the mean
  over the independent GA seeds; this is compared with each baseline's
  score on the same scenario with a paired bootstrap CI, paired Cohen's d
  and an exact sign test (see :mod:`evolve.stats`).
"""
from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .baselines import BASELINE_NAMES, make_baseline
from .config import EnvConfig, ExperimentConfig, GAConfig, env_config_for_difficulty
from .evaluation import (EpisodeResult, Scenario, evaluate_policy, make_evaluator, make_scenario_sets,
                         make_scenarios, summarize_episodes)
from .ga import GAResult, GeneticAlgorithm, random_search
from .persistence import RunDir, save_chromosome
from .policy import GENE_NAMES, N_GENES, EvolvedPolicy
from .stats import PairedComparison, paired_comparison, per_scenario_means, summarize

Progress = Callable[[str], None]


def _noop(_: str) -> None:
    pass


# ------------------------------------------------------------------ helpers
@dataclass
class TrainedRun:
    ga_seed: int
    variant: str
    result: GAResult

    @property
    def chromosome(self) -> np.ndarray:
        return self.result.best_chromosome


def train_one(cfg: ExperimentConfig, ga_seed: int, train: Sequence[Scenario], variant: str = "full",
              ga_overrides: Optional[Dict[str, Any]] = None, callback=None, stop_event=None) -> TrainedRun:
    ga_cfg = dataclasses.replace(cfg.ga, seed=ga_seed, **(ga_overrides or {}))
    evaluate = make_evaluator(train, cfg.policy, cfg.fitness)
    flags = {
        "no_crossover": dict(disable_crossover=True),
        "no_mutation": dict(disable_mutation=True),
        "no_elitism": dict(disable_elitism=True),
    }.get(variant, {})
    ga = GeneticAlgorithm(ga_cfg, evaluate, N_GENES, cfg.policy.gene_low, cfg.policy.gene_high, **flags)
    return TrainedRun(ga_seed=ga_seed, variant=variant, result=ga.run(callback=callback, stop_event=stop_event))


def train_seeds(cfg: ExperimentConfig, train: Sequence[Scenario], seeds: Sequence[int], variant: str = "full",
                ga_overrides: Optional[Dict[str, Any]] = None, progress: Progress = _noop) -> List[TrainedRun]:
    runs = []
    for s in seeds:
        t0 = time.perf_counter()
        runs.append(train_one(cfg, s, train, variant, ga_overrides))
        r = runs[-1].result
        progress(f"  GA[{variant}] seed={s}: best train fitness {r.best_fitness.value:.1f} "
                 f"(success {r.best_fitness.success_rate:.2f}) in {time.perf_counter() - t0:.1f}s, "
                 f"{len(r.history)} gens, stop={r.stop_reason}")
    return runs


def episodes_for_chromosomes(runs: Sequence[TrainedRun], scenarios: Sequence[Scenario], cfg: ExperimentConfig,
                             policy_label: str = "ga") -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for run in runs:
        pol = EvolvedPolicy(run.chromosome, cfg.policy)
        pol.name = policy_label
        results, _ = evaluate_policy(pol, scenarios, cfg.fitness, cfg.policy.use_safety_rules)
        for r in results:
            row = r.to_row()
            row["ga_seed"] = run.ga_seed
            row["variant"] = run.variant
            rows.append(row)
    return rows


def baseline_episodes(scenarios: Sequence[Scenario], cfg: ExperimentConfig, names: Sequence[str] = BASELINE_NAMES,
                      random_seed: int = 0) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for name in names:
        pol = make_baseline(name, seed=random_seed)
        results, _ = evaluate_policy(pol, scenarios, cfg.fitness, cfg.policy.use_safety_rules)
        for r in results:
            row = r.to_row()
            row["ga_seed"] = ""
            row["variant"] = name
            rows.append(row)
    return rows


def policy_table(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Per-policy summary statistics with bootstrap CIs over per-scenario means."""
    out: Dict[str, Dict[str, Any]] = {}
    for name in sorted({str(r["policy"]) for r in rows}):
        sub = [r for r in rows if r["policy"] == name]
        fit = per_scenario_means(sub, "fitness")
        succ = per_scenario_means(sub, "success")
        out[name] = {
            "n_episodes": len(sub),
            "n_scenarios": len(fit),
            "fitness": summarize(list(fit.values())).to_dict(),
            "success_rate": summarize(list(succ.values())).to_dict(),
            "mean_steps": float(np.mean([float(r["steps"]) for r in sub])),
            "mean_remaining_energy": float(np.mean([float(r["remaining_energy"]) for r in sub])),
            "mean_damage": float(np.mean([float(r["damage_taken"]) for r in sub])),
            "mean_resource_fraction": float(np.mean([float(r["c_r"]) for r in sub])),
            "mean_runtime_s": float(np.mean([float(r["runtime_s"]) for r in sub])),
            "failures": int(sum(1 for r in sub if r.get("error"))),
            "components": {k: float(np.mean([float(r[f"c_{k}"]) for r in sub])) for k in ("S", "e", "r", "p", "d")},
        }
    return out


def paired_vs(rows: Sequence[Dict[str, Any]], a: str, b: str, metric: str = "fitness") -> PairedComparison:
    ma = per_scenario_means([r for r in rows if r["policy"] == a], metric)
    mb = per_scenario_means([r for r in rows if r["policy"] == b], metric)
    keys = sorted(set(ma) & set(mb))
    return paired_comparison([ma[k] for k in keys], [mb[k] for k in keys], a, b)


def generation_rows(runs: Sequence[TrainedRun]) -> List[Dict[str, Any]]:
    rows = []
    for run in runs:
        for h in run.result.history:
            d = h.to_dict()
            d["ga_seed"] = run.ga_seed
            d["variant"] = run.variant
            rows.append(d)
    return rows


def chromosome_rows(runs: Sequence[TrainedRun]) -> List[Dict[str, Any]]:
    rows = []
    for run in runs:
        d = {"ga_seed": run.ga_seed, "variant": run.variant, "train_fitness": run.result.best_fitness.value,
             "train_success": run.result.best_fitness.success_rate, "evaluations": run.result.evaluations,
             "runtime_s": run.result.runtime_s, "stop_reason": run.result.stop_reason}
        d.update({g: float(v) for g, v in zip(GENE_NAMES, run.chromosome)})
        rows.append(d)
    return rows


# ---------------------------------------------------------- experiment A
def experiment_A(cfg: ExperimentConfig, run_dir: RunDir, progress: Progress = _noop,
                 runs: Optional[List[TrainedRun]] = None) -> Dict[str, Any]:
    """GA versus random, fixed-rule and A* baselines on held-out test maps."""
    sets = make_scenario_sets(cfg)
    progress(f"[A] training {cfg.n_ga_seeds} GA seeds on {cfg.n_train} training maps")
    if runs is None:
        runs = train_seeds(cfg, sets["train"], cfg.ga_seeds, progress=progress)
    progress(f"[A] evaluating on {cfg.n_test} held-out test maps")
    rows = episodes_for_chromosomes(runs, sets["test"], cfg) + baseline_episodes(sets["test"], cfg)
    table = policy_table(rows)
    comparisons = {b: paired_vs(rows, "ga", b).to_dict() for b in BASELINE_NAMES}
    success_cmp = {b: paired_vs(rows, "ga", b, "success").to_dict() for b in BASELINE_NAMES}
    run_dir.csv("A_test_episodes.csv", rows)
    run_dir.csv("A_generations.csv", generation_rows(runs))
    run_dir.csv("A_chromosomes.csv", chromosome_rows(runs))
    best = max(runs, key=lambda r: r.result.best_fitness.key)
    save_chromosome(best.chromosome, run_dir.file("A_best_chromosome.json"),
                    {"ga_seed": best.ga_seed, "train_fitness": best.result.best_fitness.value,
                     "selection": "best training fitness among seeds (no test data used)"})
    summary = {"policies": table, "paired_fitness_ga_vs": comparisons, "paired_success_ga_vs": success_cmp,
               "n_ga_seeds": len(runs), "n_test_scenarios": cfg.n_test}
    run_dir.json("A_summary.json", summary)
    summary["_runs"] = runs
    return summary


# ---------------------------------------------------------- experiment B
ABLATION_VARIANTS = ("full", "no_crossover", "no_mutation", "no_elitism")


def experiment_B(cfg: ExperimentConfig, run_dir: RunDir, progress: Progress = _noop,
                 seeds: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Ablation: remove crossover, mutation or elitism; compare on validation maps."""
    sets = make_scenario_sets(cfg)
    seeds = list(seeds if seeds is not None else cfg.ga_seeds)
    all_rows: List[Dict[str, Any]] = []
    gen_rows: List[Dict[str, Any]] = []
    for variant in ABLATION_VARIANTS:
        progress(f"[B] variant {variant}")
        runs = train_seeds(cfg, sets["train"], seeds, variant=variant, progress=progress)
        rows = episodes_for_chromosomes(runs, sets["val"], cfg, policy_label=variant)
        all_rows += rows
        gen_rows += generation_rows(runs)
    table = policy_table(all_rows)
    cmp = {v: paired_vs(all_rows, "full", v).to_dict() for v in ABLATION_VARIANTS if v != "full"}
    run_dir.csv("B_val_episodes.csv", all_rows)
    run_dir.csv("B_generations.csv", gen_rows)
    summary = {"variants": table, "paired_full_vs": cmp, "n_seeds": len(seeds), "split": "val"}
    run_dir.json("B_summary.json", summary)
    return summary


# ---------------------------------------------------------- experiment C
def experiment_C(cfg: ExperimentConfig, run_dir: RunDir, progress: Progress = _noop,
                 seeds: Optional[Sequence[int]] = None, runs: Optional[List[TrainedRun]] = None) -> Dict[str, Any]:
    """GA versus random search under the same evaluation budget."""
    sets = make_scenario_sets(cfg)
    seeds = list(seeds if seeds is not None else cfg.ga_seeds)
    if runs is None:
        runs = train_seeds(cfg, sets["train"], seeds, progress=progress)
    budget = cfg.ga.population_size * cfg.ga.generations
    evaluate = make_evaluator(sets["train"], cfg.policy, cfg.fitness)
    rs_runs: List[TrainedRun] = []
    for s in seeds:
        progress(f"[C] random search seed={s}, budget={budget} evaluations")
        res = random_search(evaluate, budget, N_GENES, cfg.policy.gene_low, cfg.policy.gene_high, seed=s)
        rs_runs.append(TrainedRun(ga_seed=s, variant="random_search", result=res))
    rows = (episodes_for_chromosomes(runs, sets["val"], cfg, "ga")
            + episodes_for_chromosomes(rs_runs, sets["val"], cfg, "random_search"))
    table = policy_table(rows)
    cmp = paired_vs(rows, "ga", "random_search").to_dict()
    curve = []
    for run, rs in zip(runs, rs_runs):
        ga_best = [h.best_fitness for h in run.result.history]
        ga_evals = [h.evaluations for h in run.result.history]
        rs_best = [h.best_fitness for h in rs.result.history]
        curve.append({"seed": run.ga_seed, "ga_evaluations": ga_evals, "ga_best": ga_best, "rs_best": rs_best})
    run_dir.csv("C_val_episodes.csv", rows)
    run_dir.json("C_curves.json", curve)
    summary = {"policies": table, "paired_ga_vs_random_search": cmp, "budget": budget, "split": "val",
               "train_best": {"ga": summarize([r.result.best_fitness.value for r in runs]).to_dict(),
                              "random_search": summarize([r.result.best_fitness.value for r in rs_runs]).to_dict()}}
    run_dir.json("C_summary.json", summary)
    return summary


# ---------------------------------------------------------- experiment D
def experiment_D(cfg: ExperimentConfig, run_dir: RunDir, runs: Sequence[TrainedRun],
                 progress: Progress = _noop) -> Dict[str, Any]:
    """Generalisation: trained policies on train, val, test and unseen difficulties."""
    sets = make_scenario_sets(cfg)
    rows: List[Dict[str, Any]] = []
    for split in ("train", "val", "test"):
        progress(f"[D] {split}")
        for r in episodes_for_chromosomes(runs, sets[split], cfg, f"ga@{split}"):
            r["split"] = split
            rows.append(r)
    for diff in ("easy", "hard"):
        if diff == cfg.difficulty:
            continue
        env = env_config_for_difficulty(diff)
        scen = make_scenarios(cfg.test_seeds, env, f"test_{diff}")
        progress(f"[D] unseen difficulty {diff}")
        for r in episodes_for_chromosomes(runs, scen, cfg, f"ga@{diff}"):
            r["split"] = f"test_{diff}"
            rows.append(r)
        for r in baseline_episodes(scen, cfg):
            r["policy"] = f"{r['policy']}@{diff}"
            r["split"] = f"test_{diff}"
            rows.append(r)
    table = policy_table(rows)
    run_dir.csv("D_episodes.csv", rows)
    gap = {}
    if "ga@train" in table and "ga@test" in table:
        gap = {"train_minus_test_fitness": table["ga@train"]["fitness"]["mean"] - table["ga@test"]["fitness"]["mean"],
               "train_minus_test_success": table["ga@train"]["success_rate"]["mean"] - table["ga@test"]["success_rate"]["mean"]}
    summary = {"policies": table, "generalisation_gap": gap}
    run_dir.json("D_summary.json", summary)
    return summary


# ---------------------------------------------------------- experiment E
def robustness_variants(env: EnvConfig) -> Dict[str, EnvConfig]:
    return {
        "scarcity": dataclasses.replace(env, n_energy=max(1, env.n_energy // 2)),
        "more_hazards": dataclasses.replace(env, hazard_density=min(0.9, env.hazard_density * 2)),
        "low_start_energy": dataclasses.replace(env, start_energy=max(1, int(env.start_energy * 0.7))),
        "new_layouts": dataclasses.replace(env, wall_density=min(0.9, env.wall_density + 0.06)),
    }


def experiment_E(cfg: ExperimentConfig, run_dir: RunDir, runs: Sequence[TrainedRun],
                 progress: Progress = _noop) -> Dict[str, Any]:
    """Robustness of trained policies (no retraining) under perturbed rules."""
    rows: List[Dict[str, Any]] = []
    for name, env in robustness_variants(cfg.env).items():
        # new_layouts also uses different map seeds so the layouts are truly unseen
        seeds = [s + 500 for s in cfg.test_seeds] if name == "new_layouts" else cfg.test_seeds
        scen = make_scenarios(seeds, env, f"test_{name}")
        progress(f"[E] {name}")
        for r in episodes_for_chromosomes(runs, scen, cfg, "ga"):
            r["condition"] = name
            rows.append(r)
        for r in baseline_episodes(scen, cfg):
            r["condition"] = name
            rows.append(r)
    summary: Dict[str, Any] = {"conditions": {}}
    for name in robustness_variants(cfg.env):
        sub = [r for r in rows if r["condition"] == name]
        summary["conditions"][name] = {
            "policies": policy_table(sub),
            "paired_fitness_ga_vs": {b: paired_vs(sub, "ga", b).to_dict() for b in BASELINE_NAMES},
            "env": robustness_variants(cfg.env)[name].to_dict(),
        }
    run_dir.csv("E_episodes.csv", rows)
    run_dir.json("E_summary.json", summary)
    return summary


# ---------------------------------------------------------- experiment F
def experiment_F(cfg: ExperimentConfig, run_dir: RunDir, progress: Progress = _noop,
                 seeds: Optional[Sequence[int]] = None, grid: Optional[Dict[str, List[Any]]] = None) -> Dict[str, Any]:
    """Hyper-parameter sensitivity (population, mutation, tournament) on validation maps."""
    sets = make_scenario_sets(cfg)
    seeds = list(seeds if seeds is not None else cfg.ga_seeds)
    base = cfg.ga
    grid = grid or {
        "population_size": sorted({max(4, base.population_size // 2), base.population_size, base.population_size * 2}),
        "mutation_prob": sorted({0.05, base.mutation_prob, min(1.0, base.mutation_prob * 2.5)}),
        "tournament_size": sorted({2, base.tournament_size, min(base.population_size, base.tournament_size * 2)}),
    }
    rows: List[Dict[str, Any]] = []
    settings_summary: List[Dict[str, Any]] = []
    for param, values in grid.items():
        for v in values:
            overrides: Dict[str, Any] = {param: v}
            if param == "population_size":
                # keep the evaluation budget constant: more individuals, fewer generations
                overrides["generations"] = max(1, base.population_size * base.generations // int(v))
                overrides["elitism"] = min(base.elitism, int(v) - 1)
                overrides["tournament_size"] = min(base.tournament_size, int(v))
            label = f"{param}={v}"
            progress(f"[F] {label}")
            runs = train_seeds(cfg, sets["train"], seeds, variant=label, ga_overrides=overrides, progress=progress)
            for r in episodes_for_chromosomes(runs, sets["val"], cfg, label):
                r["param"], r["value"] = param, v
                rows.append(r)
            settings_summary.append({"param": param, "value": v, **overrides,
                                     "val_fitness": summarize(list(per_scenario_means([r for r in rows if r["policy"] == label], "fitness").values())).to_dict(),
                                     "train_best": summarize([ru.result.best_fitness.value for ru in runs]).to_dict(),
                                     "final_diversity": float(np.mean([ru.result.history[-1].diversity for ru in runs]))})
    run_dir.csv("F_val_episodes.csv", rows)
    summary = {"settings": settings_summary, "policies": policy_table(rows), "split": "val"}
    run_dir.json("F_summary.json", summary)
    return summary


# ------------------------------------------------------------------ driver
def quick_config(cfg: ExperimentConfig) -> ExperimentConfig:
    """Shrink a configuration for smoke runs (clearly *not* final numbers)."""
    return dataclasses.replace(
        cfg, name=cfg.name + "_quick", n_train=3, n_val=3, n_test=4, n_ga_seeds=2,
        ga=dataclasses.replace(cfg.ga, population_size=8, generations=4, elitism=1, tournament_size=2))


def run_all(cfg: ExperimentConfig, root: str = "results", run_name: Optional[str] = None,
            which: Sequence[str] = ("A", "B", "C", "D", "E", "F"), progress: Progress = _noop,
            tuning_seeds: Optional[int] = None) -> Dict[str, Any]:
    """Run the selected experiments.  ``tuning_seeds`` limits the number of GA
    seeds used by the expensive tuning-type experiments B and F (the final
    evaluation A/D/E always uses all ``cfg.n_ga_seeds``)."""
    run_dir = RunDir(root, cfg.name, run_name)
    tune = cfg.ga_seeds[:tuning_seeds] if tuning_seeds else cfg.ga_seeds
    cfg.save(run_dir.file("config.json"))
    t0 = time.perf_counter()
    out: Dict[str, Any] = {}
    runs: Optional[List[TrainedRun]] = None
    needs_runs = {"A", "D", "E"} & set(which)
    if needs_runs or "C" in which:
        sets = make_scenario_sets(cfg)
        progress(f"training {cfg.n_ga_seeds} GA seeds (shared by A/C/D/E)")
        runs = train_seeds(cfg, sets["train"], cfg.ga_seeds, progress=progress)
    if "A" in which:
        out["A"] = experiment_A(cfg, run_dir, progress, runs=runs)
        out["A"].pop("_runs", None)
    if "B" in which:
        out["B"] = experiment_B(cfg, run_dir, progress, seeds=tune)
    if "C" in which:
        out["C"] = experiment_C(cfg, run_dir, progress, runs=runs)
    if "D" in which:
        out["D"] = experiment_D(cfg, run_dir, runs or [], progress)
    if "E" in which:
        out["E"] = experiment_E(cfg, run_dir, runs or [], progress)
    if "F" in which:
        out["F"] = experiment_F(cfg, run_dir, progress, seeds=tune)
    run_dir.write_manifest(cfg.to_dict(), {"experiments": list(which), "total_runtime_s": time.perf_counter() - t0,
                                           "ga_seeds": cfg.ga_seeds, "tuning_seeds": list(tune), "train_seeds": cfg.train_seeds,
                                           "val_seeds": cfg.val_seeds, "test_seeds": cfg.test_seeds})
    out["run_dir"] = str(run_dir.path)
    return out
