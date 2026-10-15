import dataclasses
import json

import numpy as np
import pytest

from evolve.baselines import make_baseline
from evolve.config import ExperimentConfig, FitnessConfig, GAConfig
from evolve.evaluation import (EpisodeResult, Scenario, evaluate_policy, make_evaluator, make_scenario_sets,
                               run_episode, summarize_episodes)
from evolve.experiments import (experiment_A, experiment_B, experiment_C, experiment_D, experiment_E, experiment_F,
                                quick_config, run_all, train_one)
from evolve.persistence import (PersistenceError, RunDir, load_chromosome, read_csv, read_json, save_chromosome,
                                write_csv, write_json)
from evolve.policy import EvolvedPolicy
from evolve.stats import bootstrap_ci, paired_comparison, per_scenario_means, sign_test_p, summarize
from tests.test_environment import small_config


def tiny_cfg() -> ExperimentConfig:
    return ExperimentConfig(name="tiny", env=small_config(), n_train=2, n_val=2, n_test=3, n_ga_seeds=2,
                            ga=GAConfig(population_size=6, generations=3, elitism=1, tournament_size=2, seed=0))


# -------------------------------------------------------------- evaluation
def test_scenario_splits_are_disjoint_and_deterministic():
    cfg = ExperimentConfig(n_train=3, n_val=3, n_test=3)
    sets = make_scenario_sets(cfg)
    seeds = [s.seed for k in ("train", "val", "test") for s in sets[k]]
    assert len(set(seeds)) == 9
    assert sets["train"][0].id == "train:1042"
    m1, m2 = sets["test"][0].map, make_scenario_sets(cfg)["test"][0].map
    assert np.array_equal(m1.grid, m2.grid)


def test_run_episode_records_metrics_and_handles_errors():
    cfg = tiny_cfg()
    sc = make_scenario_sets(cfg)["train"][0]
    r = run_episode(sc, make_baseline("fixed_rule"), cfg.fitness, record_trajectory=True)
    assert isinstance(r, EpisodeResult) and r.steps == len(r.trajectory) - 1
    assert r.error is None and set(r.components) == {"S", "e", "r", "p", "d", "alive"}
    row = r.to_row()
    assert "c_S" in row and row["policy"] == "fixed_rule"

    class Broken(EvolvedPolicy):
        def choose(self, world, state, legal):
            raise RuntimeError("boom")

    r = run_episode(sc, Broken(np.ones(6)), cfg.fitness)
    assert r.error and "boom" in r.error and not r.success and r.outcome == "error"


def test_evaluate_policy_and_evaluator_are_deterministic():
    cfg = tiny_cfg()
    sets = make_scenario_sets(cfg)
    res, agg = evaluate_policy(make_baseline("random", seed=3), sets["test"], cfg.fitness)
    res2, agg2 = evaluate_policy(make_baseline("random", seed=3), sets["test"], cfg.fitness)
    assert [r.steps for r in res] == [r.steps for r in res2] and agg.value == agg2.value
    ev = make_evaluator(sets["train"], cfg.policy, cfg.fitness)
    c = np.array([0.9, 0.3, 0.5, 0.1, 0.4, 0.2])
    assert ev(c).value == ev(c).value
    s = summarize_episodes(res)
    assert s["n"] == 3 and 0 <= s["success_rate"] <= 1


# ------------------------------------------------------------------- stats
def test_summary_and_bootstrap():
    s = summarize([1, 2, 3, 4, 5], seed=1)
    assert s.mean == 3 and s.median == 3 and s.n == 5 and s.ci95_low <= 3 <= s.ci95_high
    assert s.std == pytest.approx(np.std([1, 2, 3, 4, 5], ddof=1))
    assert bootstrap_ci([7.0]) == (7.0, 7.0)
    assert np.isnan(summarize([]).mean)


def test_sign_test_and_paired_comparison():
    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(5, 5) == 1.0
    assert sign_test_p(10, 0) == pytest.approx(2 / 1024)
    a = [10, 12, 11, 13, 12, 14]
    b = [8, 9, 10, 10, 9, 10]
    c = paired_comparison(a, b, "a", "b", seed=0)
    assert c.wins == 6 and c.losses == 0 and c.ties == 0 and c.mean_diff == pytest.approx(16 / 6)
    assert c.ci95_low > 0 and c.significant and c.cohen_d > 0
    same = paired_comparison(a, a)
    assert same.ties == 6 and not same.significant and same.cohen_d == 0.0
    with pytest.raises(ValueError):
        paired_comparison([1, 2], [1])


def test_per_scenario_means():
    rows = [{"scenario_id": "x", "fitness": 1}, {"scenario_id": "x", "fitness": 3}, {"scenario_id": "y", "fitness": 5}]
    assert per_scenario_means(rows, "fitness") == {"x": 2.0, "y": 5.0}


# ------------------------------------------------------------- persistence
def test_csv_json_roundtrip(tmp_path):
    rows = [{"a": 1, "b": np.float64(2.5), "c": [1, 2]}, {"a": 2, "d": True}]
    p = write_csv(rows, tmp_path / "t.csv")
    back = read_csv(p)
    assert back[0]["a"] == "1" and back[0]["c"] == "[1, 2]" and back[1]["d"] == "1" and back[1]["b"] == ""
    write_json({"x": np.arange(3), "y": np.float32(1.5)}, tmp_path / "t.json")
    assert read_json(tmp_path / "t.json") == {"x": [0, 1, 2], "y": 1.5}
    save_chromosome(np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), tmp_path / "c.json", {"note": "test"})
    assert np.allclose(load_chromosome(tmp_path / "c.json"), [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    write_json({"nope": 1}, tmp_path / "bad.json")
    with pytest.raises(PersistenceError):
        load_chromosome(tmp_path / "bad.json")
    with pytest.raises(PersistenceError):
        read_json(tmp_path / "missing.json")


def test_run_dir_manifest(tmp_path):
    rd = RunDir(tmp_path, "exp", "run1")
    rd.write_manifest({"k": 1}, {"extra": 2})
    m = read_json(rd.file("manifest.json"))
    assert m["experiment"] == "exp" and m["config"] == {"k": 1} and m["extra"] == 2 and "python" in m


def test_experiment_config_roundtrip(tmp_path):
    cfg = tiny_cfg()
    cfg.save(tmp_path / "cfg.json")
    back = ExperimentConfig.load(tmp_path / "cfg.json")
    assert back.to_dict() == cfg.to_dict() and back.train_seeds == cfg.train_seeds


# ------------------------------------------------------------- integration
def test_end_to_end_short_evolution_is_reproducible():
    cfg = tiny_cfg()
    sets = make_scenario_sets(cfg)
    r1 = train_one(cfg, 5, sets["train"]).result
    r2 = train_one(cfg, 5, sets["train"]).result
    assert np.array_equal(r1.best_chromosome, r2.best_chromosome)
    assert [h.best_fitness for h in r1.history] == [h.best_fitness for h in r2.history]
    assert len(r1.history) == 3 and r1.final_population.shape == (6, 6)
    assert r1.best_fitness.n_episodes == 2


def test_experiments_A_to_F_run_and_export(tmp_path):
    cfg = tiny_cfg()
    rd = RunDir(tmp_path, cfg.name, "r")
    a = experiment_A(cfg, rd, runs=None)
    runs = a.pop("_runs")
    assert set(a["policies"]) == {"ga", "random", "fixed_rule", "astar_steps", "astar_survival"}
    assert a["policies"]["ga"]["n_episodes"] == 2 * 3
    assert (rd.path / "A_test_episodes.csv").exists() and (rd.path / "A_best_chromosome.json").exists()
    assert len(read_csv(rd.path / "A_test_episodes.csv")) == 6 + 4 * 3
    b = experiment_B(cfg, rd, seeds=[0])
    assert set(b["variants"]) == {"full", "no_crossover", "no_mutation", "no_elitism"}
    c = experiment_C(cfg, rd, seeds=[0, 1], runs=runs)
    assert c["budget"] == 18 and "random_search" in c["policies"]
    d = experiment_D(cfg, rd, runs)
    assert "ga@train" in d["policies"] and "ga@test" in d["policies"] and "ga@easy" in d["policies"]
    e = experiment_E(cfg, rd, runs)
    assert set(e["conditions"]) == {"scarcity", "more_hazards", "low_start_energy", "new_layouts"}
    f = experiment_F(cfg, rd, seeds=[0], grid={"mutation_prob": [0.1, 0.5]})
    assert len(f["settings"]) == 2
    for name in ("A_summary.json", "B_summary.json", "C_summary.json", "D_summary.json", "E_summary.json", "F_summary.json"):
        json.loads((rd.path / name).read_text())


def test_run_all_quick(tmp_path):
    cfg = quick_config(tiny_cfg())
    out = run_all(cfg, root=str(tmp_path), run_name="q", which=("A", "D"))
    assert "A" in out and "D" in out and (tmp_path / cfg.name / "q" / "manifest.json").exists()
