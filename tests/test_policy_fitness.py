import numpy as np
import pytest

from evolve.agent import Agent, build_state
from evolve.config import FitnessConfig, PolicyConfig
from evolve.environment import Action, GridWorld
from evolve.fitness import (AggregateFitness, FitnessResult, aggregate_fitness, components_from_world,
                            compute_fitness, lexicographic_key, weighted_value)
from evolve.policy import (FEATURE_SIGNS, GENE_NAMES, N_GENES, ChromosomeError, EvolvedPolicy, compute_features,
                           score_features, validate_chromosome)
from tests.test_environment import hand_world, small_config


# ------------------------------------------------------------------ policy
def test_chromosome_validation():
    cfg = PolicyConfig()
    validate_chromosome(np.zeros(N_GENES), cfg)
    with pytest.raises(ChromosomeError):
        validate_chromosome(np.zeros(5), cfg)
    with pytest.raises(ChromosomeError):
        validate_chromosome(np.ones(N_GENES) * 2, cfg)
    with pytest.raises(ChromosomeError):
        validate_chromosome(np.array([np.nan] + [0] * 5), cfg)
    assert len(GENE_NAMES) == N_GENES == 6


def test_feature_ranges_and_signs():
    cfg = PolicyConfig()
    w = GridWorld(small_config(), 5)
    for _ in range(40):
        if w.done:
            break
        st = build_state(w)
        legal = w.legal_actions()
        for a in legal:
            f = compute_features(w, st, a, cfg).values
            assert -1.0 <= f[0] <= 1.0
            assert np.all(f[1:] >= 0.0) and np.all(f[1:] <= 1.0)
        w.step(legal[0])
    assert list(FEATURE_SIGNS) == [1, 1, -1, -1, -1, 1]


def test_cost_features_reduce_score():
    cfg = PolicyConfig()
    w = hand_world()
    w.position = (1, 2)
    st = build_state(w)
    f_down = compute_features(w, st, Action.DOWN, cfg)  # hazard
    f_up = compute_features(w, st, Action.UP, cfg)  # energy cell (0,2)
    assert f_down.values[2] == 1.0 and f_up.values[2] == 0.0
    only_haz = np.array([0, 0, 1, 0, 0, 0], dtype=float)
    assert score_features(only_haz, f_down) < score_features(only_haz, f_up)
    assert score_features(only_haz, f_down) == -1.0
    only_res = np.array([0, 1, 0, 0, 0, 0], dtype=float)
    assert score_features(only_res, f_up) > 0  # resource with need 0.5 -> 0.5


def test_goal_feature_manhattan_vs_bfs():
    w = hand_world()
    st = build_state(w)
    man = compute_features(w, st, Action.RIGHT, PolicyConfig(goal_distance_mode="manhattan")).values[0]
    assert man == 1.0
    pol = EvolvedPolicy(np.ones(6), PolicyConfig(goal_distance_mode="bfs"))
    pol.reset(w)
    bfs_f = compute_features(w, st, Action.RIGHT, pol.config, pol.goal_dist).values[0]
    assert bfs_f == 1.0


def test_revisit_and_mobility_features():
    cfg = PolicyConfig(revisit_cap=2)
    w = hand_world()
    w.step(Action.RIGHT)
    w.step(Action.LEFT)
    w.step(Action.RIGHT)
    st = build_state(w)  # at (0,1); (0,0) visited 2x
    f = compute_features(w, st, Action.LEFT, cfg).values
    assert f[4] == 1.0  # capped revisit
    assert f[5] == 0.0  # (0,0) is a dead end apart from (0,1)


def test_evolved_policy_runs_and_is_deterministic():
    cfg = small_config()
    chrom = np.array([1.0, 0.5, 0.8, 0.2, 0.6, 0.3])

    def run():
        w = GridWorld(cfg, 2)
        Agent(w, EvolvedPolicy(chrom)).run()
        return w.stats.trajectory, w.outcome

    assert run() == run()


def test_policy_never_moves_illegally():
    cfg = small_config()
    chrom = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # all ties -> enum order
    for seed in range(5):
        w = GridWorld(cfg, seed)
        Agent(w, EvolvedPolicy(chrom)).run()
        assert w.done


# ----------------------------------------------------------------- fitness
def finished_world(outcome: str, **kw) -> GridWorld:
    w = hand_world()
    for k, v in kw.items():
        setattr(w, k, v)
    w.done = True
    w.outcome = outcome
    return w


def test_fitness_components_and_normalisation():
    w = finished_world("success", energy=10)
    w.stats.steps = 6
    w.stats.useful_energy_collected = 12  # of 15 available
    w.stats.damage_taken = 1
    c = components_from_world(w)
    assert c["S"] == 1 and c["e"] == 0.5 and c["r"] == pytest.approx(0.8)
    assert c["p"] == 0.5 and c["d"] == 0.5 and c["alive"] == 1
    f = compute_fitness(w, FitnessConfig())
    assert f.value == pytest.approx(100 + 10 + 8 - 10 - 15)
    assert f.key == (1.0, 1.0, -0.5, 0.5, 0.8, -0.5)


def test_fitness_requires_finished_episode():
    with pytest.raises(ValueError):
        compute_fitness(hand_world(), FitnessConfig())


def test_no_resources_gives_r_zero_and_dead_gives_alive_zero():
    w = finished_world("dead")
    w.stats.resources_total = 0
    c = components_from_world(w)
    assert c["r"] == 0.0 and c["alive"] == 0.0


def test_success_dominates_secondary_components():
    """A successful episode with the worst secondary components still beats a
    failed episode with the best ones: no component can dominate success."""
    cfg = FitnessConfig()
    worst_success = {"S": 1, "e": 0, "r": 0, "p": 1, "d": 1, "alive": 1}
    best_fail = {"S": 0, "e": 1, "r": 1, "p": 0, "d": 0, "alive": 1}
    assert weighted_value(worst_success, cfg) > weighted_value(best_fail, cfg)
    assert lexicographic_key(worst_success) > lexicographic_key(best_fail)


def test_resource_component_cannot_be_farmed():
    """Walking repeatedly over a collected cell does not increase r."""
    w = hand_world()
    for a in (Action.RIGHT, Action.RIGHT, Action.LEFT, Action.RIGHT, Action.LEFT):
        w.step(a)
    w.done, w.outcome = True, "timeout"
    assert components_from_world(w)["r"] == pytest.approx(12 / 15)


def test_aggregate_fitness_modes():
    a = FitnessResult(100.0, {"S": 1, "e": 0.5, "r": 0, "p": 0.5, "d": 0, "alive": 1}, (1, 1, 0, 0.5, 0, -0.5))
    b = FitnessResult(0.0, {"S": 0, "e": 0.0, "r": 0, "p": 1.0, "d": 1, "alive": 0}, (0, 0, -1, 0, 0, -1))
    agg = aggregate_fitness([a, b], FitnessConfig())
    assert agg.value == 50.0 and agg.success_rate == 0.5 and agg.key == (50.0,)
    lex = aggregate_fitness([a, b], FitnessConfig(mode="lexicographic"))
    assert lex.key == (0.5, 0.5, -0.5, 0.25, 0.0, -0.75)
    assert isinstance(lex, AggregateFitness)
    with pytest.raises(ValueError):
        aggregate_fitness([], FitnessConfig())
