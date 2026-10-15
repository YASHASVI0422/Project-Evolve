import numpy as np
import pytest

from evolve.config import ConfigError, EnvConfig, env_config_for_difficulty
from evolve.environment import (Action, Cell, EpisodeFinishedError, GridMap, GridWorld, IllegalActionError,
                                MapGenerationError, bfs_distances, generate_map, is_reachable, manhattan)


def small_config(**kw) -> EnvConfig:
    base = dict(width=8, height=8, wall_density=0.15, hazard_density=0.1, rough_density=0.1, n_energy=3,
                max_energy=30, start_energy=20, max_health=3, min_goal_distance=4)
    base.update(kw)
    return EnvConfig(**base)


def hand_map() -> GridMap:
    """A fixed 5x5 map used to test the rules precisely.

    S . E . .
    # # . # .
    . . H . .
    . # R # .
    . . . . G
    """
    grid = np.zeros((5, 5), dtype=np.int8)
    grid[0, 2] = Cell.ENERGY
    grid[1, 0] = grid[1, 1] = grid[1, 3] = Cell.WALL
    grid[2, 2] = Cell.HAZARD
    grid[3, 1] = grid[3, 3] = Cell.WALL
    grid[3, 2] = Cell.ROUGH
    return GridMap(grid=grid, start=(0, 0), goal=(4, 4), seed=0)


def hand_world(**kw) -> GridWorld:
    cfg = EnvConfig(width=5, height=5, max_energy=20, start_energy=10, max_health=2, energy_value=15,
                    hazard_damage=1, rough_cost=2, max_steps=12, min_goal_distance=1, **kw)
    return GridWorld.from_map(cfg, hand_map())


# ------------------------------------------------------------------ config
def test_config_validation():
    with pytest.raises(ConfigError):
        EnvConfig(width=2)
    with pytest.raises(ConfigError):
        EnvConfig(start_energy=100, max_energy=50)
    with pytest.raises(ConfigError):
        env_config_for_difficulty("impossible")
    assert env_config_for_difficulty("hard").width == 20
    assert EnvConfig(width=10, height=10, step_budget_factor=2).step_budget == 40
    assert EnvConfig(max_steps=7).step_budget == 7


# ------------------------------------------------------------- generation
def test_generation_is_deterministic():
    cfg = small_config()
    a, b = generate_map(cfg, 7), generate_map(cfg, 7)
    assert np.array_equal(a.grid, b.grid) and a.start == b.start and a.goal == b.goal
    c = generate_map(cfg, 8)
    assert not np.array_equal(a.grid, c.grid) or a.start != c.start


def test_generated_maps_are_reachable_and_well_formed():
    cfg = small_config()
    for seed in range(30):
        m = generate_map(cfg, seed)
        assert is_reachable(m)
        assert m.cell(m.start) == Cell.EMPTY and m.cell(m.goal) == Cell.EMPTY
        assert manhattan(m.start, m.goal) >= cfg.min_goal_distance
        assert m.n_energy() == cfg.n_energy
        assert not m.grid.flags.writeable


def test_generation_failure_raises():
    cfg = small_config(wall_density=0.95)
    with pytest.raises(MapGenerationError):
        generate_map(cfg, 1, max_attempts=5)


def test_bfs_distances():
    m = hand_map()
    d = bfs_distances(m, m.start)
    assert d[0, 0] == 0 and d[0, 1] == 1 and d[1, 0] == -1  # wall
    assert d[m.goal] == 8


# ----------------------------------------------------------- transitions
def test_legal_actions_exclude_walls_and_border():
    w = hand_world()
    assert w.legal_actions() == [Action.RIGHT]  # UP/LEFT off-grid, DOWN wall
    with pytest.raises(IllegalActionError):
        w.step(Action.DOWN)
    with pytest.raises(IllegalActionError):
        w.step(Action.UP)
    assert w.steps == 0 and w.position == (0, 0)


def test_energy_pickup_is_clipped_consumed_and_tracked():
    w = hand_world()
    w.step(Action.RIGHT)  # (0,1): cost 1 -> 9
    assert w.energy == 9
    res = w.step(Action.RIGHT)  # (0,2) energy cell: 9-1=8, +15 clipped to 20 -> useful 12
    assert w.energy == 20 and res.energy_gained == 15 and res.useful_energy_gained == 12
    assert w.cell((0, 2)) == Cell.EMPTY
    assert w.stats.resources_collected == 1 and w.stats.useful_energy_collected == 12
    # going back and forth yields nothing more (no farming)
    w.step(Action.LEFT)
    w.step(Action.RIGHT)
    assert w.stats.resources_collected == 1 and w.energy == 18


def test_hazard_damage_and_rough_cost():
    w = hand_world()
    for a in (Action.RIGHT, Action.RIGHT, Action.DOWN):  # to (1,2)
        w.step(a)
    res = w.step(Action.DOWN)  # (2,2) hazard
    assert res.damage == 1 and w.health == 1 and w.stats.damage_taken == 1
    e = w.energy
    w.step(Action.DOWN)  # (3,2) rough
    assert w.energy == e - 2


def test_success_outcome_and_episode_finished():
    w = hand_world()
    path = [Action.RIGHT, Action.RIGHT, Action.DOWN, Action.DOWN, Action.DOWN, Action.DOWN,
            Action.RIGHT, Action.RIGHT]
    for a in path[:-1]:
        r = w.step(a)
        assert not r.done
    r = w.step(path[-1])
    assert r.done and r.outcome == "success" and w.success
    with pytest.raises(EpisodeFinishedError):
        w.step(Action.LEFT)


def test_success_takes_precedence_over_depletion():
    w = hand_world()
    w.energy = 1
    w.position = (4, 3)
    r = w.step(Action.RIGHT)
    assert r.outcome == "success" and w.energy == 0


def test_dead_outcome():
    w = hand_world()
    w.health = 1
    w.position = (1, 2)
    r = w.step(Action.DOWN)
    assert r.outcome == "dead"


def test_energy_depleted_outcome():
    w = hand_world()
    w.energy = 1
    r = w.step(Action.RIGHT)
    assert r.outcome == "energy_depleted" and w.done


def test_timeout_outcome():
    w = hand_world()
    w.max_steps = 2
    w.step(Action.RIGHT)
    r = w.step(Action.LEFT)
    assert r.outcome == "timeout"


def test_reset_restores_initial_state():
    w = hand_world()
    w.step(Action.RIGHT)
    w.step(Action.RIGHT)
    w.reset()
    assert w.position == (0, 0) and w.energy == 10 and w.health == 2 and w.steps == 0
    assert w.cell((0, 2)) == Cell.ENERGY and w.visit_counts == {(0, 0): 1}


def test_visit_counts_and_revisits():
    w = hand_world()
    w.step(Action.RIGHT)
    w.step(Action.LEFT)
    assert w.visit_counts[(0, 0)] == 2 and w.stats.revisits == 1
