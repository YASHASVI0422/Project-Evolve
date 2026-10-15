import numpy as np
import pytest

from evolve.agent import Agent
from evolve.baselines import AStarPolicy, FixedRulePolicy, RandomPolicy, make_baseline
from evolve.environment import Action, Cell, GridWorld, bfs_distances, generate_map
from evolve.search import astar, bfs, make_cost_fn, plan_on_map
from tests.test_environment import hand_map, hand_world, small_config


def test_bfs_finds_shortest_path_with_stats():
    m = hand_map()
    res = bfs(m.grid, m.start, m.goal)
    assert res.found and res.stats.path_length == 8 and len(res.path) == 9
    assert res.path[0] == m.start and res.path[-1] == m.goal
    assert res.stats.nodes_expanded > 0 and res.stats.max_frontier >= 1
    # applying the actions in a world reaches the goal
    w = GridWorld.from_map(hand_world().config, m)
    w.energy = 100
    for a in res.actions:
        w.step(a)
    assert w.success


def test_bfs_unreachable():
    grid = np.zeros((3, 3), dtype=np.int8)
    grid[1, :] = Cell.WALL
    res = bfs(grid, (0, 0), (2, 2))
    assert not res.found and res.path == [] and res.stats.nodes_expanded == 3


def test_astar_steps_matches_bfs_length_on_random_maps():
    cfg = small_config()
    for seed in range(20):
        m = generate_map(cfg, seed)
        b = bfs(m.grid, m.start, m.goal)
        a = astar(m.grid, m.start, m.goal)  # unit cost
        assert a.found and a.stats.path_length == b.stats.path_length
        assert a.stats.path_length == bfs_distances(m, m.start)[m.goal]
        assert a.stats.nodes_expanded <= b.stats.nodes_expanded  # heuristic helps or equals


def test_astar_survival_avoids_hazard_when_cheaper():
    m = hand_map()
    cfg = hand_world().config
    cost = make_cost_fn(m.grid, cfg.move_cost, cfg.rough_cost, cfg.hazard_damage, "survival", hazard_weight=10)
    res = astar(m.grid, m.start, m.goal, cost, heuristic_scale=cfg.move_cost)
    assert res.found
    assert (2, 2) not in res.path  # the hazard in the middle corridor is avoided
    assert res.stats.path_cost == pytest.approx(sum(cost(p) for p in res.path[1:]))
    steps = astar(m.grid, m.start, m.goal)
    assert steps.stats.path_length <= res.stats.path_length


def test_astar_blocked_cells():
    m = hand_map()
    res = astar(m.grid, m.start, m.goal, blocked={(2, 2)})
    assert res.found and (2, 2) not in res.path


def test_plan_on_map_wrapper():
    m = hand_map()
    assert plan_on_map(m, "bfs").found and plan_on_map(m, "astar").found
    with pytest.raises(ValueError):
        plan_on_map(m, "dfs")


# ---------------------------------------------------------------- baselines
def test_random_policy_is_reproducible_and_legal():
    cfg = small_config()

    def run(seed):
        w = GridWorld(cfg, 3)
        a = Agent(w, RandomPolicy(seed))
        a.run()
        return list(w.stats.trajectory)

    assert run(1) == run(1)
    assert run(1) != run(2) or len(run(1)) < 3


def test_astar_policy_reaches_goal_with_enough_energy():
    cfg = small_config(start_energy=30, max_energy=30, max_health=10)
    for seed in range(10):
        w = GridWorld(cfg, seed)
        a = Agent(w, AStarPolicy("steps"))
        a.run()
        assert w.success, (seed, w.outcome)
        assert w.steps == bfs_distances(w.map, w.start)[w.goal]


def test_astar_policy_replans_when_pruned():
    w = hand_world()
    w.config = w.config  # health 2, hazard damage 1
    pol = AStarPolicy("steps")
    a = Agent(w, pol, use_safety_rules=True)
    w.energy = 100
    a.world.max_steps = 50
    a.run()
    assert w.done


def test_fixed_rule_policy_prefers_goal_direction_and_avoids_hazard():
    w = hand_world()
    w.position = (1, 2)
    w.energy = 20
    from evolve.agent import build_state
    scores = FixedRulePolicy().action_scores(w, build_state(w), w.legal_actions())
    assert scores[Action.DOWN] < scores[Action.UP]  # hazard below


def test_make_baseline():
    for n in ("random", "fixed_rule", "astar_steps", "astar_survival"):
        assert make_baseline(n).name == n
    with pytest.raises(ValueError):
        make_baseline("nope")
