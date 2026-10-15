from typing import List

import pytest

from evolve.agent import Agent, Policy, PolicyError, argmax_action, build_state, observe
from evolve.environment import Action, Cell, GridWorld
from evolve.knowledge import KnowledgeBase, explain_action, safe_actions
from tests.test_environment import hand_world


class FirstPolicy(Policy):
    name = "first"

    def choose(self, world, state, legal):
        return legal[0]


class BadPolicy(Policy):
    name = "bad"

    def choose(self, world, state, legal):
        return Action.UP if Action.UP not in legal else Action.DOWN


def test_argmax_tie_breaking_is_enum_order():
    assert argmax_action({Action.LEFT: 1.0, Action.DOWN: 1.0, Action.RIGHT: 1.0}) == Action.RIGHT
    assert argmax_action({Action.LEFT: 2.0, Action.UP: 1.0}) == Action.LEFT
    assert argmax_action({Action.LEFT: 1.0, Action.UP: 1.0 + 1e-12}) == Action.UP  # within eps -> tie
    with pytest.raises(PolicyError):
        argmax_action({})


def test_observation_window_marks_border_as_wall():
    w = hand_world()
    obs = observe(w, radius=1)
    assert obs.window.shape == (3, 3)
    assert obs.window[0, 0] == Cell.WALL and obs.window[1, 1] == Cell.EMPTY
    assert obs.goal_offset == (4, 4)
    assert obs.visible_energy == () and obs.visible_hazards == ()
    obs2 = observe(w, radius=2)
    assert (0, 2) in obs2.visible_energy and (2, 2) in obs2.visible_hazards


def test_build_state_fields():
    w = hand_world()
    s = build_state(w)
    assert s.position == (0, 0) and s.energy == 10 and s.visited == frozenset({(0, 0)})
    assert s.energy_fraction == 0.5 and s.health_fraction == 1.0


def test_agent_rejects_illegal_choice():
    w = hand_world()
    with pytest.raises(PolicyError):
        Agent(w, BadPolicy()).act()


def test_agent_runs_to_termination():
    w = hand_world()
    out = Agent(w, FirstPolicy(), use_safety_rules=False).run()
    assert w.done and out in ("success", "dead", "energy_depleted", "timeout")


# ----------------------------------------------------------- knowledge base
def test_safety_rules_prune_lethal_hazard_and_starvation():
    w = hand_world()
    w.position = (1, 2)
    w.health = 1
    legal = w.legal_actions()
    assert Action.DOWN in legal
    safe = safe_actions(w, legal)
    assert Action.DOWN not in safe and Action.UP in safe  # R1
    w.health = 2
    assert Action.DOWN in safe_actions(w, legal)
    w.energy = 1
    assert safe_actions(w, legal) == []  # R2: every move would starve
    w.position = (4, 3)
    assert Action.RIGHT in safe_actions(w, w.legal_actions())  # goal always allowed


def test_agent_falls_back_when_no_safe_action():
    w = hand_world()
    w.energy = 1
    a = Agent(w, FirstPolicy(), use_safety_rules=True)
    assert a.candidate_actions() == [Action.RIGHT]


def test_knowledge_base_facts_and_rules():
    w = hand_world()
    kb = KnowledgeBase.from_world(w)
    assert kb.ask("At", "agent", (0, 0))
    assert kb.ask("Hazard", (2, 2)) and kb.ask("Resource", (0, 2)) and kb.ask("Wall", (1, 0))
    assert kb.ask("Goal", (4, 4))
    assert len(kb.query("Wall")) == 5
    kb.retract("Resource", (0, 2))
    assert not kb.ask("Resource", (0, 2))
    w.position = (1, 2)
    w.health = 1
    kb = KnowledgeBase.from_world(w)
    unsafe = kb.derive_unsafe(w)
    assert (2, 2) in unsafe and (1, 0) in unsafe and (0, 2) not in unsafe


def test_explain_action():
    w = hand_world()
    e = explain_action(w, Action.DOWN)
    assert not e["safe"] and "illegal" in e["reasons"][0]
    w.position = (4, 3)
    assert explain_action(w, Action.RIGHT)["safe"]
