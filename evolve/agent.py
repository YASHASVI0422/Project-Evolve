"""Intelligent-agent layer: state representation, observations and the
action-selection contract shared by the evolved policy and all baselines.

The agent is *situated*: it perceives a local observation window, keeps a
compact memory of visited cells, and selects one legal action per step.
Policies never touch the simulator directly; the :class:`Agent` builds an
:class:`AgentState`, filters actions (legality + optional logical safety
rules) and applies the chosen action.

Deterministic tie-breaking
--------------------------
``argmax_action`` picks the action with the highest score; exact ties
(within ``1e-9``) are resolved by enum order ``UP, RIGHT, DOWN, LEFT``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Tuple

import numpy as np

from .environment import ALL_ACTIONS, Action, Cell, GridWorld, Position, StepResult, manhattan
from .knowledge import safe_actions

TIE_EPS = 1e-9


class PolicyError(Exception):
    """Raised when a policy returns an action that is not legal."""


@dataclass(frozen=True)
class Observation:
    """Local window of radius ``r`` centred on the agent.

    ``window`` has shape ``(2r+1, 2r+1)``; cells outside the grid are marked
    as ``WALL`` so that the agent perceives the border as impassable.
    ``goal_offset`` is the (row, col) offset to the goal (the agent knows where
    the exit is, as a compass would tell it, but not the walls in between).
    """

    window: np.ndarray
    radius: int
    goal_offset: Tuple[int, int]
    visible_energy: Tuple[Position, ...]  # absolute positions
    visible_hazards: Tuple[Position, ...]


@dataclass(frozen=True)
class AgentState:
    position: Position
    energy: int
    health: int
    max_energy: int
    max_health: int
    steps: int
    max_steps: int
    observation: Observation
    visited: FrozenSet[Position]
    visit_counts: Dict[Position, int] = field(default_factory=dict, compare=False, hash=False)

    @property
    def energy_fraction(self) -> float:
        return max(0.0, min(1.0, self.energy / self.max_energy))

    @property
    def health_fraction(self) -> float:
        return max(0.0, min(1.0, self.health / self.max_health))


def observe(world: GridWorld, radius: Optional[int] = None) -> Observation:
    r = world.config.observation_radius if radius is None else radius
    pr, pc = world.position
    size = 2 * r + 1
    window = np.full((size, size), int(Cell.WALL), dtype=np.int8)
    energy: List[Position] = []
    hazards: List[Position] = []
    for i in range(size):
        for j in range(size):
            rr, cc = pr - r + i, pc - r + j
            if world.map.in_bounds((rr, cc)):
                v = int(world.grid[rr, cc])
                window[i, j] = v
                if v == Cell.ENERGY:
                    energy.append((rr, cc))
                elif v == Cell.HAZARD:
                    hazards.append((rr, cc))
    goal_offset = (world.goal[0] - pr, world.goal[1] - pc)
    return Observation(window=window, radius=r, goal_offset=goal_offset,
                       visible_energy=tuple(energy), visible_hazards=tuple(hazards))


def build_state(world: GridWorld) -> AgentState:
    return AgentState(
        position=world.position,
        energy=world.energy,
        health=world.health,
        max_energy=world.config.max_energy,
        max_health=world.config.max_health,
        steps=world.steps,
        max_steps=world.max_steps,
        observation=observe(world),
        visited=frozenset(world.visit_counts),
        visit_counts=dict(world.visit_counts),
    )


def argmax_action(scores: Dict[Action, float]) -> Action:
    """Deterministic argmax: highest score, ties broken by enum order."""
    if not scores:
        raise PolicyError("no actions to choose from")
    best: Optional[Action] = None
    best_score = -float("inf")
    for a in ALL_ACTIONS:  # fixed order => deterministic tie-breaking
        if a in scores and scores[a] > best_score + TIE_EPS:
            best, best_score = a, scores[a]
    assert best is not None
    return best


class Policy(ABC):
    """Action-selection contract.  Implementations must be deterministic
    given their own RNG state and must return one of ``legal``."""

    name: str = "policy"

    def reset(self, world: GridWorld) -> None:  # noqa: B027 - optional hook
        """Called once at the start of an episode (e.g. to plan a path)."""

    @abstractmethod
    def choose(self, world: GridWorld, state: AgentState, legal: List[Action]) -> Action:
        """Return one action from ``legal``."""

    def action_scores(self, world: GridWorld, state: AgentState, legal: List[Action]) -> Optional[Dict[Action, float]]:
        """Optional per-action scores for visualisation."""
        return None


class Agent:
    """Binds a policy to a world and enforces legality and safety rules."""

    def __init__(self, world: GridWorld, policy: Policy, use_safety_rules: bool = True) -> None:
        self.world = world
        self.policy = policy
        self.use_safety_rules = use_safety_rules
        self.policy.reset(world)
        self.last_candidates: List[Action] = []

    def candidate_actions(self) -> List[Action]:
        """Legal actions, optionally narrowed by the logical safety rules.

        If the safety rules would leave no action, the unfiltered legal set
        is used (a cornered agent still has to move)."""
        legal = self.world.legal_actions()
        if not legal:
            return legal
        if self.use_safety_rules:
            safe = safe_actions(self.world, legal)
            if safe:
                return safe
        return legal

    def act(self) -> StepResult:
        state = build_state(self.world)
        candidates = self.candidate_actions()
        self.last_candidates = candidates
        if not candidates:
            raise PolicyError(f"agent at {self.world.position} has no legal action")
        action = self.policy.choose(self.world, state, candidates)
        if action not in candidates:
            raise PolicyError(f"policy {self.policy.name} chose {action!r}, not in {candidates}")
        return self.world.step(action)

    def run(self, max_steps: Optional[int] = None) -> str:
        """Run until the episode terminates; returns the outcome string."""
        limit = max_steps if max_steps is not None else self.world.max_steps
        while not self.world.done and self.world.steps < limit:
            self.act()
        return self.world.outcome or "running"


def distance_to_goal(world: GridWorld, pos: Position) -> int:
    return manhattan(pos, world.goal)
