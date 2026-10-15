"""A small rule-based knowledge base and logical safety rules.

This module shows classic *knowledge representation* on top of the
simulator without building a general theorem prover.  Facts are ground
atoms such as ``At(agent, (3, 4))``, ``Hazard((2, 2))`` or
``Resource((5, 1))``; rules are Python predicates over the fact store that
derive new atoms (``Lethal``, ``Unsafe``) or answer queries.

The safety rules are used by :class:`evolve.agent.Agent` to prune
candidate actions for *every* policy (evolved and baselines alike), so the
comparison between agents is fair:

* R1 (lethal hazard)   ``Hazard(c) ∧ Health(h) ∧ h <= damage ∧ ¬Goal(c) → Unsafe(c)``
* R2 (energy starvation) ``Cost(c, k) ∧ Energy(e) ∧ e <= k ∧ ¬Goal(c) → Unsafe(c)``
* R3 (wall)            ``Wall(c) → Unsafe(c)``  (already enforced by legality)

Rule R2 says: do not enter a cell if doing so would reduce energy to zero
without finishing the episode.  Entering the goal is always allowed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Set, Tuple

from .environment import Action, Cell, GridWorld, Position


@dataclass(frozen=True)
class Fact:
    """A ground atom ``predicate(args...)``."""

    predicate: str
    args: Tuple[object, ...]

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.predicate}({', '.join(map(str, self.args))})"


class KnowledgeBase:
    """Set-based fact store with simple pattern queries and forward rules."""

    def __init__(self) -> None:
        self.facts: Set[Fact] = set()

    # ---------------------------------------------------------------- facts
    def tell(self, predicate: str, *args: object) -> None:
        self.facts.add(Fact(predicate, tuple(args)))

    def retract(self, predicate: str, *args: object) -> None:
        self.facts.discard(Fact(predicate, tuple(args)))

    def ask(self, predicate: str, *args: object) -> bool:
        """``True`` if the ground atom is in the store."""
        return Fact(predicate, tuple(args)) in self.facts

    def query(self, predicate: str) -> List[Tuple[object, ...]]:
        """All argument tuples recorded for ``predicate``."""
        return sorted((f.args for f in self.facts if f.predicate == predicate), key=repr)

    # --------------------------------------------------------------- loading
    @classmethod
    def from_world(cls, world: GridWorld) -> "KnowledgeBase":
        """Build a KB that describes the *current* world state."""
        kb = cls()
        kb.tell("At", "agent", world.position)
        kb.tell("Goal", world.goal)
        kb.tell("Energy", world.energy)
        kb.tell("Health", world.health)
        for r in range(world.height):
            for c in range(world.width):
                cell = world.cell((r, c))
                if cell == Cell.WALL:
                    kb.tell("Wall", (r, c))
                elif cell == Cell.HAZARD:
                    kb.tell("Hazard", (r, c))
                elif cell == Cell.ENERGY:
                    kb.tell("Resource", (r, c))
                elif cell == Cell.ROUGH:
                    kb.tell("Rough", (r, c))
        for pos in world.visit_counts:
            kb.tell("Visited", pos)
        return kb

    # ---------------------------------------------------------------- rules
    def derive_unsafe(self, world: GridWorld) -> Set[Position]:
        """Forward-chain R1-R3 over the neighbours of the agent."""
        unsafe: Set[Position] = set()
        (agent_pos,) = [a[1] for a in self.query("At") if a[0] == "agent"] or [world.position]
        health = world.health
        energy = world.energy
        for _, nxt in world.map_neighbors(agent_pos):
            if self.ask("Goal", nxt):
                continue
            if self.ask("Hazard", nxt) and health <= world.config.hazard_damage:
                unsafe.add(nxt)  # R1
            if energy <= world.entry_cost(nxt):
                unsafe.add(nxt)  # R2
        for args in self.query("Wall"):
            unsafe.add(args[0])  # R3
        return unsafe


def safe_actions(world: GridWorld, legal: Iterable[Action]) -> List[Action]:
    """Apply the safety rules R1-R2 directly (fast path without building a KB).

    Returns the subset of ``legal`` whose target cell is not ``Unsafe``.
    """
    out: List[Action] = []
    for a in legal:
        nxt = world.next_position(a)
        if nxt == world.goal:
            out.append(a)
            continue
        if world.entry_damage(nxt) and world.health <= world.entry_damage(nxt):
            continue  # R1: lethal hazard
        if world.energy <= world.entry_cost(nxt):
            continue  # R2: would starve
        out.append(a)
    return out


def explain_action(world: GridWorld, action: Action) -> Dict[str, object]:
    """Human-readable justification of why an action is (un)safe."""
    nxt = world.next_position(action)
    reasons: List[str] = []
    if not world.is_passable(nxt):
        reasons.append("Wall(target) -> illegal")
    else:
        if nxt == world.goal:
            reasons.append("Goal(target) -> always allowed")
        else:
            if world.entry_damage(nxt) and world.health <= world.entry_damage(nxt):
                reasons.append("Hazard(target) & Health <= damage -> Unsafe (R1)")
            if world.energy <= world.entry_cost(nxt):
                reasons.append("Energy <= Cost(target) -> Unsafe (R2)")
    return {"action": action.name, "target": nxt, "safe": not reasons or reasons == ["Goal(target) -> always allowed"],
            "reasons": reasons}
