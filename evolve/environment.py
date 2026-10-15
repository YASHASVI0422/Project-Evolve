"""Deterministic, seedable grid-world simulator.

Simulation rules (all unit-tested in ``tests/test_environment.py``)
--------------------------------------------------------------------
* The world is a ``height x width`` grid of cells of type ``EMPTY``, ``WALL``,
  ``ENERGY``, ``HAZARD`` or ``ROUGH``.  Start and goal are positions, not
  cell types; both are always ``EMPTY`` cells.
* The agent moves in four directions (``UP, RIGHT, DOWN, LEFT``).  Moving
  into a wall or off the grid is **illegal**; ``step`` raises
  :class:`IllegalActionError` rather than silently ignoring it.
* Entering a cell costs energy: ``move_cost`` for ordinary cells,
  ``rough_cost`` for rough cells.  Hazard cells cost ``move_cost`` energy and
  ``hazard_damage`` health.  Hazards are persistent.
* Entering an ``ENERGY`` cell adds ``energy_value`` energy, clipped to
  ``max_energy``; the cell then becomes ``EMPTY`` (one-shot, no farming).
  The energy actually gained (after clipping) is tracked as *useful* energy.
* Order of resolution inside one step: move -> pay energy cost -> apply
  cell effect (pickup / damage) -> check goal -> check health -> check energy
  -> check step budget.  Reaching the goal is therefore a success even if
  the final move brings energy to exactly 0.
* Terminal outcomes: ``success`` (goal reached), ``dead`` (health <= 0),
  ``energy_depleted`` (energy <= 0 away from the goal), ``timeout`` (step
  budget exhausted).
* Map generation is a pure function of ``(EnvConfig, seed)`` and validates
  that the goal is reachable from the start through non-wall cells.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, Iterator, List, Optional, Set, Tuple

import numpy as np

from .config import EnvConfig

Position = Tuple[int, int]  # (row, col)


class Cell(IntEnum):
    EMPTY = 0
    WALL = 1
    ENERGY = 2
    HAZARD = 3
    ROUGH = 4


class Action(IntEnum):
    """Movement actions.  The enum order is also the deterministic
    tie-breaking order used by every policy (UP > RIGHT > DOWN > LEFT)."""

    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3

    @property
    def delta(self) -> Position:
        return ACTION_DELTAS[self]


ACTION_DELTAS: Dict[Action, Position] = {
    Action.UP: (-1, 0),
    Action.RIGHT: (0, 1),
    Action.DOWN: (1, 0),
    Action.LEFT: (0, -1),
}
ALL_ACTIONS: Tuple[Action, ...] = tuple(Action)


class EnvironmentError_(Exception):
    """Base class for simulator errors."""


class IllegalActionError(EnvironmentError_):
    """Raised when a policy attempts an illegal move."""


class EpisodeFinishedError(EnvironmentError_):
    """Raised when ``step`` is called after the episode has terminated."""


class MapGenerationError(EnvironmentError_):
    """Raised when no valid (reachable) map could be generated."""


# --------------------------------------------------------------------------- #
# Static map
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GridMap:
    """Immutable description of a generated world."""

    grid: np.ndarray  # int8 array of Cell values, shape (height, width)
    start: Position
    goal: Position
    seed: int

    @property
    def height(self) -> int:
        return int(self.grid.shape[0])

    @property
    def width(self) -> int:
        return int(self.grid.shape[1])

    def in_bounds(self, pos: Position) -> bool:
        r, c = pos
        return 0 <= r < self.height and 0 <= c < self.width

    def is_passable(self, pos: Position) -> bool:
        return self.in_bounds(pos) and self.grid[pos] != Cell.WALL

    def cell(self, pos: Position) -> Cell:
        return Cell(int(self.grid[pos]))

    def neighbors(self, pos: Position) -> Iterator[Tuple[Action, Position]]:
        """Passable 4-neighbours in tie-breaking order."""
        for a in ALL_ACTIONS:
            dr, dc = a.delta
            nxt = (pos[0] + dr, pos[1] + dc)
            if self.is_passable(nxt):
                yield a, nxt

    def positions_of(self, cell: Cell) -> List[Position]:
        rows, cols = np.nonzero(self.grid == int(cell))
        return [(int(r), int(c)) for r, c in zip(rows, cols)]

    def n_energy(self) -> int:
        return int(np.count_nonzero(self.grid == int(Cell.ENERGY)))

    def copy_grid(self) -> np.ndarray:
        return self.grid.copy()


def bfs_distances(grid_map: GridMap, source: Position, grid: Optional[np.ndarray] = None) -> np.ndarray:
    """Shortest-path step distances from ``source`` through passable cells.

    Unreachable cells get ``-1``.  Used for reachability validation and for
    the optional ``"bfs"`` goal-distance mode of the evolved policy.
    """
    g = grid_map.grid if grid is None else grid
    h, w = g.shape
    dist = np.full((h, w), -1, dtype=np.int32)
    dist[source] = 0
    q: deque = deque([source])
    while q:
        r, c = q.popleft()
        for a in ALL_ACTIONS:
            dr, dc = a.delta
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and g[nr, nc] != Cell.WALL and dist[nr, nc] < 0:
                dist[nr, nc] = dist[r, c] + 1
                q.append((nr, nc))
    return dist


def is_reachable(grid_map: GridMap) -> bool:
    return bfs_distances(grid_map, grid_map.start)[grid_map.goal] >= 0


def manhattan(a: Position, b: Position) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def generate_map(config: EnvConfig, seed: int, max_attempts: int = 200) -> GridMap:
    """Generate a validated map from ``(config, seed)``.

    The procedure is deterministic: the same inputs always yield the same
    map.  Walls are sampled first, then start/goal are chosen among free
    cells at least ``min_goal_distance`` apart, then hazards, rough terrain
    and energy cells are placed on remaining free cells (never on start or
    goal).  A candidate is rejected if the goal is unreachable; after
    ``max_attempts`` rejections :class:`MapGenerationError` is raised.
    """
    rng = np.random.default_rng(seed)
    h, w = config.height, config.width
    for _ in range(max_attempts):
        grid = np.zeros((h, w), dtype=np.int8)
        wall_mask = rng.random((h, w)) < config.wall_density
        grid[wall_mask] = Cell.WALL
        free = [(int(r), int(c)) for r, c in zip(*np.nonzero(grid == Cell.EMPTY))]
        if len(free) < 2 + config.n_energy:
            continue
        order = rng.permutation(len(free))
        start = free[order[0]]
        goal_candidates = [free[i] for i in order[1:] if manhattan(free[i], start) >= config.min_goal_distance]
        if not goal_candidates:
            continue
        goal = goal_candidates[0]
        candidate = GridMap(grid=grid, start=start, goal=goal, seed=seed)
        if not is_reachable(candidate):
            continue
        # Decorate free cells that are neither start nor goal.
        others = [p for p in free if p != start and p != goal]
        perm = rng.permutation(len(others))
        n_haz = int(round(config.hazard_density * len(others)))
        n_rough = int(round(config.rough_density * len(others)))
        n_energy = min(config.n_energy, max(0, len(others) - n_haz - n_rough))
        idx = 0
        for _ in range(n_haz):
            grid[others[perm[idx]]] = Cell.HAZARD
            idx += 1
        for _ in range(n_rough):
            grid[others[perm[idx]]] = Cell.ROUGH
            idx += 1
        for _ in range(n_energy):
            grid[others[perm[idx]]] = Cell.ENERGY
            idx += 1
        grid.setflags(write=False)
        return GridMap(grid=grid, start=start, goal=goal, seed=seed)
    raise MapGenerationError(f"could not generate a reachable {w}x{h} map for seed {seed}")


# --------------------------------------------------------------------------- #
# Dynamic environment
# --------------------------------------------------------------------------- #
@dataclass
class StepResult:
    """Everything that happened during one ``step`` call."""

    action: Action
    position: Position
    energy_cost: int
    energy_gained: int
    useful_energy_gained: int
    damage: int
    done: bool
    outcome: Optional[str]  # success | dead | energy_depleted | timeout | None


@dataclass
class EpisodeStats:
    steps: int = 0
    energy_spent: int = 0
    energy_collected: int = 0  # raw pickup value (before clipping)
    useful_energy_collected: int = 0  # after clipping to max_energy
    resources_collected: int = 0
    resources_total: int = 0
    damage_taken: int = 0
    hazard_entries: int = 0
    revisits: int = 0
    trajectory: List[Position] = field(default_factory=list)


class GridWorld:
    """Mutable episode state on top of an immutable :class:`GridMap`.

    ``GridWorld(config, seed)`` generates its own map; ``GridWorld.from_map``
    wraps an existing one.  ``reset`` returns the world to the initial
    state, so one object can run many episodes deterministically.
    """

    def __init__(self, config: EnvConfig, seed: int, grid_map: Optional[GridMap] = None) -> None:
        self.config = config
        self.seed = seed
        self.map: GridMap = grid_map if grid_map is not None else generate_map(config, seed)
        self.max_steps: int = config.step_budget
        self.grid: np.ndarray = self.map.copy_grid()
        self.position: Position = self.map.start
        self.energy: int = config.start_energy
        self.health: int = config.max_health
        self.steps: int = 0
        self.done: bool = False
        self.outcome: Optional[str] = None
        self.visit_counts: Dict[Position, int] = {}
        self.stats = EpisodeStats()
        self.reset()

    @classmethod
    def from_map(cls, config: EnvConfig, grid_map: GridMap) -> "GridWorld":
        return cls(config, grid_map.seed, grid_map=grid_map)

    # ----------------------------------------------------------------- state
    def reset(self) -> None:
        self.grid = self.map.copy_grid()
        self.position = self.map.start
        self.energy = self.config.start_energy
        self.health = self.config.max_health
        self.steps = 0
        self.done = False
        self.outcome = None
        self.visit_counts = {self.map.start: 1}
        self.stats = EpisodeStats(resources_total=self.map.n_energy(), trajectory=[self.map.start])

    @property
    def goal(self) -> Position:
        return self.map.goal

    @property
    def start(self) -> Position:
        return self.map.start

    @property
    def width(self) -> int:
        return self.map.width

    @property
    def height(self) -> int:
        return self.map.height

    def cell(self, pos: Position) -> Cell:
        return Cell(int(self.grid[pos]))

    def is_passable(self, pos: Position) -> bool:
        return self.map.in_bounds(pos) and self.grid[pos] != Cell.WALL

    def entry_cost(self, pos: Position) -> int:
        """Energy cost of entering ``pos`` (walls are impassable: raises)."""
        if not self.is_passable(pos):
            raise IllegalActionError(f"cell {pos} is not passable")
        return self.config.rough_cost if self.grid[pos] == Cell.ROUGH else self.config.move_cost

    def entry_damage(self, pos: Position) -> int:
        return self.config.hazard_damage if self.grid[pos] == Cell.HAZARD else 0

    def legal_actions(self) -> List[Action]:
        """Actions whose target cell is inside the grid and not a wall."""
        return [a for a, _ in self.map_neighbors(self.position)]

    def map_neighbors(self, pos: Position) -> List[Tuple[Action, Position]]:
        out = []
        for a in ALL_ACTIONS:
            dr, dc = a.delta
            nxt = (pos[0] + dr, pos[1] + dc)
            if self.is_passable(nxt):
                out.append((a, nxt))
        return out

    def next_position(self, action: Action) -> Position:
        dr, dc = Action(action).delta
        return (self.position[0] + dr, self.position[1] + dc)

    # ------------------------------------------------------------------ step
    def step(self, action: Action) -> StepResult:
        if self.done:
            raise EpisodeFinishedError("episode already finished; call reset()")
        action = Action(action)
        nxt = self.next_position(action)
        if not self.is_passable(nxt):
            raise IllegalActionError(f"action {action.name} from {self.position} hits a wall or the border")

        cost = self.entry_cost(nxt)
        damage = self.entry_damage(nxt)
        self.position = nxt
        self.steps += 1
        self.energy -= cost
        self.stats.energy_spent += cost
        self.stats.steps = self.steps

        gained = 0
        useful = 0
        if self.grid[nxt] == Cell.ENERGY:
            gained = self.config.energy_value
            before = self.energy
            self.energy = min(self.config.max_energy, self.energy + gained)
            useful = self.energy - before
            self.grid[nxt] = Cell.EMPTY  # consumed: no reward farming
            self.stats.energy_collected += gained
            self.stats.useful_energy_collected += useful
            self.stats.resources_collected += 1
        if damage:
            self.health -= damage
            self.stats.damage_taken += damage
            self.stats.hazard_entries += 1

        prev_visits = self.visit_counts.get(nxt, 0)
        if prev_visits:
            self.stats.revisits += 1
        self.visit_counts[nxt] = prev_visits + 1
        self.stats.trajectory.append(nxt)

        if nxt == self.map.goal:
            self._finish("success")
        elif self.health <= 0:
            self._finish("dead")
        elif self.energy <= 0:
            self._finish("energy_depleted")
        elif self.steps >= self.max_steps:
            self._finish("timeout")

        return StepResult(action=action, position=nxt, energy_cost=cost, energy_gained=gained,
                          useful_energy_gained=useful, damage=damage, done=self.done, outcome=self.outcome)

    def _finish(self, outcome: str) -> None:
        self.done = True
        self.outcome = outcome

    @property
    def success(self) -> bool:
        return self.outcome == "success"

    # ----------------------------------------------------------- utilities
    def visited(self) -> Set[Position]:
        return set(self.visit_counts)

    def snapshot(self) -> Dict[str, object]:
        """Plain-data view of the dynamic state (for logging / GUI)."""
        return {
            "position": self.position,
            "energy": self.energy,
            "health": self.health,
            "steps": self.steps,
            "done": self.done,
            "outcome": self.outcome,
        }
