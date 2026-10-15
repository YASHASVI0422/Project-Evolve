"""State-space search: breadth-first search and A*.

State space
-----------
A state is a grid position ``(row, col)``.  Successors are the passable
4-neighbours in tie-breaking order (``UP, RIGHT, DOWN, LEFT``).  The
search ignores the agent's energy and health, i.e. it plans a *path*, not
a survival strategy; this is why A* is a pathfinding baseline rather than
an optimal solution to the full survival problem (energy pickups, hazard
damage and the step budget make the real problem a resource-constrained
shortest-path problem).

Cost models
-----------
* ``"steps"``: every move costs 1 (BFS-equivalent; A* with this model
  finds a shortest path in steps).
* ``"survival"``: entering a cell costs its energy cost (``move_cost`` or
  ``rough_cost``) plus ``hazard_weight * hazard_damage`` if it is a hazard.
  This makes the baseline *survival-aware* (it trades extra steps for
  avoiding hazards and rough terrain) while remaining a path planner.

Heuristic
---------
``h(n) = manhattan(n, goal) * move_cost``.  Every move costs at least
``move_cost`` and reaching the goal takes at least the Manhattan distance
in moves, so ``h`` never over-estimates: it is admissible and, because it
changes by at most ``move_cost`` per move, consistent.  A* with this
heuristic therefore returns a cost-optimal path for the chosen cost model.
"""
from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from .environment import ALL_ACTIONS, Action, Cell, GridMap, Position, manhattan


@dataclass
class SearchStats:
    nodes_expanded: int = 0
    nodes_generated: int = 0
    max_frontier: int = 0
    path_length: int = 0  # number of moves
    path_cost: float = 0.0
    found: bool = False


@dataclass
class SearchResult:
    path: List[Position]  # from source to goal inclusive; empty if not found
    actions: List[Action]
    stats: SearchStats
    visited: Set[Position] = field(default_factory=set)

    @property
    def found(self) -> bool:
        return self.stats.found


def _passable(grid: np.ndarray, pos: Position, blocked: Optional[Set[Position]]) -> bool:
    h, w = grid.shape
    r, c = pos
    if not (0 <= r < h and 0 <= c < w) or grid[r, c] == Cell.WALL:
        return False
    return not (blocked and pos in blocked)


def _reconstruct(parent: Dict[Position, Tuple[Optional[Position], Optional[Action]]], goal: Position) -> Tuple[List[Position], List[Action]]:
    path: List[Position] = []
    actions: List[Action] = []
    cur: Optional[Position] = goal
    while cur is not None:
        path.append(cur)
        prev, act = parent[cur]
        if act is not None:
            actions.append(act)
        cur = prev
    path.reverse()
    actions.reverse()
    return path, actions


def bfs(grid: np.ndarray, source: Position, goal: Position, blocked: Optional[Set[Position]] = None) -> SearchResult:
    """Breadth-first search: fewest moves, FIFO frontier, visited set."""
    stats = SearchStats()
    if not _passable(grid, source, None):
        return SearchResult([], [], stats)
    parent: Dict[Position, Tuple[Optional[Position], Optional[Action]]] = {source: (None, None)}
    frontier: deque = deque([source])
    visited: Set[Position] = {source}
    stats.nodes_generated = 1
    while frontier:
        stats.max_frontier = max(stats.max_frontier, len(frontier))
        cur = frontier.popleft()
        stats.nodes_expanded += 1
        if cur == goal:
            path, actions = _reconstruct(parent, goal)
            stats.found = True
            stats.path_length = len(actions)
            stats.path_cost = float(len(actions))
            return SearchResult(path, actions, stats, visited)
        for a in ALL_ACTIONS:
            dr, dc = a.delta
            nxt = (cur[0] + dr, cur[1] + dc)
            if nxt not in visited and _passable(grid, nxt, blocked):
                visited.add(nxt)
                parent[nxt] = (cur, a)
                frontier.append(nxt)
                stats.nodes_generated += 1
    return SearchResult([], [], stats, visited)


CostFn = Callable[[Position], float]


def make_cost_fn(grid: np.ndarray, move_cost: int, rough_cost: int, hazard_damage: int,
                 cost_model: str = "survival", hazard_weight: float = 10.0) -> CostFn:
    """Return ``cost(cell)`` for the given cost model (see module docstring)."""
    if cost_model == "steps":
        return lambda pos: 1.0
    if cost_model != "survival":
        raise ValueError("cost_model must be 'steps' or 'survival'")

    def cost(pos: Position) -> float:
        v = grid[pos]
        c = float(rough_cost if v == Cell.ROUGH else move_cost)
        if v == Cell.HAZARD:
            c += hazard_weight * hazard_damage
        return c

    return cost


def astar(grid: np.ndarray, source: Position, goal: Position, cost_fn: Optional[CostFn] = None,
          heuristic_scale: float = 1.0, blocked: Optional[Set[Position]] = None) -> SearchResult:
    """A* with a Manhattan heuristic scaled by ``heuristic_scale``.

    ``heuristic_scale`` must not exceed the minimum per-move cost of
    ``cost_fn`` for the heuristic to stay admissible (callers pass
    ``move_cost`` for the survival model and ``1`` for the steps model).
    Ties in ``f`` are broken by lower ``h`` then insertion order, which keeps
    the result deterministic.
    """
    stats = SearchStats()
    if cost_fn is None:
        cost_fn = lambda pos: 1.0  # noqa: E731
    if not _passable(grid, source, None):
        return SearchResult([], [], stats)

    def h(p: Position) -> float:
        return heuristic_scale * manhattan(p, goal)

    g_score: Dict[Position, float] = {source: 0.0}
    parent: Dict[Position, Tuple[Optional[Position], Optional[Action]]] = {source: (None, None)}
    counter = 0
    open_heap: List[Tuple[float, float, int, Position]] = [(h(source), h(source), counter, source)]
    closed: Set[Position] = set()
    stats.nodes_generated = 1
    while open_heap:
        stats.max_frontier = max(stats.max_frontier, len(open_heap))
        f, _, _, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        closed.add(cur)
        stats.nodes_expanded += 1
        if cur == goal:
            path, actions = _reconstruct(parent, goal)
            stats.found = True
            stats.path_length = len(actions)
            stats.path_cost = g_score[goal]
            return SearchResult(path, actions, stats, closed)
        for a in ALL_ACTIONS:
            dr, dc = a.delta
            nxt = (cur[0] + dr, cur[1] + dc)
            if nxt in closed or not _passable(grid, nxt, blocked):
                continue
            tentative = g_score[cur] + cost_fn(nxt)
            if tentative < g_score.get(nxt, float("inf")):
                g_score[nxt] = tentative
                parent[nxt] = (cur, a)
                counter += 1
                hn = h(nxt)
                heapq.heappush(open_heap, (tentative + hn, hn, counter, nxt))
                stats.nodes_generated += 1
    return SearchResult([], [], stats, closed)


def plan_on_map(grid_map: GridMap, algorithm: str = "astar", **kwargs) -> SearchResult:
    """Convenience wrapper: plan from the map's start to its goal."""
    if algorithm == "bfs":
        return bfs(grid_map.grid, grid_map.start, grid_map.goal)
    if algorithm == "astar":
        return astar(grid_map.grid, grid_map.start, grid_map.goal, **kwargs)
    raise ValueError("algorithm must be 'bfs' or 'astar'")
