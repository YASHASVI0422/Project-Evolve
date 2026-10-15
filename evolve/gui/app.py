"""Pygame desktop application for PROJECT EVOLVE.

Layout: grid world on the left, statistics and charts on the right, a
button bar at the bottom.  Three modes:

* **Simulate** – watch one policy (random / fixed-rule / A* / evolved
  best) act on the current map with start / pause / step / reset / speed.
* **Evolve**   – run the custom GA in a worker process; the grid replays the
  best-so-far chromosome while generation statistics and charts update.
* **Compare**  – run every policy on the held-out test maps in the worker
  and show a table; the grid overlays each policy's trajectory on the
  current map.

Every number shown is computed by the simulator, the GA or the evaluation
code at run time.  The app also runs headless (``SDL_VIDEODRIVER=dummy``)
for automated tests.
"""
from __future__ import annotations

import dataclasses
import queue
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pygame

from ..agent import Agent, Policy, build_state
from ..baselines import BASELINE_NAMES, make_baseline
from ..config import ExperimentConfig, env_config_for_difficulty
from ..environment import Cell, GridWorld, Position
from ..evaluation import Scenario, make_scenario_sets
from ..ga import GAResult, GenerationRecord
from ..persistence import load_chromosome, save_chromosome
from ..plots import dashboard_figure, figure_to_rgb
from ..policy import GENE_NAMES, EvolvedPolicy
from .worker import Worker

# ------------------------------------------------------------------ theme
BG = (24, 26, 32)
PANEL = (34, 37, 46)
PANEL_LINE = (58, 62, 74)
TEXT = (228, 230, 235)
MUTED = (150, 155, 168)
ACCENT = (86, 156, 214)
GOOD = (96, 190, 120)
WARN = (235, 170, 70)
BAD = (220, 80, 80)
CELL_COLORS = {
    Cell.EMPTY: (48, 52, 62),
    Cell.WALL: (14, 15, 18),
    Cell.ENERGY: (70, 170, 110),
    Cell.HAZARD: (190, 60, 60),
    Cell.ROUGH: (120, 95, 60),
}
POLICY_COLORS = {
    "random": (180, 180, 180),
    "fixed_rule": (235, 170, 70),
    "astar_steps": (86, 156, 214),
    "astar_survival": (120, 110, 220),
    "evolved": (96, 190, 120),
}
POLICY_CHOICES = ("evolved",) + BASELINE_NAMES
DIFFICULTIES = ("easy", "medium", "hard")
SPEEDS = (1, 2, 4, 8, 16, 32)  # agent steps per second
ENERGY_FACTORS = (1.0, 0.7, 0.5)  # start-energy multipliers for the Energy button


class Button:
    def __init__(self, label: str, callback: Callable[[], None], hotkey: Optional[str] = None,
                 width: int = 96) -> None:
        self.label, self.callback, self.hotkey, self.width = label, callback, hotkey, width
        self.rect = pygame.Rect(0, 0, width, 30)
        self.enabled = True
        self.active = False

    def draw(self, surf: pygame.Surface, font: pygame.font.Font) -> None:
        col = ACCENT if self.active else (PANEL_LINE if self.enabled else (40, 42, 50))
        pygame.draw.rect(surf, col, self.rect, border_radius=5)
        pygame.draw.rect(surf, (90, 95, 110), self.rect, 1, border_radius=5)
        txt = font.render(self.label, True, TEXT if self.enabled else MUTED)
        surf.blit(txt, txt.get_rect(center=self.rect.center))

    def handle(self, pos: Tuple[int, int]) -> bool:
        if self.enabled and self.rect.collidepoint(pos):
            self.callback()
            return True
        return False


class App:
    """The desktop application.  ``run()`` starts the event loop; ``tick()``
    advances one frame (used by the headless tests)."""

    WIDTH, HEIGHT = 1280, 780

    def __init__(self, config: Optional[ExperimentConfig] = None, chromosome_path: Optional[str] = None,
                 headless: bool = False) -> None:
        pygame.init()
        pygame.display.set_caption("PROJECT EVOLVE - GA survival agent")
        flags = pygame.HIDDEN if headless and hasattr(pygame, "HIDDEN") else 0
        self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT), flags)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("dejavusans,arial", 14)
        self.font_small = pygame.font.SysFont("dejavusans,arial", 12)
        self.font_big = pygame.font.SysFont("dejavusans,arial", 20, bold=True)
        self.font_mono = pygame.font.SysFont("dejavusansmono,couriernew,monospace", 12)
        self.headless = headless

        self.cfg = config or ExperimentConfig(name="gui")
        # a GUI-sized GA so a run finishes in a minute or two
        self.cfg = dataclasses.replace(self.cfg, ga=dataclasses.replace(self.cfg.ga, population_size=20, generations=20),
                                       n_train=6)
        self.difficulty_idx = DIFFICULTIES.index(self.cfg.difficulty)
        self.energy_idx = 0  # index into ENERGY_FACTORS (fraction of the preset's start energy)
        self.sets = make_scenario_sets(self.cfg)
        self.scenario_idx = 0
        self.scenario_split = "test"
        self.policy_idx = 1  # fixed_rule until a chromosome exists
        self.best_chromosome: Optional[np.ndarray] = None
        self.best_record: Optional[GenerationRecord] = None
        if chromosome_path:
            self.best_chromosome = load_chromosome(chromosome_path)
            self.policy_idx = 0
        self.mode = "simulate"
        self.running = False
        self.speed_idx = 2
        self.last_step_time = 0.0
        self.status = "ready - choose a policy and press Start"
        self.worker = Worker()
        self.history: List[GenerationRecord] = []
        self.ga_result: Optional[GAResult] = None
        self.compare_table: Optional[Dict[str, Dict]] = None
        self.gen_table: Optional[Dict[str, Dict]] = None
        self.trajectories: Dict[str, List[Position]] = {}
        self.plot_surface: Optional[pygame.Surface] = None
        self.plot_dirty = True
        self.last_plot_time = 0.0
        self.score_overlay: Dict = {}
        self.panel_view = "charts"  # "charts" | "table" (right-hand panel)
        self.world: GridWorld = self.current_scenario().world()
        self.agent: Optional[Agent] = None
        self.quit = False
        self._build_buttons()
        self.reset_episode()

    # ---------------------------------------------------------------- setup
    def _build_buttons(self) -> None:
        self.buttons: List[Button] = [
            Button("Start", self.toggle_run, "space", 80),
            Button("Step", self.step_once, "n", 70),
            Button("Reset", self.reset_episode, "r", 70),
            Button("Speed -", self.speed_down, "-", 70),
            Button("Speed +", self.speed_up, "=", 70),
            Button("Policy", self.cycle_policy, "p", 104),
            Button("Map >", self.next_map, "m", 70),
            Button("Difficulty", self.cycle_difficulty, "d", 90),
            Button("Energy", self.cycle_energy, "g", 76),
            Button("Evolve", self.start_ga, "e", 70),
            Button("Stop GA", self.stop_ga, "s", 70),
            Button("Compare", self.start_compare, "c", 80),
            Button("Eval test", self.start_generalisation, "t", 78),
            Button("Save best", self.save_best, "w", 80),
            Button("View", self.toggle_view, "v", 76),
        ]
        x, y = 12, self.HEIGHT - 42
        for b in self.buttons:
            b.rect.topleft = (x, y)
            x += b.width + 6

    def current_scenario(self) -> Scenario:
        scen = self.sets[self.scenario_split]
        return scen[self.scenario_idx % len(scen)]

    def current_policy_name(self) -> str:
        return POLICY_CHOICES[self.policy_idx]

    def make_policy(self, name: str) -> Policy:
        if name == "evolved":
            if self.best_chromosome is None:
                raise ValueError("no evolved chromosome yet - run Evolve first")
            pol = EvolvedPolicy(self.best_chromosome, self.cfg.policy)
            pol.name = "evolved"
            return pol
        return make_baseline(name, seed=self.scenario_idx)

    # ------------------------------------------------------------- actions
    def reset_episode(self) -> None:
        self.world = self.current_scenario().world()
        name = self.current_policy_name()
        if name == "evolved" and self.best_chromosome is None:
            self.policy_idx = 1
            name = self.current_policy_name()
        self.agent = Agent(self.world, self.make_policy(name), self.cfg.policy.use_safety_rules)
        self.running = False
        self.score_overlay = {}
        self.status = f"map {self.current_scenario().id}: {name} ready"

    def toggle_run(self) -> None:
        if self.world.done:
            self.reset_episode()
        self.running = not self.running

    def step_once(self) -> None:
        self.running = False
        self._advance()

    def _advance(self) -> None:
        if self.world.done or self.agent is None:
            self.running = False
            return
        state = build_state(self.world)
        cands = self.agent.candidate_actions()
        scores = self.agent.policy.action_scores(self.world, state, cands)
        self.score_overlay = scores or {}
        res = self.agent.act()
        if res.done:
            self.running = False
            self.status = f"episode finished: {res.outcome} in {self.world.steps} steps"

    def speed_up(self) -> None:
        self.speed_idx = min(len(SPEEDS) - 1, self.speed_idx + 1)

    def speed_down(self) -> None:
        self.speed_idx = max(0, self.speed_idx - 1)

    def cycle_policy(self) -> None:
        n = len(POLICY_CHOICES)
        self.policy_idx = (self.policy_idx + 1) % n
        if self.current_policy_name() == "evolved" and self.best_chromosome is None:
            self.policy_idx = (self.policy_idx + 1) % n
        self.reset_episode()

    def next_map(self) -> None:
        self.scenario_idx = (self.scenario_idx + 1) % len(self.sets[self.scenario_split])
        self.trajectories = {}
        self.reset_episode()

    def _apply_env(self, keep_map: bool = False) -> None:
        """Rebuild the config from the current difficulty and energy factor.
        Start energy does not affect map generation, so the maps stay the same."""
        base = env_config_for_difficulty(DIFFICULTIES[self.difficulty_idx])
        start = max(1, int(round(base.start_energy * ENERGY_FACTORS[self.energy_idx])))
        self.cfg = self.cfg.with_difficulty(DIFFICULTIES[self.difficulty_idx], start_energy=start)
        self.sets = make_scenario_sets(self.cfg)
        if not keep_map:
            self.scenario_idx = 0
        self.trajectories = {}
        self.compare_table = None
        self.gen_table = None
        self.plot_dirty = True
        self.reset_episode()

    def cycle_energy(self) -> None:
        """Cycle the starting energy: 100 % -> 70 % -> 50 % of the preset."""
        if self.worker.busy:
            self.status = "cannot change energy while a job is running"
            return
        self.energy_idx = (self.energy_idx + 1) % len(ENERGY_FACTORS)
        self._apply_env(keep_map=True)
        self.status = f"start energy {self.cfg.env.start_energy} ({int(ENERGY_FACTORS[self.energy_idx] * 100)} % of preset)"

    def cycle_difficulty(self) -> None:
        if self.worker.busy:
            self.status = "cannot change difficulty while a job is running"
            return
        self.difficulty_idx = (self.difficulty_idx + 1) % len(DIFFICULTIES)
        self._apply_env()

    def toggle_view(self) -> None:
        """Switch the right-hand panel between the charts and the comparison table."""
        self.panel_view = "table" if self.panel_view == "charts" else "charts"
        if self.panel_view == "table" and self.compare_table is None:
            self.status = "no comparison yet - press Compare"

    def start_ga(self) -> None:
        if self.worker.busy:
            self.status = "worker busy"
            return
        self.history = []
        self.ga_result = None
        self.mode = "evolve"
        self.panel_view = "charts"
        self.plot_dirty = True
        if self.worker.start_ga(self.cfg, [s.seed for s in self.sets["train"]]):
            self.status = "evolving..."

    def stop_ga(self) -> None:
        if self.worker.busy:
            self.worker.stop()
            self.status = "stopping after this generation"

    def start_compare(self) -> None:
        if self.worker.busy:
            self.status = "worker busy"
            return
        self.mode = "compare"
        # trajectories on the current map (fast, synchronous)
        self.trajectories = {}
        for name in POLICY_CHOICES:
            if name == "evolved" and self.best_chromosome is None:
                continue
            w = self.current_scenario().world()
            try:
                Agent(w, self.make_policy(name), self.cfg.policy.use_safety_rules).run()
            except Exception as exc:  # noqa: BLE001
                self.status = f"{name} failed: {exc}"
            self.trajectories[name] = list(w.stats.trajectory)
        self.worker.start_compare(self.cfg, [s.seed for s in self.sets["test"]], self.best_chromosome)

    def start_generalisation(self) -> None:
        if self.best_chromosome is None:
            self.status = "evolve (or load) a chromosome first"
            return
        if self.worker.busy:
            self.status = "worker busy"
            return
        self.worker.start_generalisation(self.cfg, self.best_chromosome)

    def save_best(self) -> None:
        if self.best_chromosome is None:
            self.status = "nothing to save yet"
            return
        path = f"results/gui_best_{int(time.time())}.json"
        save_chromosome(self.best_chromosome, path, {"difficulty": DIFFICULTIES[self.difficulty_idx],
                                                     "train_fitness": self.best_record.best_fitness if self.best_record else None})
        self.status = f"saved {path}"

    # --------------------------------------------------------- worker poll
    def poll_worker(self) -> None:
        try:
            while True:
                kind, payload = self.worker.get_nowait()
                if kind in ("ga_done", "compare_done", "eval_done", "error"):
                    self.worker.finish()
                if kind == "progress":
                    self.status = str(payload)
                elif kind == "generation":
                    rec: GenerationRecord = payload
                    self.history.append(rec)
                    if self.best_record is None or rec.best_fitness > self.best_record.best_fitness or len(self.history) == 1:
                        self.best_record = rec
                        self.best_chromosome = rec.best_chromosome.copy()
                        self.policy_idx = 0
                        self.scenario_split = "train"
                        self.reset_episode()
                        self.running = True
                    self.status = f"generation {rec.generation}: best {rec.best_fitness:.1f}, mean {rec.mean_fitness:.1f}"
                    self.plot_dirty = True
                elif kind == "ga_done":
                    self.ga_result = payload
                    self.best_chromosome = payload.best_chromosome.copy()
                    self.status = f"GA finished ({payload.stop_reason}): best {payload.best_fitness.value:.1f} after {payload.evaluations} evaluations"
                    self.scenario_split = "test"
                    self.policy_idx = 0
                    self.reset_episode()
                    self.plot_dirty = True
                elif kind == "compare_done":
                    self.compare_table = payload
                    self.panel_view = "table"
                    self.status = "comparison finished - press View (v) to switch between table and charts"
                    self.plot_dirty = True
                elif kind == "eval_done":
                    self.gen_table = payload
                    self.status = "generalisation evaluation finished"
                    self.plot_dirty = True
                elif kind == "error":
                    self.status = "worker error: " + str(payload).strip().splitlines()[-1]
        except queue.Empty:
            pass

    # ----------------------------------------------------------------- loop
    def tick(self) -> None:
        self.poll_worker()
        now = time.perf_counter()
        if self.running and now - self.last_step_time >= 1.0 / SPEEDS[self.speed_idx]:
            self.last_step_time = now
            self._advance()
        if self.plot_dirty and now - self.last_plot_time > 0.5:
            self._render_plot()
        self.render()

    def run(self) -> None:
        while not self.quit:
            for ev in pygame.event.get():
                self.handle_event(ev)
            self.tick()
            self.clock.tick(60)
        self.worker.shutdown()
        pygame.quit()

    def handle_event(self, ev: pygame.event.Event) -> None:
        if ev.type == pygame.QUIT:
            self.quit = True
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            for b in self.buttons:
                if b.handle(ev.pos):
                    break
        elif ev.type == pygame.KEYDOWN:
            key = pygame.key.name(ev.key)
            if key == "escape":
                self.quit = True
            for b in self.buttons:
                if b.hotkey == key:
                    b.callback()

    # -------------------------------------------------------------- drawing
    def _render_plot(self) -> None:
        self.last_plot_time = time.perf_counter()
        self.plot_dirty = False
        hist = self.history
        if len(hist) > 400:  # keep plotting cheap for very long runs
            stride = -(-len(hist) // 400)
            hist = hist[::stride] + [hist[-1]]
        fig = dashboard_figure(hist, self.compare_table, self.gen_table, size=(6.2, 4.1), dpi=100)
        w, h, buf = figure_to_rgb(fig)
        self.plot_surface = pygame.image.frombuffer(buf, (w, h), "RGBA").convert()

    def render(self) -> None:
        self.screen.fill(BG)
        self.draw_grid(pygame.Rect(12, 12, 620, 620))
        self.draw_stats(pygame.Rect(644, 12, 624, 250))
        self.draw_panel(pygame.Rect(644, 272, 624, 420))
        self.draw_buttons()
        pygame.display.flip()

    def draw_grid(self, area: pygame.Rect) -> None:
        pygame.draw.rect(self.screen, PANEL, area, border_radius=6)
        w, h = self.world.width, self.world.height
        cell = min((area.width - 16) // w, (area.height - 16) // h)
        ox = area.x + (area.width - cell * w) // 2
        oy = area.y + (area.height - cell * h) // 2
        for r in range(h):
            for c in range(w):
                col = CELL_COLORS[self.world.cell((r, c))]
                rect = pygame.Rect(ox + c * cell, oy + r * cell, cell - 1, cell - 1)
                pygame.draw.rect(self.screen, col, rect)
                if (r, c) in self.world.visit_counts and self.world.cell((r, c)) != Cell.WALL:
                    pygame.draw.rect(self.screen, (80, 88, 110), rect, 2)
        # trajectories in compare mode
        if self.mode == "compare" and self.trajectories:
            for k, (name, traj) in enumerate(self.trajectories.items()):
                col = POLICY_COLORS.get(name, TEXT)
                off = (k - len(self.trajectories) / 2) * 3  # small offset so overlapping paths stay visible
                pts = [(ox + c * cell + cell // 2 + off, oy + r * cell + cell // 2 + off) for r, c in traj]
                if len(pts) > 1:
                    pygame.draw.lines(self.screen, col, False, pts, 2)
        # start / goal
        for pos, col, label in ((self.world.start, (120, 200, 255), "S"), (self.world.goal, (255, 215, 90), "G")):
            rect = pygame.Rect(ox + pos[1] * cell, oy + pos[0] * cell, cell - 1, cell - 1)
            pygame.draw.rect(self.screen, col, rect, 3)
            t = self.font_small.render(label, True, col)
            self.screen.blit(t, t.get_rect(center=rect.center))
        # action scores overlay
        for action, score in self.score_overlay.items():
            dr, dc = action.delta
            r, c = self.world.position[0] + dr, self.world.position[1] + dc
            if self.world.map.in_bounds((r, c)):
                t = self.font_small.render(f"{score:+.2f}", True, (255, 255, 255))
                self.screen.blit(t, (ox + c * cell + 2, oy + r * cell + 2))
        # agent
        pr, pc = self.world.position
        center = (ox + pc * cell + cell // 2, oy + pr * cell + cell // 2)
        colour = GOOD if not self.world.done else (BAD if self.world.outcome != "success" else (255, 215, 90))
        pygame.draw.circle(self.screen, colour, center, max(4, cell // 3))
        pygame.draw.circle(self.screen, (10, 10, 10), center, max(4, cell // 3), 2)
        # legend
        lx, ly = area.x + 8, area.bottom - 16
        for cell_t, name in ((Cell.ENERGY, "energy"), (Cell.HAZARD, "hazard"), (Cell.ROUGH, "rough"), (Cell.WALL, "wall")):
            pygame.draw.rect(self.screen, CELL_COLORS[cell_t], (lx, ly, 12, 12))
            t = self.font_small.render(name, True, MUTED)
            self.screen.blit(t, (lx + 16, ly - 1))
            lx += 32 + t.get_width()

    def _bar(self, rect: pygame.Rect, frac: float, col: Tuple[int, int, int], label: str) -> None:
        pygame.draw.rect(self.screen, (50, 54, 64), rect, border_radius=4)
        fill = rect.copy()
        fill.width = int(rect.width * max(0.0, min(1.0, frac)))
        pygame.draw.rect(self.screen, col, fill, border_radius=4)
        t = self.font_small.render(label, True, TEXT)
        self.screen.blit(t, (rect.x + 6, rect.y + 2))

    def draw_stats(self, area: pygame.Rect) -> None:
        pygame.draw.rect(self.screen, PANEL, area, border_radius=6)
        x, y = area.x + 12, area.y + 10
        energy_tag = "" if self.energy_idx == 0 else f"  |  energy {int(ENERGY_FACTORS[self.energy_idx] * 100)} %"
        title = self.font_big.render(f"{self.mode.upper()}  |  {DIFFICULTIES[self.difficulty_idx]}{energy_tag}  |  map {self.current_scenario().id}", True, TEXT)
        self.screen.blit(title, (x, y))
        y += 30
        w = self.world
        lines = [
            f"policy: {self.agent.policy.name if self.agent else '-'}     step {w.steps}/{w.max_steps}     "
            f"speed {SPEEDS[self.speed_idx]} steps/s     {'RUNNING' if self.running else 'paused'}",
            f"outcome: {w.outcome or 'in progress'}   resources {w.stats.resources_collected}/{w.stats.resources_total}"
            f"   damage {w.stats.damage_taken}   revisits {w.stats.revisits}",
        ]
        for ln in lines:
            self.screen.blit(self.font.render(ln, True, TEXT), (x, y))
            y += 20
        self._bar(pygame.Rect(x, y, 290, 18), w.energy / w.config.max_energy, GOOD, f"energy {w.energy}/{w.config.max_energy}")
        self._bar(pygame.Rect(x + 300, y, 290, 18), w.health / w.config.max_health, BAD, f"health {w.health}/{w.config.max_health}")
        y += 28
        if self.history:
            rec = self.history[-1]
            ga = self.cfg.ga
            lines = [
                f"GA: gen {rec.generation + 1}/{ga.generations}  pop {ga.population_size}  evals {rec.evaluations}"
                f"  {rec.runtime_s:.0f}s   {'running' if self.worker.busy else 'done'}",
                f"best fitness {rec.best_fitness:.1f}   mean {rec.mean_fitness:.1f} ± {rec.std_fitness:.1f}"
                f"   best success {rec.best_success_rate:.2f}   diversity {rec.diversity:.3f}",
            ]
            for ln in lines:
                self.screen.blit(self.font.render(ln, True, TEXT), (x, y))
                y += 20
        if self.best_chromosome is not None:
            short = ("goal", "resource", "hazard", "move", "revisit", "mobility")
            genes = "  ".join(f"{n}={v:.2f}" for n, v in zip(short, self.best_chromosome))
            self.screen.blit(self.font_small.render("best chromosome: " + genes, True, ACCENT), (x, y))
            y += 18
        self.screen.blit(self.font_small.render(self.status[:110], True, WARN), (x, area.bottom - 20))

    def draw_panel(self, area: pygame.Rect) -> None:
        pygame.draw.rect(self.screen, PANEL, area, border_radius=6)
        if self.panel_view == "table" and self.compare_table:
            self.draw_table(area, self.compare_table, "Held-out test maps (mean over maps, 95% CI)")
            return
        if self.plot_surface is not None:
            self.screen.blit(self.plot_surface, (area.x + 2, area.y + 2))
        else:
            t = self.font.render("Run Evolve to see fitness / success / efficiency charts", True, MUTED)
            self.screen.blit(t, (area.x + 12, area.y + 12))

    def draw_table(self, area: pygame.Rect, table: Dict[str, Dict], title: str) -> None:
        x, y = area.x + 12, area.y + 10
        self.screen.blit(self.font.render(title, True, TEXT), (x, y))
        y += 26
        header = f"{'policy':14s} {'success':>18s} {'fitness':>22s} {'steps':>6s} {'energy':>7s} {'damage':>7s} {'res':>5s}"
        self.screen.blit(self.font_mono.render(header, True, MUTED), (x, y))
        y += 18
        for name, t in table.items():
            s, f = t["success_rate"], t["fitness"]
            line = (f"{name:14s} {s['mean']:.2f} [{s['ci95_low']:.2f},{s['ci95_high']:.2f}]"
                    f"   {f['mean']:6.1f} [{f['ci95_low']:6.1f},{f['ci95_high']:6.1f}]"
                    f" {t['mean_steps']:6.1f} {t['mean_remaining_energy']:7.1f} {t['mean_damage']:7.2f} {t['mean_resource_fraction']:5.2f}")
            col = POLICY_COLORS.get(name, TEXT)
            self.screen.blit(self.font_mono.render(line, True, col), (x, y))
            y += 18
        y += 8
        for name, col in POLICY_COLORS.items():
            if name in self.trajectories:
                pygame.draw.line(self.screen, col, (x, y + 7), (x + 24, y + 7), 3)
                self.screen.blit(self.font_small.render(f"{name} trajectory on current map", True, col), (x + 30, y))
                y += 16

    def draw_buttons(self) -> None:
        busy = self.worker.busy
        for b in self.buttons:
            if b.label in ("Start", "Pause", "Restart"):
                b.label = "Pause" if self.running else ("Restart" if self.world.done else "Start")
            if b.label == "Policy" or b.label.startswith("Policy:"):
                b.label = f"Policy: {self.current_policy_name()[:10]}"
            if b.label.startswith("View"):
                b.label = "View: table" if self.panel_view == "charts" else "View: charts"
            b.enabled = not (busy and b.label in ("Evolve", "Compare", "Eval test", "Difficulty", "Energy"))
            b.active = (b.label == "Stop GA" and busy)
            b.draw(self.screen, self.font_small)


def main(argv=None) -> int:
    import argparse
    import os

    p = argparse.ArgumentParser(description="PROJECT EVOLVE desktop simulator")
    p.add_argument("--chromosome", help="JSON chromosome to load as the evolved policy")
    p.add_argument("--difficulty", choices=DIFFICULTIES, default="medium")
    p.add_argument("--map-seed", type=int, help="start on this test-map seed (e.g. 3059)")
    p.add_argument("--energy", type=float, choices=ENERGY_FACTORS, default=1.0,
                   help="start-energy multiplier (1.0, 0.7 or 0.5)")
    p.add_argument("--headless", action="store_true", help="dummy video driver (smoke test)")
    args = p.parse_args(argv)
    if args.headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    cfg = ExperimentConfig(name="gui").with_difficulty(args.difficulty)
    app = App(cfg, args.chromosome, headless=args.headless)
    if args.energy != 1.0:
        app.energy_idx = ENERGY_FACTORS.index(args.energy)
        app._apply_env()
    if args.map_seed is not None:
        seeds = [s.seed for s in app.sets["test"]]
        if args.map_seed in seeds:
            app.scenario_idx = seeds.index(args.map_seed)
            app.reset_episode()
        else:
            print(f"map seed {args.map_seed} is not a test map; test seeds are {seeds[0]}..{seeds[-1]}")
    if args.headless:
        for _ in range(3):
            app.tick()
        pygame.quit()
        print("headless GUI smoke test OK")
        return 0
    app.run()
    return 0