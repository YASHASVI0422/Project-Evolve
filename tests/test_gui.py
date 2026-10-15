"""Headless GUI tests (SDL dummy driver).  They exercise the real app code:
stepping the simulation, running the GA in the worker process, the comparison
and generalisation jobs, and rendering every panel."""
import dataclasses
import os
import time

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

pygame = pytest.importorskip("pygame")

from evolve.config import ExperimentConfig, GAConfig  # noqa: E402
from evolve.gui.app import App, SPEEDS  # noqa: E402
from tests.test_environment import small_config  # noqa: E402


def make_app() -> App:
    cfg = ExperimentConfig(name="gui_test", env=small_config(), n_train=2, n_val=2, n_test=2,
                           ga=GAConfig(population_size=6, generations=3, elitism=1, tournament_size=2))
    app = App(cfg, headless=True)
    # make the GA tiny regardless of the GUI defaults
    app.cfg = dataclasses.replace(app.cfg, ga=GAConfig(population_size=6, generations=3, elitism=1, tournament_size=2),
                                  n_train=2)
    return app


def pump(app: App, predicate, timeout: float = 60.0) -> None:
    t0 = time.time()
    while not predicate():
        app.tick()
        assert time.time() - t0 < timeout, "timed out waiting for the worker"


@pytest.fixture
def app():
    a = make_app()
    yield a
    a.worker.shutdown()
    pygame.quit()


def test_simulate_controls(app):
    app.render()
    assert app.world.steps == 0
    app.step_once()
    assert app.world.steps == 1
    app.toggle_run()
    assert app.running
    app.speed_idx = len(SPEEDS) - 1
    pump(app, lambda: app.world.done, timeout=30)
    assert not app.running and app.world.outcome in ("success", "dead", "energy_depleted", "timeout")
    app.reset_episode()
    assert app.world.steps == 0
    app.cycle_policy()
    app.next_map()
    app.render()


def test_evolve_compare_eval(app):
    app.start_ga()
    pump(app, lambda: app.ga_result is not None, timeout=120)
    assert len(app.history) == 3 and app.best_chromosome is not None
    assert app.plot_surface is not None
    app.start_compare()
    pump(app, lambda: app.compare_table is not None, timeout=120)
    assert {"evolved", "random", "fixed_rule", "astar_steps", "astar_survival"} <= set(app.compare_table)
    assert "evolved" in app.trajectories
    app.render()
    app.start_generalisation()
    pump(app, lambda: app.gen_table is not None, timeout=120)
    assert {"ga@train", "ga@val", "ga@test"} <= set(app.gen_table)
    app.plot_dirty = True
    app.last_plot_time = 0
    app.tick()
    app.cycle_difficulty()
    app.render()


def test_stop_ga(app):
    app.cfg = dataclasses.replace(app.cfg, ga=GAConfig(population_size=6, generations=100000, elitism=1, tournament_size=2))
    app.start_ga()
    pump(app, lambda: len(app.history) >= 1, timeout=60)
    app.stop_ga()
    pump(app, lambda: app.ga_result is not None, timeout=60)
    assert app.ga_result.stop_reason == "stopped"
