"""Background worker **process** for long jobs (GA training, batch evaluation).

The GUI never runs an evolution itself: it starts a job in a separate
process and polls ``messages`` (a ``multiprocessing.Queue``) every frame.
A process rather than a thread is used because the GA is CPU-bound pure
Python; in a thread it would starve the render loop through GIL contention.

Messages are ``(kind, payload)`` tuples:

* ``("progress", str)``                 free-text status
* ``("generation", GenerationRecord)``  one GA generation finished
* ``("ga_done", GAResult)``
* ``("compare_done", dict)``            policy table from a batch comparison
* ``("eval_done", dict)``               generalisation table (train/val/test)
* ``("error", str)``

Job functions are module-level so they can be pickled under the ``spawn``
start method (macOS / Windows); the child only imports the headless
``evolve`` modules, never Pygame.
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import traceback
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..config import ExperimentConfig
from ..evaluation import evaluate_policy, make_evaluator, make_scenario_sets, make_scenarios
from ..experiments import baseline_episodes, policy_table
from ..ga import GeneticAlgorithm
from ..policy import N_GENES, EvolvedPolicy


# ------------------------------------------------------------------ jobs
def _run_job(q, name: str, *args) -> None:
    """Entry point of the child process: dispatch by name, report errors."""
    try:
        JOBS[name](q, *args)
    except Exception:  # noqa: BLE001
        q.put(("error", traceback.format_exc(limit=4)))


def _ga_job(q, stop_event, cfg_dict: Dict[str, Any], seeds: List[int]) -> None:
    cfg = ExperimentConfig.from_dict(cfg_dict)
    train = make_scenarios(seeds, cfg.env, "train")
    q.put(("progress", f"GA: {cfg.ga.population_size} x {cfg.ga.generations} on {len(train)} maps"))
    evaluate = make_evaluator(train, cfg.policy, cfg.fitness)
    ga = GeneticAlgorithm(cfg.ga, evaluate, N_GENES, cfg.policy.gene_low, cfg.policy.gene_high)
    res = ga.run(callback=lambda rec: q.put(("generation", rec)), stop_event=stop_event)
    q.put(("ga_done", res))


def _compare_job(q, cfg_dict: Dict[str, Any], seeds: List[int], chromosome: Optional[List[float]]) -> None:
    cfg = ExperimentConfig.from_dict(cfg_dict)
    scenarios = make_scenarios(seeds, cfg.env, "test")
    q.put(("progress", f"comparing on {len(scenarios)} maps"))
    rows = baseline_episodes(scenarios, cfg)
    if chromosome is not None:
        pol = EvolvedPolicy(np.asarray(chromosome, dtype=float), cfg.policy)
        pol.name = "evolved"
        results, _ = evaluate_policy(pol, scenarios, cfg.fitness, cfg.policy.use_safety_rules)
        for r in results:
            row = r.to_row()
            row["ga_seed"], row["variant"] = -1, "gui"
            rows.append(row)
    q.put(("compare_done", policy_table(rows)))


def _generalisation_job(q, cfg_dict: Dict[str, Any], chromosome: List[float]) -> None:
    cfg = ExperimentConfig.from_dict(cfg_dict)
    sets = make_scenario_sets(cfg)
    rows = []
    for split in ("train", "val", "test"):
        q.put(("progress", f"evaluating evolved policy on {split}"))
        pol = EvolvedPolicy(np.asarray(chromosome, dtype=float), cfg.policy)
        pol.name = f"ga@{split}"
        results, _ = evaluate_policy(pol, sets[split], cfg.fitness, cfg.policy.use_safety_rules)
        rows += [r.to_row() for r in results]
    q.put(("eval_done", policy_table(rows)))


JOBS = {"ga": _ga_job, "compare": _compare_job, "generalisation": _generalisation_job}


# ---------------------------------------------------------------- worker
class Worker:
    def __init__(self, start_method: str = "spawn") -> None:
        self.ctx = mp.get_context(start_method)
        self.messages = self.ctx.Queue()
        self.stop_event = self.ctx.Event()
        self.process: Optional[mp.process.BaseProcess] = None

    @property
    def busy(self) -> bool:
        return self.process is not None and self.process.is_alive()

    def _start(self, name: str, *args) -> bool:
        if self.busy:
            return False
        self.stop_event.clear()
        self.process = self.ctx.Process(target=_run_job, args=(self.messages, name, *args), daemon=True)
        self.process.start()
        return True

    def stop(self) -> None:
        """Ask the GA to stop after the current generation."""
        self.stop_event.set()

    def shutdown(self) -> None:
        """Terminate any running job (used when the app closes)."""
        self.stop_event.set()
        if self.busy and self.process is not None:
            self.process.terminate()
            self.process.join(timeout=2)

    def finish(self, timeout: float = 5.0) -> None:
        """Join the job process once its final message has been received."""
        if self.process is not None:
            self.process.join(timeout=timeout)

    def get_nowait(self):
        return self.messages.get_nowait()

    # ---------------------------------------------------------------- jobs
    def start_ga(self, cfg: ExperimentConfig, train_seeds: Sequence[int]) -> bool:
        return self._start("ga", self.stop_event, cfg.to_dict(), list(train_seeds))

    def start_compare(self, cfg: ExperimentConfig, test_seeds: Sequence[int],
                      chromosome: Optional[np.ndarray]) -> bool:
        chrom = None if chromosome is None else [float(x) for x in chromosome]
        return self._start("compare", cfg.to_dict(), list(test_seeds), chrom)

    def start_generalisation(self, cfg: ExperimentConfig, chromosome: np.ndarray) -> bool:
        return self._start("generalisation", cfg.to_dict(), [float(x) for x in chromosome])


Empty = queue.Empty
