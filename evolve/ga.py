"""Custom genetic algorithm (no GA library).

The GA is independent of the simulator: it optimises an arbitrary
``evaluate(chromosome) -> AggregateFitness`` callable over real-valued
chromosomes bounded by ``[low, high]``.  Every operator is a pure function
of its inputs and an explicit ``numpy.random.Generator`` so runs are
reproducible from a single seed.

Generation loop
---------------
1. evaluate every individual (cached fitness for unchanged elites);
2. copy the ``elitism`` best individuals unchanged into the next population;
3. fill the remaining slots: pick two parents by tournament selection,
   apply crossover with probability ``crossover_prob``, then bounded
   per-gene Gaussian mutation with probability ``mutation_prob``;
4. generational replacement (elites + offspring, size preserved);
5. stop when ``generations`` is reached, ``patience`` generations pass
   without improvement of the best key, or ``target_fitness`` is hit.

Diversity is tracked per generation as the mean pairwise Euclidean
distance between chromosomes divided by the diameter of the gene box, so
``0`` means a collapsed population and values near ``0.4`` a roughly
uniform one.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import GAConfig
from .fitness import AggregateFitness

EvaluateFn = Callable[[np.ndarray], AggregateFitness]
GenerationCallback = Callable[["GenerationRecord"], None]


class GAError(RuntimeError):
    """Raised for inconsistent GA state."""


# --------------------------------------------------------------- operators
def init_population(size: int, n_genes: int, low: float, high: float, rng: np.random.Generator) -> np.ndarray:
    """Uniformly random population inside the gene box."""
    return rng.uniform(low, high, size=(size, n_genes))


def tournament_select(population: np.ndarray, keys: Sequence[Tuple[float, ...]], k: int,
                      rng: np.random.Generator) -> int:
    """Return the index of the best of ``k`` individuals sampled without replacement."""
    n = len(population)
    if not 1 <= k <= n:
        raise GAError("tournament size must be in [1, population size]")
    idx = rng.choice(n, size=k, replace=False)
    best = idx[0]
    for i in idx[1:]:
        if keys[i] > keys[best]:
            best = i
    return int(best)


def crossover_uniform(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    mask = rng.random(a.shape[0]) < 0.5
    c1 = np.where(mask, a, b)
    c2 = np.where(mask, b, a)
    return c1.copy(), c2.copy()


def crossover_one_point(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    point = int(rng.integers(1, a.shape[0]))  # 1..n-1
    c1 = np.concatenate([a[:point], b[point:]])
    c2 = np.concatenate([b[:point], a[point:]])
    return c1, c2


def crossover_arithmetic(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Whole-arithmetic (blend) crossover with a random mixing weight."""
    w = float(rng.random())
    return w * a + (1 - w) * b, (1 - w) * a + w * b


CROSSOVERS = {"uniform": crossover_uniform, "one_point": crossover_one_point, "arithmetic": crossover_arithmetic}


def crossover(a: np.ndarray, b: np.ndarray, kind: str, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    if kind not in CROSSOVERS:
        raise GAError(f"unknown crossover {kind!r}")
    return CROSSOVERS[kind](a, b, rng)


def mutate(chrom: np.ndarray, prob: float, sigma: float, low: float, high: float,
           rng: np.random.Generator) -> np.ndarray:
    """Per-gene Gaussian mutation, clipped to ``[low, high]``."""
    out = chrom.copy()
    mask = rng.random(out.shape[0]) < prob
    if mask.any():
        out[mask] += rng.normal(0.0, sigma, size=int(mask.sum()))
        out = np.clip(out, low, high)
    return out


def select_elites(population: np.ndarray, keys: Sequence[Tuple[float, ...]], n: int) -> List[int]:
    """Indices of the ``n`` best individuals (stable order for ties)."""
    order = sorted(range(len(population)), key=lambda i: keys[i], reverse=True)
    return order[:n]


def population_diversity(population: np.ndarray, low: float, high: float) -> float:
    """Mean pairwise Euclidean distance normalised by the gene-box diameter."""
    n, g = population.shape
    if n < 2:
        return 0.0
    diam = float(np.sqrt(g) * (high - low))
    diffs = population[:, None, :] - population[None, :, :]
    dists = np.sqrt((diffs ** 2).sum(-1))
    iu = np.triu_indices(n, k=1)
    return float(dists[iu].mean() / diam) if diam > 0 else 0.0


# ------------------------------------------------------------------ records
@dataclass
class GenerationRecord:
    generation: int
    best_fitness: float
    mean_fitness: float
    std_fitness: float
    median_fitness: float
    best_success_rate: float
    mean_success_rate: float
    diversity: float
    best_chromosome: np.ndarray
    best_components: Dict[str, float]
    evaluations: int  # cumulative
    runtime_s: float  # cumulative

    def to_dict(self) -> Dict[str, object]:
        d = {
            "generation": self.generation,
            "best_fitness": self.best_fitness,
            "mean_fitness": self.mean_fitness,
            "std_fitness": self.std_fitness,
            "median_fitness": self.median_fitness,
            "best_success_rate": self.best_success_rate,
            "mean_success_rate": self.mean_success_rate,
            "diversity": self.diversity,
            "evaluations": self.evaluations,
            "runtime_s": self.runtime_s,
        }
        for i, v in enumerate(self.best_chromosome):
            d[f"gene_{i}"] = float(v)
        for k, v in self.best_components.items():
            d[f"best_{k}"] = float(v)
        return d


@dataclass
class GAResult:
    best_chromosome: np.ndarray
    best_fitness: AggregateFitness
    history: List[GenerationRecord]
    final_population: np.ndarray
    evaluations: int
    runtime_s: float
    stop_reason: str
    config: GAConfig

    def to_dict(self) -> Dict[str, object]:
        return {
            "best_chromosome": [float(x) for x in self.best_chromosome],
            "best_fitness": self.best_fitness.value,
            "best_components": self.best_fitness.components,
            "generations_run": len(self.history),
            "evaluations": self.evaluations,
            "runtime_s": self.runtime_s,
            "stop_reason": self.stop_reason,
            "config": self.config.to_dict(),
            "history": [h.to_dict() for h in self.history],
        }


# --------------------------------------------------------------------- GA
class GeneticAlgorithm:
    """Generational GA with elitism, tournament selection and bounded mutation.

    ``disable_crossover`` / ``disable_mutation`` / ``disable_elitism`` exist
    for the ablation study; they are equivalent to setting the respective
    probability or count to zero.
    """

    def __init__(self, config: GAConfig, evaluate: EvaluateFn, n_genes: int, low: float, high: float,
                 disable_crossover: bool = False, disable_mutation: bool = False,
                 disable_elitism: bool = False) -> None:
        self.config = config
        self.evaluate = evaluate
        self.n_genes = n_genes
        self.low, self.high = low, high
        self.crossover_prob = 0.0 if disable_crossover else config.crossover_prob
        self.mutation_prob = 0.0 if disable_mutation else config.mutation_prob
        self.elitism = 0 if disable_elitism else config.elitism
        self.rng = np.random.default_rng(config.seed)
        self.evaluations = 0

    def _evaluate_population(self, population: np.ndarray, cache: Dict[bytes, AggregateFitness]) -> List[AggregateFitness]:
        out: List[AggregateFitness] = []
        for chrom in population:
            key = chrom.tobytes()
            if key not in cache:
                cache[key] = self.evaluate(chrom)
                self.evaluations += 1
            out.append(cache[key])
        return out

    def run(self, callback: Optional[GenerationCallback] = None,
            stop_event: Optional[threading.Event] = None) -> GAResult:
        cfg = self.config
        t0 = time.perf_counter()
        population = init_population(cfg.population_size, self.n_genes, self.low, self.high, self.rng)
        history: List[GenerationRecord] = []
        best_key: Optional[Tuple[float, ...]] = None
        best_chrom: Optional[np.ndarray] = None
        best_fit: Optional[AggregateFitness] = None
        stale = 0
        stop_reason = "generations"
        for gen in range(cfg.generations):
            cache: Dict[bytes, AggregateFitness] = {}
            fits = self._evaluate_population(population, cache)
            keys = [f.key for f in fits]
            values = np.array([f.value for f in fits])
            gen_best = int(max(range(len(keys)), key=lambda i: keys[i]))
            improved = best_key is None or keys[gen_best] > best_key
            if improved:
                best_key, best_chrom, best_fit = keys[gen_best], population[gen_best].copy(), fits[gen_best]
                stale = 0
            else:
                stale += 1
            rec = GenerationRecord(
                generation=gen,
                best_fitness=float(values[gen_best]),
                mean_fitness=float(values.mean()),
                std_fitness=float(values.std()),
                median_fitness=float(np.median(values)),
                best_success_rate=fits[gen_best].success_rate,
                mean_success_rate=float(np.mean([f.success_rate for f in fits])),
                diversity=population_diversity(population, self.low, self.high),
                best_chromosome=population[gen_best].copy(),
                best_components=dict(fits[gen_best].components),
                evaluations=self.evaluations,
                runtime_s=time.perf_counter() - t0,
            )
            history.append(rec)
            if callback is not None:
                callback(rec)
            if stop_event is not None and stop_event.is_set():
                stop_reason = "stopped"
                break
            if cfg.target_fitness is not None and rec.best_fitness >= cfg.target_fitness:
                stop_reason = "target_fitness"
                break
            if cfg.patience is not None and stale >= cfg.patience:
                stop_reason = "patience"
                break
            if gen == cfg.generations - 1:
                break
            population = self._next_generation(population, keys)
        assert best_chrom is not None and best_fit is not None
        return GAResult(best_chromosome=best_chrom, best_fitness=best_fit, history=history,
                        final_population=population, evaluations=self.evaluations,
                        runtime_s=time.perf_counter() - t0, stop_reason=stop_reason, config=cfg)

    def _next_generation(self, population: np.ndarray, keys: List[Tuple[float, ...]]) -> np.ndarray:
        cfg = self.config
        n = cfg.population_size
        new: List[np.ndarray] = [population[i].copy() for i in select_elites(population, keys, self.elitism)]
        while len(new) < n:
            i = tournament_select(population, keys, cfg.tournament_size, self.rng)
            j = tournament_select(population, keys, cfg.tournament_size, self.rng)
            a, b = population[i], population[j]
            if self.rng.random() < self.crossover_prob:
                c1, c2 = crossover(a, b, cfg.crossover_type, self.rng)
            else:
                c1, c2 = a.copy(), b.copy()
            for child in (c1, c2):
                if len(new) < n:
                    new.append(mutate(child, self.mutation_prob, cfg.mutation_sigma, self.low, self.high, self.rng))
        out = np.array(new)
        if out.shape != (n, self.n_genes):
            raise GAError("population size changed during replacement")
        return out


# ------------------------------------------------------------ random search
def random_search(evaluate: EvaluateFn, n_evaluations: int, n_genes: int, low: float, high: float,
                  seed: int, callback: Optional[Callable[[int, AggregateFitness], None]] = None) -> GAResult:
    """Uniform random search with the same evaluation budget as a GA run.

    Returns a :class:`GAResult` whose ``history`` holds one record per
    evaluation with the running best, so curves can be compared with the
    GA on the evaluation axis.
    """
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best: Optional[AggregateFitness] = None
    best_chrom: Optional[np.ndarray] = None
    history: List[GenerationRecord] = []
    samples = init_population(n_evaluations, n_genes, low, high, rng)
    for i, chrom in enumerate(samples):
        fit = evaluate(chrom)
        if best is None or fit.key > best.key:
            best, best_chrom = fit, chrom.copy()
        if callback is not None:
            callback(i, fit)
        history.append(GenerationRecord(
            generation=i, best_fitness=best.value, mean_fitness=fit.value, std_fitness=0.0,
            median_fitness=fit.value, best_success_rate=best.success_rate, mean_success_rate=fit.success_rate,
            diversity=0.0, best_chromosome=best_chrom.copy(), best_components=dict(best.components),
            evaluations=i + 1, runtime_s=time.perf_counter() - t0))
    assert best is not None and best_chrom is not None
    cfg = GAConfig(population_size=max(2, n_evaluations), generations=1, seed=seed,
                   tournament_size=1, elitism=0)
    return GAResult(best_chromosome=best_chrom, best_fitness=best, history=history, final_population=samples,
                    evaluations=n_evaluations, runtime_s=time.perf_counter() - t0, stop_reason="budget", config=cfg)
