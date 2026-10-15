import threading

import numpy as np
import pytest

from evolve.config import ConfigError, GAConfig
from evolve.fitness import AggregateFitness
from evolve.ga import (GAError, GeneticAlgorithm, crossover, crossover_arithmetic, crossover_one_point,
                       crossover_uniform, init_population, mutate, population_diversity, random_search,
                       select_elites, tournament_select)

LOW, HIGH, N = 0.0, 1.0, 6


def sphere(chrom: np.ndarray) -> AggregateFitness:
    """Toy objective: maximised at the centre of the box."""
    v = -float(((chrom - 0.5) ** 2).sum())
    return AggregateFitness(value=v, key=(v,), components={"S": 0.0}, success_rate=0.0, n_episodes=1)


def test_init_population_shape_and_bounds():
    rng = np.random.default_rng(0)
    pop = init_population(20, N, LOW, HIGH, rng)
    assert pop.shape == (20, N) and pop.min() >= LOW and pop.max() <= HIGH


def test_tournament_selects_best_of_sample():
    rng = np.random.default_rng(1)
    pop = np.zeros((5, N))
    keys = [(0.0,), (5.0,), (1.0,), (3.0,), (2.0,)]
    assert tournament_select(pop, keys, 5, rng) == 1  # full tournament -> global best
    picks = {tournament_select(pop, keys, 2, rng) for _ in range(200)}
    assert 0 not in picks or len(picks) > 1  # the worst can only win if alone (k>=2 => never)
    assert 0 not in picks
    with pytest.raises(GAError):
        tournament_select(pop, keys, 6, rng)


def test_crossovers_preserve_genes_and_bounds():
    rng = np.random.default_rng(2)
    a, b = np.zeros(N), np.ones(N)
    for kind in ("uniform", "one_point", "arithmetic"):
        c1, c2 = crossover(a, b, kind, rng)
        assert c1.shape == (N,) and c2.shape == (N,)
        assert c1.min() >= 0 and c1.max() <= 1
        assert np.allclose(c1 + c2, 1.0)  # each gene comes from one parent or blends to 1
    c1, c2 = crossover_one_point(a, b, rng)
    assert c1[0] == 0 and c1[-1] == 1  # cut strictly inside
    c1, _ = crossover_uniform(a, b, rng)
    assert set(np.unique(c1)) <= {0.0, 1.0}
    c1, _ = crossover_arithmetic(a, b, rng)
    assert np.allclose(c1, c1[0])  # blend of constant parents is constant
    with pytest.raises(GAError):
        crossover(a, b, "nope", rng)


def test_mutation_is_bounded_and_respects_probability():
    rng = np.random.default_rng(3)
    chrom = np.full(N, 0.5)
    assert np.array_equal(mutate(chrom, 0.0, 1.0, LOW, HIGH, rng), chrom)
    m = mutate(chrom, 1.0, 100.0, LOW, HIGH, rng)
    assert m.min() >= LOW and m.max() <= HIGH and not np.array_equal(m, chrom)
    changed = sum(int(not np.array_equal(mutate(chrom, 0.2, 0.1, LOW, HIGH, rng), chrom)) for _ in range(300))
    assert 150 < changed < 290  # P(any change) = 1 - 0.8^6 ~ 0.74


def test_elitism_picks_best():
    pop = np.arange(5 * N, dtype=float).reshape(5, N)
    keys = [(1.0,), (9.0,), (3.0,), (9.0,), (0.0,)]
    assert select_elites(pop, keys, 2) == [1, 3]
    assert select_elites(pop, keys, 0) == []


def test_population_diversity():
    assert population_diversity(np.zeros((5, N)), LOW, HIGH) == 0.0
    corners = np.array([np.zeros(N), np.ones(N)])
    assert population_diversity(corners, LOW, HIGH) == pytest.approx(1.0)
    assert population_diversity(np.zeros((1, N)), LOW, HIGH) == 0.0


def test_ga_config_validation():
    with pytest.raises(ConfigError):
        GAConfig(population_size=1)
    with pytest.raises(ConfigError):
        GAConfig(elitism=10, population_size=10)
    with pytest.raises(ConfigError):
        GAConfig(tournament_size=11, population_size=10)


def test_ga_improves_and_is_reproducible():
    cfg = GAConfig(population_size=20, generations=15, seed=7, elitism=2)

    def run():
        return GeneticAlgorithm(cfg, sphere, N, LOW, HIGH).run()

    r1, r2 = run(), run()
    assert np.array_equal(r1.best_chromosome, r2.best_chromosome)
    assert r1.history[-1].best_fitness >= r1.history[0].best_fitness
    assert r1.best_fitness.value > -0.1
    assert len(r1.history) == 15 and r1.stop_reason == "generations"
    assert r1.final_population.shape == (20, N)
    assert r1.evaluations <= 20 * 15
    for h in r1.history:
        assert LOW <= h.best_chromosome.min() and h.best_chromosome.max() <= HIGH
        assert 0.0 <= h.diversity <= 1.0
    # best fitness is monotone with elitism
    bests = [h.best_fitness for h in r1.history]
    assert all(b >= a - 1e-12 for a, b in zip(bests, bests[1:]))


def test_ga_different_seed_differs():
    a = GeneticAlgorithm(GAConfig(population_size=10, generations=3, seed=1), sphere, N, LOW, HIGH).run()
    b = GeneticAlgorithm(GAConfig(population_size=10, generations=3, seed=2), sphere, N, LOW, HIGH).run()
    assert not np.array_equal(a.best_chromosome, b.best_chromosome)


def test_ga_stopping_criteria_and_stop_event():
    r = GeneticAlgorithm(GAConfig(population_size=10, generations=50, seed=1, target_fitness=-0.5),
                         sphere, N, LOW, HIGH).run()
    assert r.stop_reason == "target_fitness" and len(r.history) < 50
    r = GeneticAlgorithm(GAConfig(population_size=10, generations=50, seed=1, patience=2, mutation_prob=0.0,
                                  crossover_prob=0.0), sphere, N, LOW, HIGH).run()
    assert r.stop_reason == "patience"
    ev = threading.Event()
    ev.set()
    r = GeneticAlgorithm(GAConfig(population_size=10, generations=50, seed=1), sphere, N, LOW, HIGH).run(stop_event=ev)
    assert r.stop_reason == "stopped" and len(r.history) == 1


def test_ablation_flags():
    cfg = GAConfig(population_size=8, generations=4, seed=3)
    ga = GeneticAlgorithm(cfg, sphere, N, LOW, HIGH, disable_crossover=True, disable_mutation=True,
                          disable_elitism=True)
    assert ga.crossover_prob == 0 and ga.mutation_prob == 0 and ga.elitism == 0
    r = ga.run()
    assert r.final_population.shape == (8, N)


def test_random_search_budget():
    r = random_search(sphere, 30, N, LOW, HIGH, seed=4)
    assert r.evaluations == 30 and len(r.history) == 30
    bests = [h.best_fitness for h in r.history]
    assert all(b >= a for a, b in zip(bests, bests[1:]))
    r2 = random_search(sphere, 30, N, LOW, HIGH, seed=4)
    assert np.array_equal(r.best_chromosome, r2.best_chromosome)
