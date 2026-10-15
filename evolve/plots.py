"""Matplotlib charts for GA histories and experiment tables.

All functions draw on an ``Axes`` or ``Figure`` using the non-interactive
``Agg`` backend so they work headless and can be blitted into Pygame.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from .ga import GenerationRecord  # noqa: E402


def fitness_over_generations(history: Sequence[GenerationRecord], ax=None, title: str = "Fitness over generations"):
    ax = ax or plt.figure(figsize=(5, 3)).add_subplot(111)
    if history:
        g = [h.generation for h in history]
        ax.plot(g, [h.best_fitness for h in history], label="best", color="#1f77b4")
        ax.plot(g, [h.mean_fitness for h in history], label="mean", color="#ff7f0e")
        ax.fill_between(g, [h.mean_fitness - h.std_fitness for h in history],
                        [h.mean_fitness + h.std_fitness for h in history], color="#ff7f0e", alpha=0.15)
        ax.legend(loc="lower right", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("generation", fontsize=8)
    ax.set_ylabel("training fitness", fontsize=8)
    ax.tick_params(labelsize=7)
    return ax


def success_over_generations(history: Sequence[GenerationRecord], ax=None, title: str = "Success rate"):
    ax = ax or plt.figure(figsize=(5, 3)).add_subplot(111)
    if history:
        g = [h.generation for h in history]
        ax.plot(g, [h.best_success_rate for h in history], label="best individual", color="#2ca02c")
        ax.plot(g, [h.mean_success_rate for h in history], label="population mean", color="#9467bd")
        ax.plot(g, [h.diversity for h in history], label="diversity", color="#7f7f7f", linestyle="--")
        ax.legend(loc="best", fontsize=8)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("generation", fontsize=8)
    ax.tick_params(labelsize=7)
    return ax


def resource_efficiency(history: Sequence[GenerationRecord], ax=None, title: str = "Best-individual components"):
    ax = ax or plt.figure(figsize=(5, 3)).add_subplot(111)
    if history:
        g = [h.generation for h in history]
        for key, col in (("e", "#17becf"), ("r", "#bcbd22"), ("p", "#8c564b"), ("d", "#d62728")):
            ax.plot(g, [h.best_components.get(key, 0.0) for h in history], label=key, color=col)
        ax.legend(loc="best", fontsize=8, ncol=4)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("generation", fontsize=8)
    ax.tick_params(labelsize=7)
    return ax


def policy_bars(table: Dict[str, Dict], metric: str = "fitness", ax=None, title: Optional[str] = None):
    """Bar chart with 95 % CI error bars from a ``policy_table`` dict."""
    ax = ax or plt.figure(figsize=(5, 3)).add_subplot(111)
    names = list(table)
    means = [table[n][metric]["mean"] for n in names]
    lo = [table[n][metric]["mean"] - table[n][metric]["ci95_low"] for n in names]
    hi = [table[n][metric]["ci95_high"] - table[n][metric]["mean"] for n in names]
    err = np.array([np.nan_to_num(lo), np.nan_to_num(hi)])
    ax.bar(range(len(names)), means, yerr=err, capsize=3, color="#4c72b0")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=20, fontsize=7, ha="right")
    ax.set_title(title or f"{metric} (mean, 95% CI)", fontsize=10)
    ax.tick_params(labelsize=7)
    return ax


def generalisation_bars(table: Dict[str, Dict], ax=None):
    """Success rate on train / val / test / unseen difficulties for the GA."""
    keys = [k for k in table if k.startswith("ga@")]
    sub = {k.split("@", 1)[1]: table[k] for k in keys}
    return policy_bars(sub, "success_rate", ax, "GA success rate by split")


def dashboard_figure(history: Sequence[GenerationRecord], test_table: Optional[Dict[str, Dict]] = None,
                     gen_table: Optional[Dict[str, Dict]] = None, size=(8, 5), dpi: int = 100) -> Figure:
    """Four-panel figure used by the GUI and by ``scripts/plot_results.py``."""
    fig = Figure(figsize=size, dpi=dpi)
    axes = fig.subplots(2, 2)
    fitness_over_generations(history, axes[0, 0])
    success_over_generations(history, axes[0, 1])
    resource_efficiency(history, axes[1, 0])
    if gen_table:
        generalisation_bars(gen_table, axes[1, 1])
    elif test_table:
        policy_bars(test_table, "success_rate", axes[1, 1], "Test success rate (95% CI)")
    else:
        axes[1, 1].set_title("Test-set generalisation (run an evaluation)", fontsize=10)
        axes[1, 1].set_xticks([])
        axes[1, 1].set_yticks([])
    fig.tight_layout()
    return fig


def figure_to_rgb(fig: Figure):
    """Render a figure to ``(width, height, bytes)`` for Pygame."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    w, h = canvas.get_width_height()
    buf = canvas.buffer_rgba()
    return w, h, bytes(buf)
