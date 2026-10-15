#!/usr/bin/env python3
"""Turn a results directory into a Markdown summary (tables with mean, SD,
median, 95% CI and paired comparisons).  Every number comes from the JSON
files written by run_experiments.py - the script fabricates nothing.

    python scripts/summarize_results.py results/full/<run> > docs/RESULTS.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def stat(s: dict, digits: int = 2) -> str:
    return (f"{s['mean']:.{digits}f} ± {s['std']:.{digits}f} (median {s['median']:.{digits}f}, "
            f"95% CI [{s['ci95_low']:.{digits}f}, {s['ci95_high']:.{digits}f}])")


def policy_rows(table: dict, out: list) -> None:
    out.append("| policy | n maps | success rate | fitness | steps | energy left | damage | resource frac |")
    out.append("|---|---|---|---|---|---|---|---|")
    for n, t in table.items():
        out.append(f"| {n} | {t['n_scenarios']} | {stat(t['success_rate'])} | {stat(t['fitness'], 1)} | "
                   f"{t['mean_steps']:.1f} | {t['mean_remaining_energy']:.1f} | {t['mean_damage']:.2f} | {t['mean_resource_fraction']:.2f} |")


def paired_rows(cmp: dict, out: list, label: str) -> None:
    out.append(f"| comparison | n | mean diff | 95% CI | paired d | W/T/L | sign-test p |")
    out.append("|---|---|---|---|---|---|---|")
    for b, c in cmp.items():
        out.append(f"| {label} − {b} | {c['n']} | {c['mean_diff']:.2f} | [{c['ci95_low']:.2f}, {c['ci95_high']:.2f}] | "
                   f"{c['cohen_d']:.2f} | {c['wins']}/{c['ties']}/{c['losses']} | {c['sign_test_p']:.3f} |")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir")
    args = p.parse_args(argv)
    d = Path(args.run_dir)
    man = json.loads((d / "manifest.json").read_text()) if (d / "manifest.json").exists() else {}
    out = [f"# Results: `{d}`", ""]
    if man:
        cfg = man["config"]
        out.append(f"Run started {man['started']}, finished {man['finished']}, total {man.get('total_runtime_s', 0):.0f}s "
                   f"(Python {man['python']}, numpy {man['numpy']}).")
        out.append(f"Difficulty **{cfg['difficulty']}**, grid {cfg['env']['width']}×{cfg['env']['height']}, "
                   f"start energy {cfg['env']['start_energy']}/{cfg['env']['max_energy']}, health {cfg['env']['max_health']}, "
                   f"GA {cfg['ga']['population_size']}×{cfg['ga']['generations']} "
                   f"(pc={cfg['ga']['crossover_prob']}, pm={cfg['ga']['mutation_prob']}, elitism {cfg['ga']['elitism']}, "
                   f"tournament {cfg['ga']['tournament_size']}), fitness mode {cfg['fitness']['mode']}, "
                   f"goal feature {cfg['policy']['goal_distance_mode']}.")
        out.append(f"Scenarios: {cfg['n_train']} train / {cfg['n_val']} val / {cfg['n_test']} test; GA seeds {man.get('ga_seeds')}; "
                   f"tuning seeds (B, F) {man.get('tuning_seeds')}.")
        if cfg["name"].endswith("_quick"):
            out.append("\n> **Quick / smoke run. These numbers are illustrative only and must not be reported.**")
        out.append("")
    if (d / "A_summary.json").exists():
        a = json.loads((d / "A_summary.json").read_text())
        out += ["## A. GA versus baselines (held-out test maps)", "",
                f"GA rows aggregate {a['n_ga_seeds']} independent GA seeds; the per-map score is the mean over seeds. "
                "CIs are bootstrap intervals over maps.", ""]
        policy_rows(a["policies"], out)
        out += ["", "Paired comparison of fitness (GA − baseline, paired by map):", ""]
        paired_rows(a["paired_fitness_ga_vs"], out, "GA")
        out += ["", "Paired comparison of success rate:", ""]
        paired_rows(a["paired_success_ga_vs"], out, "GA")
        out.append("")
    if (d / "B_summary.json").exists():
        b = json.loads((d / "B_summary.json").read_text())
        out += [f"## B. Ablation (validation maps, {b['n_seeds']} seeds)", ""]
        policy_rows(b["variants"], out)
        out += ["", "Paired: full − variant", ""]
        paired_rows(b["paired_full_vs"], out, "full")
        out.append("")
    if (d / "C_summary.json").exists():
        c = json.loads((d / "C_summary.json").read_text())
        out += [f"## C. GA versus random search (budget {c['budget']} evaluations, validation maps)", ""]
        policy_rows(c["policies"], out)
        out += ["", f"Best training fitness: GA {stat(c['train_best']['ga'], 1)}; random search {stat(c['train_best']['random_search'], 1)}.", ""]
        paired_rows({"random_search": c["paired_ga_vs_random_search"]}, out, "GA")
        out.append("")
    if (d / "D_summary.json").exists():
        dd = json.loads((d / "D_summary.json").read_text())
        out += ["## D. Generalisation", ""]
        policy_rows(dd["policies"], out)
        if dd.get("generalisation_gap"):
            g = dd["generalisation_gap"]
            out += ["", f"Train − test gap: fitness {g['train_minus_test_fitness']:.1f}, success {g['train_minus_test_success']:.2f}."]
        out.append("")
    if (d / "E_summary.json").exists():
        e = json.loads((d / "E_summary.json").read_text())
        out += ["## E. Robustness (trained policies, perturbed rules, test maps)", ""]
        for cond, block in e["conditions"].items():
            env = block["env"]
            out += [f"### {cond} (n_energy={env['n_energy']}, hazard_density={env['hazard_density']:.2f}, "
                    f"start_energy={env['start_energy']}, wall_density={env['wall_density']:.2f})", ""]
            policy_rows(block["policies"], out)
            out.append("")
            paired_rows(block["paired_fitness_ga_vs"], out, "GA")
            out.append("")
    if (d / "F_summary.json").exists():
        f = json.loads((d / "F_summary.json").read_text())
        out += ["## F. Hyper-parameter sensitivity (validation maps)", "",
                "| parameter | value | val fitness | train best | final diversity |", "|---|---|---|---|---|"]
        for s in f["settings"]:
            out.append(f"| {s['param']} | {s['value']} | {stat(s['val_fitness'], 1)} | {stat(s['train_best'], 1)} | {s['final_diversity']:.3f} |")
        out.append("")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
