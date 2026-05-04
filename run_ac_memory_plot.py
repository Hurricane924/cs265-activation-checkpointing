"""
run_ac_memory_plot.py
=====================
Generates a CORRECTED memory-vs-node-index plot by actually profiling the
rewritten graph produced by Phase 3, instead of using the algebraic simulation
in simulate_peak_memory().

Why this is needed
------------------
run_joy.py's memory plot overlays:
  - Baseline  : profiler.memory_timeline  (real measurements)
  - Post-AC   : simulate_peak_memory()    (approximation — same node count,
                 only adjusts when tensors are freed; does NOT model the extra
                 recomputation nodes inserted into the backward pass)

This script instead:
  1. Runs Phase 1 → 2 → 3 (same as run_joy.py)
  2. Runs GraphProfiler on the REWRITTEN graph to get a real memory timeline
  3. Plots both timelines — the post-AC curve correctly shows:
       • Lower peak (activations freed earlier)
       • Longer backward region (extra recomputation nodes)
       • Brief spikes where each activation is recomputed

Usage
-----
    python run_ac_memory_plot.py --model dummy
    python run_ac_memory_plot.py --model resnet152 --budget 0.75
    python run_ac_memory_plot.py --model bert      --budget 0.75

Nothing in run_joy.py, graph_prof.py, ac_algorithm.py, or graph_rewriter.py
is modified.
"""

import argparse
import copy
import logging
from typing import Any, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch
import torch.optim as optim

from graph_prof import GraphProfiler, NodeType
from ac_algorithm import mu_two_algorithm, format_ac_decision
from graph_rewriter import apply_ac_to_graph

# Reuse model factory and phase helpers from run_joy — nothing is re-run
from run_joy import make_model_and_batch, run_phase1, run_phase2


# =============================================================================
# Profile the rewritten graph
# =============================================================================

def profile_rewritten_graph(
        modified_gm,
        flat_args: List[Any],
        warm_up: int = 2,
        measure: int = 3) -> GraphProfiler:
    """
    Run GraphProfiler on the AC-rewritten FX graph and return results.

    flat_args tensors are cloned before every run so that in-place optimizer
    updates during one run do not affect the next.
    """
    profiler = GraphProfiler(modified_gm)

    # Snapshot the args once; clone from the snapshot each run so every
    # iteration sees the same initial tensor values.
    snapshot = [
        a.detach().clone() if isinstance(a, torch.Tensor) else a
        for a in flat_args
    ]

    def fresh_args():
        return [a.clone() if isinstance(a, torch.Tensor) else a for a in snapshot]

    with torch.no_grad():
        for _ in range(warm_up):
            profiler.run(*fresh_args())
        profiler.reset_stats()
        for _ in range(measure):
            profiler.run(*fresh_args())

    profiler.aggregate_stats()
    return profiler


# =============================================================================
# Plot
# =============================================================================

def plot_corrected_memory(
        profiler_base: GraphProfiler,
        profiler_ac: GraphProfiler,
        decision,
        model_name: str = "",
        output_path: str = "") -> str:
    """
    Plot memory timelines for baseline and post-AC rewritten graph.

    Key differences from run_joy.py's plot:
    - Post-AC timeline comes from a real profiler run on the rewritten graph.
    - The post-AC curve is longer (extra recomputation nodes in backward).
    - Optimizer boundary is drawn separately for each curve because it shifts
      right in the rewritten graph.
    """
    MB = 1024 * 1024

    base_mem = [e["total_memory"] / MB for e in profiler_base.memory_timeline]
    ac_mem   = [e["total_memory"] / MB for e in profiler_ac.memory_timeline]

    xs_base  = list(range(len(base_mem)))
    xs_ac    = list(range(len(ac_mem)))

    # Phase boundaries.
    # sep_idx and sep_backward_idx are the SAME in both graphs — recomputation
    # nodes are inserted inside the backward region, not before sep_backward.
    # optimizer_start_idx SHIFTS RIGHT in the rewritten graph.
    sep_idx      = profiler_base.sep_idx
    sep_bwd_idx  = profiler_base.sep_backward_idx
    opt_base     = profiler_base.optimizer_start_idx
    opt_ac       = profiler_ac.optimizer_start_idx

    max_x   = max(len(base_mem), len(ac_mem))
    peak_y  = max(max(base_mem, default=0), max(ac_mem, default=0))

    fig, ax = plt.subplots(figsize=(16, 6))

    # Shaded phase regions (use baseline boundaries for shading)
    alpha = 0.07
    if sep_idx is not None:
        ax.axvspan(0, sep_idx, color="steelblue", alpha=alpha)
    if sep_bwd_idx is not None and sep_idx is not None:
        ax.axvspan(sep_idx, sep_bwd_idx, color="orange", alpha=alpha)
    if opt_base is not None and sep_bwd_idx is not None:
        ax.axvspan(sep_bwd_idx, opt_base, color="tomato", alpha=alpha)
    if opt_base is not None:
        ax.axvspan(opt_base, max_x, color="green", alpha=alpha)

    # Memory curves
    base_peak = max(base_mem, default=0)
    ac_peak   = max(ac_mem,   default=0)
    ax.plot(xs_base, base_mem, color="royalblue", linewidth=1.8,
            label=f"Baseline  (peak {base_peak:.1f} MB, {len(base_mem)} nodes)")
    ax.plot(xs_ac,   ac_mem,   color="crimson",   linewidth=1.8, linestyle="--",
            label=f"After AC  (peak {ac_peak:.1f} MB, {len(ac_mem)} nodes)")

    # Shared vertical lines: forward end, backward start
    line_kw = dict(linewidth=1.4, linestyle=":", color="black", alpha=0.7)
    for idx, label in [(sep_idx, "fwd end"), (sep_bwd_idx, "bwd start")]:
        if idx is not None:
            ax.axvline(idx, **line_kw)
            ax.text(idx + 0.5, peak_y * 0.04, label,
                    fontsize=8, rotation=90, va="bottom", color="black")

    # Optimizer boundaries — drawn separately per curve because they differ
    if opt_base is not None:
        ax.axvline(opt_base, linewidth=1.2, linestyle=":", color="royalblue", alpha=0.7)
        ax.text(opt_base + 0.5, base_peak * 0.55,
                "opt\n(base)", fontsize=7, rotation=90, va="center",
                color="royalblue", alpha=0.8)
    if opt_ac is not None and opt_ac != opt_base:
        ax.axvline(opt_ac, linewidth=1.2, linestyle=":", color="crimson", alpha=0.7)
        ax.text(opt_ac + 0.5, ac_peak * 0.55,
                "opt\n(AC)", fontsize=7, rotation=90, va="center",
                color="crimson", alpha=0.8)

    # Peak annotations
    if base_mem:
        bpi = base_mem.index(base_peak)
        ax.annotate(f"Baseline peak\n{base_peak:.1f} MB",
                    xy=(bpi, base_peak),
                    xytext=(bpi + max(len(base_mem) // 18, 3), base_peak * 0.88),
                    fontsize=8, color="royalblue",
                    arrowprops=dict(arrowstyle="->", color="royalblue", lw=1.2))
    if ac_mem:
        api = ac_mem.index(ac_peak)
        ax.annotate(f"AC peak\n{ac_peak:.1f} MB",
                    xy=(api, ac_peak),
                    xytext=(api + max(len(ac_mem) // 18, 3), ac_peak * 1.10),
                    fontsize=8, color="crimson",
                    arrowprops=dict(arrowstyle="->", color="crimson", lw=1.2))

    # Legend: lines + phase patches
    phase_patches = [
        mpatches.Patch(color="steelblue", alpha=0.35, label="Forward"),
        mpatches.Patch(color="orange",    alpha=0.35, label="Loss"),
        mpatches.Patch(color="tomato",    alpha=0.35, label="Backward"),
        mpatches.Patch(color="green",     alpha=0.35, label="Optimizer"),
    ]
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + phase_patches,
              fontsize=9, loc="upper right", framealpha=0.9)

    ax.set_xlabel("Node index", fontsize=12)
    ax.set_ylabel("Live memory (MB)", fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    extra_nodes = len(ac_mem) - len(base_mem)
    saved_pct   = (base_peak - ac_peak) / base_peak * 100 if base_peak > 0 else 0
    prefix      = f"[{model_name}]  " if model_name else ""
    ax.set_title(
        f"{prefix}Memory: Baseline vs AC  "
        f"(TRUE profile — rewritten graph)\n"
        f"Peak {base_peak:.1f} → {ac_peak:.1f} MB  ({saved_pct:.1f}% saved) | "
        f"{len(decision.recompute)} activations recomputed | "
        f"+{extra_nodes} extra nodes in backward",
        fontsize=11)

    fig.tight_layout()
    if not output_path:
        output_path = f"{model_name or 'model'}_memory_corrected.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"[plot] Saved corrected memory timeline → '{output_path}'")
    return output_path


# =============================================================================
# Entry point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Profile rewritten AC graph and plot corrected memory curve")
    parser.add_argument("--model", default="dummy",
                        choices=["dummy", "resnet152", "bert"],
                        help="Model to run (default: dummy)")
    parser.add_argument("--budget", type=float, default=0.75,
                        help="Memory budget as fraction of baseline peak (default 0.75)")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--measure", type=int, default=3)
    args = parser.parse_args()

    logging.getLogger().setLevel(logging.WARNING)
    torch.manual_seed(42)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: No CUDA device — timings will be zero; memory still tracked.")
    print(f"Model: {args.model} | Device: {device} | Budget: {args.budget*100:.0f}%\n")

    # ── Model / optimizer setup ───────────────────────────────────────────────
    model, batch, train_step_fn = make_model_and_batch(args.model, device)
    opt = optim.Adam(model.parameters(), lr=1e-2, foreach=True, capturable=True)
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.rand_like(p)
    opt.step()
    opt.zero_grad()

    # ── Phase 1: profile original graph ──────────────────────────────────────
    print("=" * 60)
    print("PHASE 1 — Profiling original graph")
    print("=" * 60)
    profiler_base, gm, flat_args = run_phase1(
        model, opt, batch,
        warm_up=args.warmup, measure=args.measure,
        train_step_fn=train_step_fn, model_name=args.model)

    # ── Phase 2: μ-TWO ───────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("PHASE 2 — μ-TWO activation checkpointing algorithm")
    print("=" * 60)
    decision = run_phase2(profiler_base, memory_budget_fraction=args.budget)

    if not decision.recompute:
        print("No activations selected for recomputation — already within budget.")
        print("Plot would be identical to baseline; exiting.")
        return

    # ── Phase 3: rewrite graph ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"PHASE 3 — Rewriting graph "
          f"({len(decision.recompute)} activations to recompute)")
    print("=" * 60)
    modified_gm = copy.deepcopy(gm)
    modified_gm = apply_ac_to_graph(modified_gm, profiler_base, decision)

    # ── Profile rewritten graph ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("PROFILING — Measuring memory of rewritten graph")
    print("=" * 60)
    profiler_ac = profile_rewritten_graph(
        modified_gm, flat_args,
        warm_up=args.warmup, measure=args.measure)

    MB = 1024 * 1024
    base_nodes = len(profiler_base.memory_timeline)
    ac_nodes   = len(profiler_ac.memory_timeline)
    print(f"\n  Baseline nodes   : {base_nodes}")
    print(f"  AC nodes         : {ac_nodes}  (+{ac_nodes - base_nodes} recomputation nodes)")
    print(f"  Baseline peak    : {profiler_base.avg_fwdbwd_peak / MB:.3f} MB")
    print(f"  AC peak (real)   : {profiler_ac.avg_fwdbwd_peak / MB:.3f} MB")

    # ── Plot ──────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Generating corrected memory plot")
    print("=" * 60)
    plot_corrected_memory(
        profiler_base, profiler_ac, decision,
        model_name=args.model,
        output_path=f"{args.model}_memory_corrected.png")

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)


if __name__ == "__main__":
    main()
