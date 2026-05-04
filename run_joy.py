"""
CS265 Project — Joy Lai
Entry point: profiles a model, runs the mu-TWO AC algorithm, rewrites the graph,
and produces a memory-vs-node-index plot comparing baseline and post-AC memory.

Supported models: dummy, resnet152, bert
Usage (GPU required):
    python run_joy.py --model resnet152
    python run_joy.py --model bert
    python run_joy.py --model dummy
"""

import argparse
import copy
import logging
import os
from typing import Any, List, Tuple

import matplotlib
matplotlib.use("Agg")  # headless backend for Colab / no-display environments
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from graph_prof import GraphProfiler, NodeType
from graph_tracer import SEPFunction, compile
from ac_algorithm import (
    mu_two_algorithm,
    simulate_peak_memory,
    format_ac_decision,
    budget_sweep,
)
from graph_rewriter import apply_ac_to_graph, verify_correctness


# =============================================================================
# Model + batch factory
# =============================================================================

class DummyModel(nn.Module):
    """Simple stacked Linear+ReLU — fast to trace and profile."""
    def __init__(self, layers: int = 10, dim: int = 256):
        super().__init__()
        mods = []
        for _ in range(layers):
            mods.extend([nn.Linear(dim, dim), nn.ReLU()])
        self.net = nn.Sequential(*mods)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_model_and_batch(model_name: str,
                         device: str) -> Tuple[nn.Module, Any, Any]:
    """
    Returns (model, batch, train_step_fn) for the requested model.
    batch is whatever is passed as the third argument to train_step.
    """
    if model_name == "dummy":
        model = DummyModel(layers=10, dim=256).to(device)
        batch = torch.randn(64, 256, device=device)

        def _train_step(model, opt, batch):
            loss = model(batch).sum()
            loss = SEPFunction.apply(loss)
            loss.backward()
            opt.step()
            opt.zero_grad()

        return model, batch, _train_step

    elif model_name == "resnet152":
        from torchvision.models import resnet152
        with torch.device(device):
            model = resnet152()
        # Small batch to fit within typical Colab 16 GB GPU
        batch_size = 8
        imgs = torch.randn(batch_size, 3, 224, 224, device=device)
        labels = torch.randint(0, 10, (batch_size,), device=device)
        batch = (imgs, labels)

        def _train_step(model, opt, batch):
            imgs, labels = batch
            loss = F.cross_entropy(model(imgs), labels)
            loss = SEPFunction.apply(loss)
            loss.backward()
            opt.step()
            opt.zero_grad()

        return model, batch, _train_step

    elif model_name == "bert":
        try:
            from transformers import BertModel, BertConfig
        except ImportError:
            raise ImportError(
                "HuggingFace transformers is required for BERT.\n"
                "Install with:  pip install transformers"
            )
        config = BertConfig(
            vocab_size=30522, hidden_size=768, num_hidden_layers=12,
            num_attention_heads=12, intermediate_size=3072,
            max_position_embeddings=128,
        )
        with torch.device(device):
            model = BertModel(config)
        batch_size, seq_len = 4, 128
        input_ids = torch.randint(0, config.vocab_size,
                                  (batch_size, seq_len), device=device)
        attention_mask = torch.ones(batch_size, seq_len, device=device)
        target = torch.randn(batch_size, config.hidden_size, device=device)
        batch = (input_ids, attention_mask, target)

        def _train_step(model, opt, batch):
            input_ids, attention_mask, target = batch
            out = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = out.last_hidden_state[:, 0, :]   # [CLS] token
            loss = F.mse_loss(logits, target)
            loss = SEPFunction.apply(loss)
            loss.backward()
            opt.step()
            opt.zero_grad()

        return model, batch, _train_step

    else:
        raise ValueError(f"Unknown model '{model_name}'. "
                         f"Choose from: dummy, resnet152, bert")
    opt.zero_grad()


# =============================================================================
# Phase 1: Profile
# =============================================================================

def run_phase1(model: nn.Module,
               opt: optim.Optimizer,
               batch: Any,
               warm_up: int = 2,
               measure: int = 3,
               train_step_fn=None,
               model_name: str = "model"):
    """
    Traces train_step_fn, runs warm-up + measurement iterations through
    GraphProfiler, and returns (profiler, gm, flat_args).
    """
    if train_step_fn is None:
        # Default: simple sum loss for DummyModel
        def train_step_fn(model, opt, batch):
            loss = model(batch).sum()
            loss = SEPFunction.apply(loss)
            loss.backward()
            opt.step()
            opt.zero_grad()

    profiler_holder: List[GraphProfiler] = []
    gm_holder: List[fx.GraphModule] = []
    args_holder: List[Any] = []

    def graph_transformation(gm: fx.GraphModule, flat_args: Any) -> fx.GraphModule:
        profiler = GraphProfiler(gm)

        with torch.no_grad():
            for _ in range(warm_up):
                profiler.run(*flat_args)
            profiler.reset_stats()
            for _ in range(measure):
                profiler.run(*flat_args)

        profiler.aggregate_stats()
        profiler.print_stats()
        profiler.save_stats(f"{model_name}_profiler_stats.txt")
        profiler.save_memory_plot(f"{model_name}_profiler_memory.png",
                                  title=f"[{model_name}] GraphProfiler — Memory Timeline")

        profiler_holder.append(profiler)
        gm_holder.append(gm)
        args_holder.append(flat_args)
        return gm

    compiled = compile(train_step_fn, graph_transformation)
    compiled(model, opt, batch)

    return profiler_holder[0], gm_holder[0], args_holder[0]


# =============================================================================
# Phase 2: AC algorithm
# =============================================================================

def run_phase2(profiler: GraphProfiler,
               memory_budget_fraction: float = 0.75):
    """
    Runs mu-TWO greedy algorithm targeting budget = fraction * baseline_peak.
    Returns ACDecision.
    """
    baseline = (profiler.avg_fwdbwd_peak
                if profiler.avg_fwdbwd_peak > 0
                else profiler.avg_peak_memory)
    budget = baseline * memory_budget_fraction
    decision = mu_two_algorithm(profiler, memory_budget=budget)
    print(format_ac_decision(decision))
    return decision


# =============================================================================
# Phase 3: Graph rewrite
# =============================================================================

def run_phase3(gm: fx.GraphModule,
               flat_args: Any,
               profiler: GraphProfiler,
               decision) -> fx.GraphModule:
    """
    Deep-copies the graph module, applies AC rewriting, verifies correctness,
    and returns the modified GraphModule.
    """
    modified_gm = copy.deepcopy(gm)
    modified_gm = apply_ac_to_graph(modified_gm, profiler, decision)
    verify_correctness(gm, modified_gm, list(flat_args))
    return modified_gm


# =============================================================================
# Memory plot
# =============================================================================

def plot_memory_timeline(
        profiler: GraphProfiler,
        decision,
        output_path: str = "memory_timeline.png",
        model_name: str = "") -> None:
    """
    Plot memory usage (MB) vs node index for baseline and post-AC simulation.

    - Baseline curve: from profiler.memory_timeline (measured alive-set).
    - Post-AC curve:  simulated by adjusting last_user for recomputed activations.
    - Vertical dashed lines mark the forward/backward and backward/optimizer boundaries.
    - Shaded regions label Forward, Backward, and Optimizer phases.
    """
    MB = 1024 * 1024

    # Baseline timeline
    baseline_mem = [e["total_memory"] / MB for e in profiler.memory_timeline]

    # Post-AC simulated timeline
    recomputed_names = set(decision.recompute)
    _, ac_timeline = simulate_peak_memory(profiler, recomputed_names)
    ac_mem = [e["total_memory"] / MB for e in ac_timeline]

    n_nodes = len(baseline_mem)
    xs = list(range(n_nodes))

    # Phase boundary indices
    sep_idx = profiler.sep_idx          # end of forward
    sep_bwd_idx = profiler.sep_backward_idx   # start of backward
    opt_idx = profiler.optimizer_start_idx    # start of optimizer

    fig, ax = plt.subplots(figsize=(14, 6))

    # Shaded phase regions
    region_alpha = 0.07
    if sep_idx is not None:
        ax.axvspan(0, sep_idx, color="steelblue", alpha=region_alpha, label="_nolegend_")
    if sep_bwd_idx is not None and sep_idx is not None:
        ax.axvspan(sep_idx, sep_bwd_idx, color="orange", alpha=region_alpha, label="_nolegend_")
    if opt_idx is not None and sep_bwd_idx is not None:
        ax.axvspan(sep_bwd_idx, opt_idx, color="tomato", alpha=region_alpha, label="_nolegend_")
    if opt_idx is not None:
        ax.axvspan(opt_idx, n_nodes - 1, color="green", alpha=region_alpha, label="_nolegend_")

    # Memory curves
    ax.plot(xs, baseline_mem, color="royalblue", linewidth=1.8,
            label="Baseline (no AC)")
    ax.plot(xs, ac_mem, color="crimson", linewidth=1.8, linestyle="--",
            label="After AC (simulated)")

    # Vertical boundary lines
    line_kw = dict(linewidth=1.4, linestyle=":", color="black", alpha=0.7)
    if sep_idx is not None:
        ax.axvline(sep_idx, **line_kw)
        ax.text(sep_idx + 0.5, ax.get_ylim()[1] * 0.02,
                "fwd end", fontsize=8, color="black", rotation=90, va="bottom")
    if sep_bwd_idx is not None:
        ax.axvline(sep_bwd_idx, **line_kw)
        ax.text(sep_bwd_idx + 0.5, ax.get_ylim()[1] * 0.02,
                "bwd start", fontsize=8, color="black", rotation=90, va="bottom")
    if opt_idx is not None:
        ax.axvline(opt_idx, **line_kw)
        ax.text(opt_idx + 0.5, ax.get_ylim()[1] * 0.02,
                "opt start", fontsize=8, color="black", rotation=90, va="bottom")

    # Peak annotations
    baseline_peak = max(baseline_mem)
    ac_peak = max(ac_mem)
    baseline_peak_idx = baseline_mem.index(baseline_peak)
    ac_peak_idx = ac_mem.index(ac_peak)

    ax.annotate(f"Baseline peak\n{baseline_peak:.1f} MB",
                xy=(baseline_peak_idx, baseline_peak),
                xytext=(baseline_peak_idx + max(n_nodes // 20, 3), baseline_peak * 0.95),
                fontsize=8, color="royalblue",
                arrowprops=dict(arrowstyle="->", color="royalblue", lw=1.2))
    ax.annotate(f"AC peak\n{ac_peak:.1f} MB",
                xy=(ac_peak_idx, ac_peak),
                xytext=(ac_peak_idx + max(n_nodes // 20, 3), ac_peak * 1.05),
                fontsize=8, color="crimson",
                arrowprops=dict(arrowstyle="->", color="crimson", lw=1.2))

    # Phase label patches for legend
    fwd_patch = mpatches.Patch(color="steelblue", alpha=0.3, label="Forward")
    loss_patch = mpatches.Patch(color="orange", alpha=0.3, label="Loss / sep")
    bwd_patch = mpatches.Patch(color="tomato", alpha=0.3, label="Backward")
    opt_patch = mpatches.Patch(color="green", alpha=0.3, label="Optimizer")

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + [fwd_patch, loss_patch, bwd_patch, opt_patch],
              loc="upper right", fontsize=9, framealpha=0.9)

    ax.set_xlabel("Node index", fontsize=12)
    ax.set_ylabel("Memory in use (MB)", fontsize=12)
    saved_pct = (baseline_peak - ac_peak) / baseline_peak * 100 if baseline_peak > 0 else 0
    title_model = f"[{model_name}]  " if model_name else ""
    ax.set_title(
        f"{title_model}GPU Memory: Baseline vs Activation Checkpointing\n"
        f"Peak reduced {baseline_peak:.1f} → {ac_peak:.1f} MB  "
        f"({saved_pct:.1f}% saved)  |  "
        f"{len(decision.recompute)} activations recomputed, "
        f"{len(decision.retain)} retained",
        fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"[plot] Saved memory timeline to '{output_path}'")


# =============================================================================
# Optional: Pareto frontier plot (memory saved vs compute overhead)
# =============================================================================

def plot_pareto(profiler: GraphProfiler, output_path: str = "pareto.png") -> None:
    MB = 1024 * 1024
    fracs = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50]
    results = budget_sweep(profiler, fracs)

    mem_saved = [r.memory_saved / MB for _, r in results]
    n_recompute = [len(r.recompute) for _, r in results]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(n_recompute, mem_saved, "o-", color="darkorange", linewidth=1.8)
    for x, y, frac in zip(n_recompute, mem_saved, fracs):
        ax.annotate(f"{frac*100:.0f}%", (x, y),
                    textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_xlabel("# activations recomputed (compute overhead)", fontsize=11)
    ax.set_ylabel("Memory saved (MB)", fontsize=11)
    ax.set_title("Pareto frontier: memory saved vs compute overhead", fontsize=12)
    ax.grid(linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"[plot] Saved Pareto frontier to '{output_path}'")


# =============================================================================
# Memory breakdown bar chart (by stage)
# =============================================================================

TYPE_COLORS = {
    NodeType.PARAM:     "#2196F3",   # blue
    NodeType.ACT:       "#FF9800",   # orange
    NodeType.GRAD:      "#4CAF50",   # green
    NodeType.OPT_STATE: "#AB47BC",   # purple
    NodeType.OTHER:     "#9E9E9E",   # grey
}
TYPE_NAMES = {
    NodeType.PARAM:     "Parameters",
    NodeType.ACT:       "Activations",
    NodeType.GRAD:      "Gradients",
    NodeType.OPT_STATE: "Opt States",
    NodeType.OTHER:     "Other",
}
TYPE_ORDER = [NodeType.PARAM, NodeType.ACT, NodeType.GRAD, NodeType.OPT_STATE, NodeType.OTHER]


def _timeline_entry_at(timeline, node_name):
    """Return the timeline entry whose node_name matches, or None."""
    for e in timeline:
        if e["node_name"] == node_name:
            return e
    return None


def plot_memory_breakdown_bars(profiler: GraphProfiler,
                               output_path: str = "memory_breakdown_bars.png",
                               title: str = "") -> None:
    """
    Stacked bar chart showing memory breakdown (PARAM/ACT/GRAD/OPT_STATE/OTHER)
    at five key execution stages: End of Forward, Peak Memory, Start of Backward,
    Mid-Backward, and Start of Optimizer.
    """
    MB = 1024 * 1024
    tl = profiler.memory_timeline
    if not tl:
        print("[plot] No timeline data — run aggregate_stats() first.")
        return

    nodes = profiler.nodes_list

    # --- Identify snapshot points ---
    stages = {}

    # End of Forward
    if profiler.sep_idx is not None:
        name = nodes[profiler.sep_idx].name
        e = _timeline_entry_at(tl, name)
        if e:
            stages["End of\nForward"] = e

    # Peak Memory (global)
    peak_e = max(tl, key=lambda x: x["total_memory"])
    stages["Peak\nMemory"] = peak_e

    # Start of Backward
    if profiler.sep_backward_idx is not None:
        name = nodes[profiler.sep_backward_idx].name
        e = _timeline_entry_at(tl, name)
        if e:
            stages["Start of\nBackward"] = e

    # Mid-Backward
    if profiler.sep_backward_idx is not None and profiler.optimizer_start_idx is not None:
        mid_idx = (profiler.sep_backward_idx + profiler.optimizer_start_idx) // 2
        name = nodes[mid_idx].name
        e = _timeline_entry_at(tl, name)
        if e:
            stages["Mid\nBackward"] = e

    # Start of Optimizer
    if profiler.optimizer_start_idx is not None:
        name = nodes[profiler.optimizer_start_idx].name
        e = _timeline_entry_at(tl, name)
        if e:
            stages["Start of\nOptimizer"] = e

    if not stages:
        print("[plot] Could not find any stage snapshots.")
        return

    stage_names = list(stages.keys())
    totals_mb = [stages[s]["total_memory"] / MB for s in stage_names]

    fig, ax = plt.subplots(figsize=(10, 6))

    bottoms = [0.0] * len(stage_names)
    for nt in TYPE_ORDER:
        heights = [stages[s]["breakdown"].get(nt, 0) / MB for s in stage_names]
        bars = ax.bar(stage_names, heights, bottom=bottoms,
                      color=TYPE_COLORS[nt], label=TYPE_NAMES[nt])
        bottoms = [b + h for b, h in zip(bottoms, heights)]

    # Annotate total above each bar
    for i, (total, x_pos) in enumerate(zip(totals_mb, range(len(stage_names)))):
        ax.text(x_pos, total + max(totals_mb) * 0.01,
                f"{total:.0f} MB", ha="center", va="bottom",
                fontsize=9, fontweight="bold")

    ax.set_ylabel("Memory (MB)", fontsize=12)
    ax.set_title(title or "Memory Breakdown by Execution Stage", fontsize=13)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim(0, max(totals_mb) * 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved memory breakdown bars to '{output_path}'")


def plot_peak_vs_batch_size(model_name: str, device: str,
                            batch_sizes: list,
                            output_path: str = "peak_vs_batchsize.png",
                            warmup: int = 1, measure: int = 2) -> None:
    """
    Run the profiler at each batch size and plot Fwd+Bwd peak memory vs batch size.
    """
    import gc
    MB = 1024 * 1024
    peaks = {}

    for bs in batch_sizes:
        print(f"  Profiling {model_name} bs={bs} ...")
        torch.cuda.empty_cache()
        gc.collect()

        # Rebuild model for each batch size
        if model_name == "bert":
            from transformers import BertModel, BertConfig
            config = BertConfig(
                vocab_size=30522, hidden_size=768, num_hidden_layers=12,
                num_attention_heads=12, intermediate_size=3072,
                max_position_embeddings=128,
            )
            with torch.device(device):
                m = BertModel(config)
            input_ids = torch.randint(0, config.vocab_size, (bs, 128), device=device)
            attn_mask = torch.ones(bs, 128, device=device)
            target = torch.randn(bs, config.hidden_size, device=device)
            batch = (input_ids, attn_mask, target)

            def _step(model, opt, batch):
                out = model(input_ids=batch[0], attention_mask=batch[1])
                loss = F.mse_loss(out.last_hidden_state[:, 0, :], batch[2])
                loss = SEPFunction.apply(loss)
                loss.backward()
                opt.step()
                opt.zero_grad()

        elif model_name == "resnet152":
            from torchvision.models import resnet152
            with torch.device(device):
                m = resnet152()
            imgs = torch.randn(bs, 3, 224, 224, device=device)
            lbls = torch.randint(0, 1000, (bs,), device=device)
            batch = (imgs, lbls)

            def _step(model, opt, batch):
                loss = F.cross_entropy(model(batch[0]), batch[1])
                loss = SEPFunction.apply(loss)
                loss.backward()
                opt.step()
                opt.zero_grad()
        else:
            raise ValueError(f"Unsupported model for batch sweep: {model_name}")

        opt = optim.Adam(m.parameters(), lr=1e-4, fused=True, capturable=True)
        for p in m.parameters():
            if p.requires_grad:
                p.grad = torch.rand_like(p)
        opt.step()
        opt.zero_grad()

        try:
            p_obj, _, _ = run_phase1(m, opt, batch,
                                     warm_up=warmup, measure=measure,
                                     train_step_fn=_step,
                                     model_name=f"{model_name}_bs{bs}_sweep")
            peaks[bs] = p_obj.avg_fwdbwd_peak / MB
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                print(f"    OOM at bs={bs}, skipping.")
                torch.cuda.empty_cache()
            else:
                raise

    if not peaks:
        print("[plot] No data collected for batch size sweep.")
        return

    bs_list = sorted(peaks.keys())
    mem_list = [peaks[bs] for bs in bs_list]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(bs_list, mem_list, color="steelblue", width=[b * 0.4 for b in bs_list])
    for bar, val in zip(bars, mem_list):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(mem_list) * 0.01,
                f"{val:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xlabel("Batch Size", fontsize=12)
    ax.set_ylabel("Peak Memory (MB)", fontsize=12)
    ax.set_title(f"{model_name}: Fwd+Bwd Peak Memory vs Batch Size (w/o AC)", fontsize=12)
    ax.set_xticks(bs_list)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved peak vs batch size to '{output_path}'")


# =============================================================================
# Latency measurement helper
# =============================================================================

def measure_graph_latency(gm: fx.GraphModule, flat_args: Any,
                           n_warmup: int = 3, n_measure: int = 5) -> float:
    """Time the full graph (fwd+bwd+opt) in ms using bracketing CUDA events."""
    interp = fx.Interpreter(gm, garbage_collect_values=True)
    for _ in range(n_warmup):
        interp.run(*flat_args)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        start_evt.record()
        for _ in range(n_measure):
            interp.run(*flat_args)
        end_evt.record()
        torch.cuda.synchronize()
        return start_evt.elapsed_time(end_evt) / n_measure
    else:
        import time
        t0 = time.perf_counter()
        for _ in range(n_measure):
            interp.run(*flat_args)
        return (time.perf_counter() - t0) / n_measure * 1000.0


# =============================================================================
# Combined batch-size sweep: latency + memory, with and without AC
# =============================================================================

def _make_model_and_opt(model_name: str, batch_size: int, device: str):
    """Build model, inputs, train_step, and optimizer for a given batch size."""
    if model_name == "bert":
        from transformers import BertModel, BertConfig
        config = BertConfig(
            vocab_size=30522, hidden_size=768, num_hidden_layers=12,
            num_attention_heads=12, intermediate_size=3072,
            max_position_embeddings=128,
        )
        with torch.device(device):
            m = BertModel(config)
        input_ids = torch.randint(0, config.vocab_size, (batch_size, 128), device=device)
        attn_mask = torch.ones(batch_size, 128, device=device)
        target = torch.randn(batch_size, config.hidden_size, device=device)
        batch = (input_ids, attn_mask, target)

        def step(model, opt, batch):
            out = model(input_ids=batch[0], attention_mask=batch[1])
            loss = F.mse_loss(out.last_hidden_state[:, 0, :], batch[2])
            loss = SEPFunction.apply(loss)
            loss.backward(); opt.step(); opt.zero_grad()

    elif model_name == "resnet152":
        from torchvision.models import resnet152
        with torch.device(device):
            m = resnet152()
        imgs = torch.randn(batch_size, 3, 224, 224, device=device)
        lbls = torch.randint(0, 1000, (batch_size,), device=device)
        batch = (imgs, lbls)

        def step(model, opt, batch):
            loss = F.cross_entropy(model(batch[0]), batch[1])
            loss = SEPFunction.apply(loss)
            loss.backward(); opt.step(); opt.zero_grad()
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    opt = optim.Adam(m.parameters(), lr=1e-4, foreach=True, capturable=True)
    for p in m.parameters():
        if p.requires_grad:
            p.grad = torch.rand_like(p)
    opt.step(); opt.zero_grad()
    return m, opt, batch, step


def run_batch_size_sweep(model_name: str, device: str,
                         batch_sizes: list, budget: float = 0.75,
                         warmup: int = 2, measure: int = 3,
                         latency_measure: int = 5,
                         output_prefix: str = "") -> None:
    """
    For each batch size: profile baseline, run AC algorithm, rewrite graph,
    then measure and plot:
      1. Latency vs batch size (with/without AC)
      2. Fwd+Bwd peak memory vs batch size (with/without AC) — grouped bar chart
    """
    import gc
    MB = 1024 * 1024
    prefix = output_prefix or model_name

    base_latencies, ac_latencies = {}, {}
    base_peaks, ac_peaks = {}, {}

    for bs in batch_sizes:
        print(f"\n  [{model_name} bs={bs}] profiling ...")
        torch.cuda.empty_cache(); gc.collect()

        try:
            m, opt, batch, step_fn = _make_model_and_opt(model_name, bs, device)
            profiler, gm, flat_args = run_phase1(
                m, opt, batch, warm_up=warmup, measure=measure,
                train_step_fn=step_fn,
                model_name=f"{model_name}_bs{bs}_sweep")

            base_peaks[bs] = profiler.avg_fwdbwd_peak / MB
            base_latencies[bs] = measure_graph_latency(
                gm, flat_args, n_warmup=warmup, n_measure=latency_measure)
            print(f"    Baseline: {base_peaks[bs]:.0f} MB  {base_latencies[bs]:.1f} ms")

            # AC
            baseline = profiler.avg_fwdbwd_peak
            decision = mu_two_algorithm(profiler, memory_budget=baseline * budget)
            ac_peaks[bs] = decision.projected_peak / MB

            if decision.recompute:
                import copy
                modified_gm = apply_ac_to_graph(copy.deepcopy(gm), profiler, decision)
                ac_latencies[bs] = measure_graph_latency(
                    modified_gm, flat_args, n_warmup=warmup, n_measure=latency_measure)
            else:
                ac_latencies[bs] = base_latencies[bs]
            print(f"    With AC : {ac_peaks[bs]:.0f} MB  {ac_latencies[bs]:.1f} ms")

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"    OOM at bs={bs}, skipping.")
                torch.cuda.empty_cache(); gc.collect()
            else:
                raise

    if not base_latencies:
        return

    bs_list = sorted(base_latencies.keys())

    # --- Plot 1: Latency vs batch size ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, (title, base_d, ac_d, ylabel) in zip(axes, [
        (f"{model_name}: Latency vs Batch Size",
         base_latencies, ac_latencies, "Iteration Latency (ms)"),
        (f"{model_name}: Fwd+Bwd Peak Memory vs Batch Size",
         base_peaks, ac_peaks, "Peak Memory (MB)"),
    ]):
        base_vals = [base_d[bs] for bs in bs_list]
        ac_vals   = [ac_d[bs]   for bs in bs_list]

        ax.plot(bs_list, base_vals, "o-", color="#1565C0", linewidth=2, label="Without AC")
        ax.plot(bs_list, ac_vals,   "s-", color="#C62828", linewidth=2, label="With AC")

        for bs, v in zip(bs_list, base_vals):
            ax.annotate(f"{v:.1f}", (bs, v), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8, color="#1565C0")
        for bs, v in zip(bs_list, ac_vals):
            ax.annotate(f"{v:.1f}", (bs, v), textcoords="offset points",
                        xytext=(0, -14), ha="center", fontsize=8, color="#C62828")

        ax.set_xlabel("Batch Size", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=12)
        ax.legend(fontsize=9)
        ax.set_xticks(bs_list)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    out = f"{prefix}_latency_and_memory_vs_batchsize.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[plot] Saved {out}")

    # --- Plot 2: Peak memory bar chart (w/o AC only, matching Zilin's style) ---
    fig, ax = plt.subplots(figsize=(7, 5))
    x = range(len(bs_list))
    w = 0.35
    bars1 = ax.bar([i - w/2 for i in x], [base_peaks[bs] for bs in bs_list],
                   width=w, color="#5B8DB8", label="Without AC")
    bars2 = ax.bar([i + w/2 for i in x], [ac_peaks[bs] for bs in bs_list],
                   width=w, color="#C0392B", label="With AC")
    for bar in list(bars1) + list(bars2):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + max(base_peaks.values()) * 0.01,
                f"{bar.get_height():.0f}", ha="center", va="bottom",
                fontsize=8, fontweight="bold")
    ax.set_xticks(list(x)); ax.set_xticklabels(bs_list)
    ax.set_xlabel("Batch Size", fontsize=12)
    ax.set_ylabel("Peak Memory (MB)", fontsize=12)
    ax.set_title(f"{model_name}: Fwd+Bwd Peak Memory vs Batch Size", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    out2 = f"{prefix}_peak_memory_vs_batchsize.png"
    fig.savefig(out2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out2}")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="CS265 AC project — Joy Lai")
    parser.add_argument("--model", default="dummy",
                        choices=["dummy", "resnet152", "bert"],
                        help="Model to profile and apply AC to")
    parser.add_argument("--budget", type=float, default=0.75,
                        help="Memory budget as fraction of baseline peak (default 0.75)")
    parser.add_argument("--warmup", type=int, default=2,
                        help="Warm-up iterations before profiling (default 2)")
    parser.add_argument("--measure", type=int, default=3,
                        help="Measurement iterations for profiling (default 3)")
    parser.add_argument("--batch-sweep", action="store_true",
                        help="Also run a batch-size sweep and plot peak memory vs batch size")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[2, 4, 8, 16],
                        help="Batch sizes for --batch-sweep (default: 2 4 8 16)")
    args = parser.parse_args()

    logging.getLogger().setLevel(logging.WARNING)
    torch.manual_seed(42)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: No CUDA device found. Timing will be skipped; "
              "memory numbers will be zero on CPU.")

    print(f"\nModel: {args.model}  |  Device: {device}  |  Budget: {args.budget*100:.0f}%")

    # ---- Model + batch setup ----
    model, batch, train_step_fn = make_model_and_batch(args.model, device)

    opt = optim.Adam(
        model.parameters(), lr=1e-4,
        fused=True, capturable=True,
    )
    # Pre-initialise optimizer state so Adam's momentum buffers appear in the graph
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.rand_like(p)
    opt.step()
    opt.zero_grad()

    print("\n" + "=" * 70)
    print("PHASE 1 — Graph profiling")
    print("=" * 70)
    profiler, gm, flat_args = run_phase1(
        model, opt, batch,
        warm_up=args.warmup,
        measure=args.measure,
        train_step_fn=train_step_fn,
        model_name=args.model,
    )

    print("\n" + "=" * 70)
    print("PHASE 2 — mu-TWO activation checkpointing algorithm")
    print("=" * 70)
    decision = run_phase2(profiler, memory_budget_fraction=args.budget)

    print("\n" + "=" * 70)
    print("PHASE 3 — Graph rewriting")
    print("=" * 70)
    if decision.recompute:
        modified_gm = run_phase3(gm, flat_args, profiler, decision)
    else:
        print("No activations selected for recomputation (already within budget).")

    # ---- Generate plots ----
    prefix = args.model
    print("\n" + "=" * 70)
    print("Generating plots")
    print("=" * 70)
    plot_memory_timeline(profiler, decision,
                         output_path=f"{prefix}_memory_timeline.png",
                         model_name=args.model)
    plot_pareto(profiler, output_path=f"{prefix}_pareto.png")
    plot_memory_breakdown_bars(
        profiler,
        output_path=f"{prefix}_memory_breakdown_bars.png",
        title=f"{args.model} (bs={getattr(args, 'batch_size', '')}): Memory Breakdown by Stage",
    )
    if args.batch_sweep and args.model in ("bert", "resnet152"):
        print("\nRunning batch-size sweep (latency + memory with/without AC) ...")
        run_batch_size_sweep(
            model_name=args.model,
            device=device,
            batch_sizes=args.batch_sizes,
            budget=args.budget,
            warmup=args.warmup,
            measure=args.measure,
            output_prefix=prefix,
        )

    # ---- Summary ----
    MB = 1024 * 1024
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Model            : {args.model}")
    print(f"  Device           : {device}")
    print(f"  Activations found: {len(profiler.activation_nodes)}")
    print(f"  Baseline peak    : {profiler.avg_fwdbwd_peak / MB:.3f} MB")
    print(f"  Projected peak   : {decision.projected_peak / MB:.3f} MB")
    print(f"  Memory saved     : {decision.memory_saved / MB:.3f} MB "
          f"({decision.memory_saved / max(decision.baseline_peak, 1) * 100:.1f}%)")
    print(f"  Recomputed acts  : {len(decision.recompute)}")
    print(f"  Retained acts    : {len(decision.retain)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
