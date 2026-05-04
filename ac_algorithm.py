"""
Phase 2: mu-TWO greedy activation checkpointing algorithm.

Decides which activations to recompute (discard after forward, recreate before
backward) vs retain (keep in memory through backward), targeting a memory budget.

Algorithm: greedily evict the activation with the highest memory/recompute_time
ratio until the estimated peak memory is within budget. Propagates side-effect
costs transitively when an evicted activation's consumers must now also recompute
its inputs.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple, Any

import torch
import torch.fx as fx

from graph_prof import GraphProfiler, NodeType


# =============================================================================
# Data structures
# =============================================================================

@dataclass
class ActivationInfo:
    node: fx.Node
    name: str
    memory_bytes: int          # bytes of this tensor's output
    op_runtime_ms: float       # measured runtime of the op itself
    created_at: int            # node index in the graph
    last_fwd_use: int          # last node index that reads it in forward
    first_bwd_use: Optional[int]
    last_bwd_use: Optional[int]
    recomp_time: float = 0.0   # cumulative recomputation cost (grows as deps evicted)
    recomp_srcs: Set[str] = field(default_factory=set)  # direct activation inputs
    recompute_ratio: float = 0.0   # memory / recomp_time — the greedy key
    recompute: bool = False


@dataclass
class ACDecision:
    retain: List[str] = field(default_factory=list)
    recompute: List[str] = field(default_factory=list)
    baseline_peak: float = 0.0     # bytes
    projected_peak: float = 0.0    # bytes (after simulation)
    memory_saved: float = 0.0      # bytes
    iteration_log: List[Dict] = field(default_factory=list)


# =============================================================================
# Internal helpers
# =============================================================================

def _build_activation_infos(profiler: GraphProfiler) -> Dict[str, ActivationInfo]:
    """
    Build one ActivationInfo per activation using profiler measurements.
    Recomputation sources are the direct activation inputs of each node
    (parameters and placeholders are always available, so they are excluded).
    """
    act_names: Set[str] = {a.name for a in profiler.activation_nodes}
    infos: Dict[str, ActivationInfo] = {}

    for act in profiler.activation_nodes:
        static = profiler.act_info[act]
        mem_bytes = profiler._node_output_mem.get(act.name, 0)
        rt_ms = profiler.avg_runtimes.get(act.name, 0.0)

        recomp_srcs: Set[str] = set()
        for inp in act.all_input_nodes:
            if inp.name in act_names:
                recomp_srcs.add(inp.name)

        ai = ActivationInfo(
            node=act,
            name=act.name,
            memory_bytes=mem_bytes,
            op_runtime_ms=rt_ms,
            created_at=static["created_at"],
            last_fwd_use=static["last_fwd_use"],
            first_bwd_use=static["first_bwd_use"],
            last_bwd_use=static["last_bwd_use"],
            recomp_time=rt_ms,
            recomp_srcs=recomp_srcs,
        )
        ai.recompute_ratio = mem_bytes / max(rt_ms, 1e-6)
        infos[act.name] = ai

    return infos


def _precompute_peak_contributors(
        profiler: GraphProfiler) -> Tuple[float, Set[str]]:
    """
    Identify which activations are alive at the forward+backward peak node.
    Returns (baseline_peak_bytes, set_of_activation_names_alive_at_peak).

    Replays the alive-set from the start up to the peak node in O(N) instead
    of re-running the full simulation after every greedy step.
    """
    if not profiler.memory_timeline:
        return 0.0, set()

    fwdbwd = [e for e in profiler.memory_timeline
              if profiler.node_region.get(
                  profiler._name_to_node.get(e["node_name"]))
              in ("forward", "loss", "backward")]
    candidates = fwdbwd if fwdbwd else profiler.memory_timeline
    peak_entry = max(candidates, key=lambda e: e["total_memory"])
    baseline_peak = peak_entry["total_memory"]
    peak_node_name = peak_entry["node_name"]

    act_names: Set[str] = {a.name for a in profiler.activation_nodes}
    alive: Dict[fx.Node, int] = {}

    for node in profiler.nodes_list:
        mem = profiler._node_output_mem.get(node.name, 0)
        if mem > 0 and node.op != "output":
            alive[node] = mem
        for inp in node.all_input_nodes:
            if profiler.last_user.get(inp) == node:
                alive.pop(inp, None)
        if node.name == peak_node_name:
            break

    peak_alive_acts: Set[str] = {n.name for n in alive if n.name in act_names}
    return baseline_peak, peak_alive_acts


def simulate_peak_memory(
        profiler: GraphProfiler,
        recomputed_names: Set[str]) -> Tuple[float, List[Dict]]:
    """
    Full memory simulation with adjusted last_user for recomputed activations.

    Recomputed activations are freed after their last_fwd_use instead of
    being kept through backward, so the peak during the idle period drops.
    Returns (peak_bytes, timeline) where timeline has one entry per node.
    """
    act_map = {a.name: a for a in profiler.activation_nodes}
    adjusted_last_user: Dict[fx.Node, fx.Node] = dict(profiler.last_user)

    for name in recomputed_names:
        if name in act_map:
            act = act_map[name]
            info = profiler.act_info[act]
            free_at_node = profiler.nodes_list[info["last_fwd_use"]]
            adjusted_last_user[act] = free_at_node

    alive: Dict[fx.Node, int] = {}
    timeline: List[Dict] = []

    for node in profiler.nodes_list:
        mem = profiler._node_output_mem.get(node.name, 0)
        if mem > 0 and node.op != "output":
            alive[node] = mem
        for inp in node.all_input_nodes:
            if adjusted_last_user.get(inp) == node:
                alive.pop(inp, None)
        total = sum(alive.values())
        bd = {nt: 0 for nt in NodeType}
        for alive_n, alive_mem in alive.items():
            bd[profiler.node_type_map.get(alive_n, NodeType.OTHER)] += alive_mem
        timeline.append({"node_name": node.name, "total_memory": total, "breakdown": bd})

    # Restrict to fwd+bwd region so the peak is comparable to avg_fwdbwd_peak
    # (the optimizer step can spike higher and is not affected by AC).
    fwdbwd = [e for e in timeline
              if profiler.node_region.get(
                  profiler._name_to_node.get(e["node_name"]))
              in ("forward", "loss", "backward")]
    peak = max((e["total_memory"] for e in (fwdbwd or timeline)), default=0.0)
    return peak, timeline


# =============================================================================
# Main algorithm
# =============================================================================

def mu_two_algorithm(
        profiler: GraphProfiler,
        memory_budget: Optional[float] = None) -> ACDecision:
    """
    Greedy mu-TWO algorithm: repeatedly evict the activation with the highest
    memory/recompute_time ratio until estimated peak <= memory_budget.

    When activation A is evicted, every remaining candidate B that depended on A
    inherits A's recomputation cost (transitive side-effect propagation).

    Args:
        profiler:       Populated GraphProfiler (aggregate_stats() already called).
        memory_budget:  Target peak bytes. Defaults to removing 50% of total
                        activation memory from the peak.
    Returns:
        ACDecision with retain/recompute lists and projected memory savings.
    """
    decision = ACDecision()
    decision.baseline_peak = (profiler.avg_fwdbwd_peak
                               if profiler.avg_fwdbwd_peak > 0
                               else profiler.avg_peak_memory)

    if memory_budget is None:
        total_act_mem = sum(
            profiler._node_output_mem.get(a.name, 0)
            for a in profiler.activation_nodes)
        memory_budget = decision.baseline_peak - total_act_mem * 0.5

    infos = _build_activation_infos(profiler)
    baseline_peak, peak_alive_acts = _precompute_peak_contributors(profiler)

    estimated_peak = baseline_peak
    recomputed: Set[str] = set()
    candidates: Dict[str, ActivationInfo] = dict(infos)

    while estimated_peak > memory_budget and candidates:
        # Pick activation with best memory/compute tradeoff
        best_name = max(candidates, key=lambda n: candidates[n].recompute_ratio)
        best = candidates.pop(best_name)
        best.recompute = True
        recomputed.add(best_name)

        # Fast O(1) peak update: only subtract if alive at the peak node
        if best_name in peak_alive_acts:
            estimated_peak -= best.memory_bytes
            peak_alive_acts.discard(best_name)

        # Side-effect propagation: candidates that depended on `best` now
        # must also bear the cost of recomputing best's own inputs
        for ai in candidates.values():
            if best_name in ai.recomp_srcs:
                ai.recomp_srcs.discard(best_name)
                ai.recomp_srcs.update(best.recomp_srcs)
                ai.recomp_time += best.recomp_time
                ai.recompute_ratio = ai.memory_bytes / max(ai.recomp_time, 1e-6)

        decision.iteration_log.append({
            "step": len(decision.iteration_log) + 1,
            "evicted": best_name,
            "memory_mb": best.memory_bytes / (1024 * 1024),
            "recomp_ms": best.recomp_time,
            "ratio": best.recompute_ratio,
            "est_peak_mb": estimated_peak / (1024 * 1024),
        })

    # One full simulation for accurate final peak
    decision.projected_peak, _ = simulate_peak_memory(profiler, recomputed)
    decision.memory_saved = decision.baseline_peak - decision.projected_peak
    decision.recompute = [n for n in infos if infos[n].recompute]
    decision.retain = [n for n in infos if not infos[n].recompute]
    return decision


def budget_sweep(
        profiler: GraphProfiler,
        fractions: Optional[List[float]] = None) -> List[Tuple[float, ACDecision]]:
    """
    Run mu_two_algorithm at several budget levels to generate a Pareto curve.
    fractions: list of values in (0, 1] — budget = fraction * baseline_peak.
    """
    if fractions is None:
        fractions = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50]

    baseline = (profiler.avg_fwdbwd_peak
                if profiler.avg_fwdbwd_peak > 0
                else profiler.avg_peak_memory)
    results = []
    for frac in fractions:
        budget = baseline * frac
        decision = mu_two_algorithm(profiler, memory_budget=budget)
        results.append((frac, decision))
    return results


def format_ac_decision(decision: ACDecision) -> str:
    MB = 1024 * 1024
    lines = []
    w = lines.append
    w("=" * 70)
    w("ACTIVATION CHECKPOINTING DECISION")
    w("=" * 70)
    w(f"Baseline peak  : {decision.baseline_peak / MB:.3f} MB")
    w(f"Projected peak : {decision.projected_peak / MB:.3f} MB")
    w(f"Memory saved   : {decision.memory_saved / MB:.3f} MB "
      f"({decision.memory_saved / max(decision.baseline_peak, 1) * 100:.1f}%)")
    w(f"\nRetain  ({len(decision.retain)} activations): "
      + ", ".join(decision.retain[:10])
      + (" ..." if len(decision.retain) > 10 else ""))
    w(f"Recompute ({len(decision.recompute)} activations): "
      + ", ".join(decision.recompute[:10])
      + (" ..." if len(decision.recompute) > 10 else ""))

    if decision.iteration_log:
        w(f"\n{'Step':>4} {'Evicted':<35} {'Mem(MB)':>8} "
          f"{'Recomp(ms)':>11} {'Ratio':>10} {'EstPeak(MB)':>12}")
        w("-" * 84)
        for entry in decision.iteration_log:
            w(f"{entry['step']:>4} {entry['evicted']:<35} "
              f"{entry['memory_mb']:>8.3f} {entry['recomp_ms']:>11.4f} "
              f"{entry['ratio']:>10.1f} {entry['est_peak_mb']:>12.3f}")
    w("=" * 70)
    return "\n".join(lines)
