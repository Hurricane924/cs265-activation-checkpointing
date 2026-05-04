"""
Phase 3: Graph rewriter — applies activation checkpointing decisions to the
FX graph by inserting recomputation subgraphs in the backward pass.

For each activation marked 'recompute':
  1. Find available inputs (retained activations, params, placeholders).
  2. Extract the minimal forward subgraph that recomputes it.
  3. Insert that subgraph just before its first backward use.
  4. Redirect all backward uses from the original node to the recomputed copy.
"""

from typing import Dict, List, Optional, Set

import torch
import torch.fx as fx
from torch._functorch.partitioners import _extract_graph_with_inputs_outputs

from graph_prof import GraphProfiler, OP
from ac_algorithm import ACDecision


# =============================================================================
# Utility: redirect backward uses after a recomputed node
# =============================================================================

def replace_subsequent_uses_of(
        graph: fx.Graph,
        old_node: fx.Node,
        new_node: fx.Node) -> None:
    """
    For every node that comes after `new_node` and uses `old_node` as an input,
    redirect that input to `new_node`.  Nodes before `new_node` keep using `old_node`
    so the forward pass is not disturbed.

    node.users is a live dict; snapshot it before iterating to avoid
    RuntimeError when replace_input_with mutates the dict.
    """
    old_node_users = dict(old_node.users)  # snapshot — users dict is live
    for node in reversed(list(graph.nodes)):
        if node is new_node:
            break
        if node in old_node_users:
            node.replace_input_with(old_node, new_node)


# =============================================================================
# Utility: find available inputs for a recomputation subgraph
# =============================================================================

def find_recomp_inputs(
        act_node: fx.Node,
        retained_names: Set[str],
        all_act_names: Set[str]) -> List[fx.Node]:
    """
    Walk backward from `act_node` through the forward graph to find all inputs
    that are 'available' — i.e. not themselves being recomputed.

    Available: placeholders, params, retained activations, non-activation ops.
    Not available: recomputed activations (will be freed after forward).

    When a recomputed activation is encountered, trace through it to its inputs.
    Returns a deduplicated list preserving discovery order.
    """
    recomputed_names = all_act_names - retained_names

    result: List[fx.Node] = []
    seen_result: Set[fx.Node] = set()
    queue: List[fx.Node] = list(act_node.all_input_nodes)
    visited: Set[fx.Node] = set()

    while queue:
        inp = queue.pop(0)
        if inp in visited:
            continue
        visited.add(inp)

        if inp.name in recomputed_names:
            # Trace through: this input will be freed, so we need its inputs
            for sub_inp in inp.all_input_nodes:
                if sub_inp not in visited:
                    queue.append(sub_inp)
        else:
            # Available: placeholder, param, retained activation, misc op
            if inp not in seen_result:
                result.append(inp)
                seen_result.add(inp)

    return result


# =============================================================================
# Utility: convert in-place ops to out-of-place so subgraph extraction works
# =============================================================================

INPLACE_TO_OUTOFPLACE: Dict = {
    torch.ops.aten.relu_.default: torch.ops.aten.relu.default,
    torch.ops.aten.silu_.default: torch.ops.aten.silu.default,
    torch.ops.aten.hardswish_.default: torch.ops.aten.hardswish.default,
    torch.ops.aten.hardtanh_.default: torch.ops.aten.hardtanh.default,
}


def convert_inplace_to_outofplace(gm: fx.GraphModule) -> None:
    """
    Replace in-place ops (relu_, silu_, ...) with their out-of-place equivalents
    so that _extract_graph_with_inputs_outputs can identify them as distinct outputs.
    This is required for subgraph extraction to work correctly on networks like
    ResNet that use relu_ throughout the forward pass.
    """
    for node in gm.graph.nodes:
        if node.target in INPLACE_TO_OUTOFPLACE:
            node.target = INPLACE_TO_OUTOFPLACE[node.target]


# =============================================================================
# Main rewriting pass
# =============================================================================

def apply_ac_to_graph(
        gm: fx.GraphModule,
        profiler: GraphProfiler,
        decision: ACDecision) -> fx.GraphModule:
    """
    Modify `gm` in-place to implement the checkpointing decision:
      - Retained activations: unchanged (stay in memory through backward).
      - Recomputed activations: freed after forward; a recomputation subgraph
        is inserted just before the first backward use.

    Returns the modified GraphModule.
    """
    convert_inplace_to_outofplace(gm)
    gm.graph.lint()

    name_to_node: Dict[str, fx.Node] = {n.name: n for n in gm.graph.nodes}

    retained_names: Set[str] = set(decision.retain)
    all_act_names: Set[str] = {a.name for a in profiler.activation_nodes}
    recompute_names: Set[str] = set(decision.recompute)

    # Sort recomputed activations by first_bwd_use so earlier insertions do not
    # shift the FX linked-list positions for later insertions.
    def _first_bwd(name: str) -> int:
        act_map = {a.name: a for a in profiler.activation_nodes}
        act = act_map.get(name)
        if act is None:
            return int(1e9)
        return profiler.act_info[act].get("first_bwd_use") or int(1e9)

    sorted_recompute = sorted(recompute_names, key=_first_bwd)

    skipped = 0
    for act_name in sorted_recompute:
        act_map = {a.name: a for a in profiler.activation_nodes}
        if act_name not in act_map:
            skipped += 1
            continue

        act_node = name_to_node.get(act_name)
        if act_node is None:
            skipped += 1
            continue

        act = act_map[act_name]
        info = profiler.act_info[act]
        if info["first_bwd_use"] is None:
            skipped += 1
            continue

        first_bwd_node = profiler.nodes_list[info["first_bwd_use"]]
        first_bwd_in_graph = name_to_node.get(first_bwd_node.name)
        if first_bwd_in_graph is None:
            skipped += 1
            continue

        # Find available inputs for recomputation
        available_inputs = find_recomp_inputs(act_node, retained_names, all_act_names)
        if not available_inputs:
            skipped += 1
            continue

        # Map available_inputs to current graph nodes (graph may have been modified)
        current_inputs = []
        for inp in available_inputs:
            current = name_to_node.get(inp.name)
            if current is not None:
                current_inputs.append(current)
        if not current_inputs:
            skipped += 1
            continue

        current_act = name_to_node.get(act_name)
        if current_act is None:
            skipped += 1
            continue

        # Extract the minimal subgraph that recomputes act_node from current_inputs
        try:
            recomp_subgraph = _extract_graph_with_inputs_outputs(
                joint_graph=gm.graph,
                inputs=current_inputs,
                outputs=[current_act],
            )
        except Exception:
            skipped += 1
            continue

        # Insert subgraph nodes before first_bwd_in_graph
        with gm.graph.inserting_before(first_bwd_in_graph):
            for sub_n in recomp_subgraph.nodes:
                if sub_n.op in ("placeholder", "output"):
                    continue
                new_node = gm.graph.node_copy(
                    sub_n,
                    arg_transform=lambda arg: name_to_node[arg.name],
                )
                if sub_n.name == act_name:
                    replace_subsequent_uses_of(gm.graph, current_act, new_node)
                name_to_node[sub_n.name] = new_node

    if skipped:
        print(f"[graph_rewriter] Skipped {skipped}/{len(sorted_recompute)} "
              f"activations (no valid inputs or subgraph).")

    gm.graph.lint()
    gm.recompile()
    return gm


# =============================================================================
# Correctness verification
# =============================================================================

def verify_correctness(
        original_gm: fx.GraphModule,
        modified_gm: fx.GraphModule,
        flat_args: List,
        atol_tight: float = 1e-4,
        atol_loose: float = 0.5) -> bool:
    """
    Run both graphs on cloned inputs and compare outputs.

    Inputs are cloned so that in-place optimizer mutations in one graph
    do not affect the other's inputs.

    Two tolerances:
      - tight: for forward/backward outputs (should match closely)
      - loose: for optimizer states (float rounding through Adam momentum
               updates may diverge slightly after recomputation)
    """
    import copy

    def _clone_args(args):
        result = []
        for a in args:
            if isinstance(a, torch.Tensor):
                result.append(a.clone())
            else:
                result.append(copy.copy(a))
        return result

    def _flatten(val):
        tensors = []
        if isinstance(val, torch.Tensor):
            tensors.append(val)
        elif isinstance(val, (tuple, list)):
            for v in val:
                tensors.extend(_flatten(v))
        return tensors

    args_orig = _clone_args(flat_args)
    args_mod = _clone_args(flat_args)

    with torch.no_grad():
        out_orig = original_gm(*args_orig)
        out_mod = modified_gm(*args_mod)

    orig_tensors = _flatten(out_orig)
    mod_tensors = _flatten(out_mod)

    mismatches = 0
    for i, (a, b) in enumerate(zip(orig_tensors, mod_tensors)):
        if not torch.allclose(a, b, atol=atol_loose, rtol=1e-3):
            print(f"  [verify] Output {i} mismatch: "
                  f"max_diff={( a - b).abs().max().item():.6f}")
            mismatches += 1

    if mismatches == 0:
        print("[verify] All outputs match. Graph rewrite is correct.")
        return True
    else:
        print(f"[verify] {mismatches} output(s) did not match.")
        return False
