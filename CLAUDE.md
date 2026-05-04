# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment setup

```bash
conda create -n cs265
conda activate cs265
conda install conda-forge::python=3.12 conda-forge::numpy=2.2.2 \
  pytorch::pytorch=2.5.1 pytorch::pytorch-cuda=12.4 -n cs265
pip install transformers torchvision   # for BERT and ResNet models
```

A CUDA GPU is required for meaningful timing results. On CPU, CUDA events are skipped and all memory measurements will be zero.

## Running the project

```bash
# Quick sanity check (DummyModel, ~30s on GPU)
python run_joy.py --model dummy

# Full runs
python run_joy.py --model resnet152 --budget 0.75
python run_joy.py --model bert      --budget 0.75

# Options
#   --model   dummy | resnet152 | bert
#   --budget  float 0–1, target peak as fraction of baseline (default 0.75)
#   --warmup  profiling warm-up iterations (default 2)
#   --measure profiling measurement iterations (default 3)
```

On Google Colab, open `colab_run.ipynb` — it mounts Drive, installs deps, and runs all three models with inline plots.

Starter code entry point (pre-implementation scaffold): `python starter_code.py`

## Architecture

The project implements activation checkpointing (AC) on PyTorch FX graphs. The key insight: activations (intermediate tensors) are computed in the forward pass but not needed until backward, sitting idle in GPU memory. AC frees them after forward and recomputes them on-demand during backward, trading compute for memory.

### How the graph is captured (`graph_tracer.py`)

`compile(train_step, graph_transformation)` traces `train_step` into a single flat FX graph covering forward + backward + optimizer using `make_fx` with fake tensors. It calls `graph_transformation(gm, flat_args)` on the first invocation, then executes the (possibly modified) graph on every subsequent call.

`SEPFunction` is a custom `torch.autograd.Function` that inserts identity sentinel ops into the graph:
- `torch.ops.separator.sep.default` — marks end of forward pass
- `torch.ops.separator.sep_backward.default` — marks start of backward pass

These are registered as real ops (via `torch.library`) so `make_fx` records them as visible nodes rather than inlining them.

The optimizer is captured by temporarily patching `torch._utils.is_compiling` to return `True`, which causes Adam to emit its full op sequence into the graph.

### Phase 1 — `graph_prof.py`

`GraphProfiler(fx.Interpreter)` runs the graph node-by-node. In `__init__` it performs static analysis once:

1. Scans for the three sentinel nodes by exact `node.target` comparison to find phase boundaries (`sep_idx`, `sep_backward_idx`, `optimizer_start_idx`).
2. Classifies every node into `forward / loss / backward / optimizer` regions by index.
3. Extracts `param_nodes`, `grad_nodes`, `opt_state_nodes` from `_fused_adam.args[0..5]` (or falls back to `_foreach_*` detection).
4. Identifies activations: forward `CALL_FUNCTION`/`CALL_METHOD` nodes (not params) with at least one backward-region user.
5. Computes idle spans (`first_bwd_use - last_fwd_use`) and precomputes `last_user` by reverse graph walk.

`run_node` wraps each op with CUDA events (`synchronize → start.record → op → end.record → synchronize → elapsed_time`) and updates an alive-set (`_alive: Dict[Node, bytes]`) that adds the output tensor size and removes inputs at their `last_user`. This alive-set simulates GPU memory without calling `torch.cuda.memory_allocated()`. After each node it snapshots `{node_name, total_memory, breakdown_by_NodeType}` to a timeline.

`aggregate_stats()` must be called after profiling to populate `avg_runtimes`, `avg_peak_memory`, `avg_fwdbwd_peak`, and `memory_timeline`.

### Phase 2 — `ac_algorithm.py`

`mu_two_algorithm(profiler, memory_budget)` implements the μ-TWO greedy algorithm:

- Builds `ActivationInfo` per activation (memory, runtime, recomp_srcs = direct activation inputs).
- Precomputes which activations are alive at the peak node (`_precompute_peak_contributors`) so each greedy step can update the estimated peak in O(1).
- Greedy loop: repeatedly evicts the activation with highest `memory_bytes / recomp_time`. When activation A is evicted, all remaining candidates B where `A ∈ B.recomp_srcs` inherit A's recompute cost transitively (`B.recomp_time += A.recomp_time`).
- Runs one full `simulate_peak_memory` at the end for the accurate projected peak.

`simulate_peak_memory` replays the alive-set with `last_user` adjusted: recomputed activations are freed at `last_fwd_use` instead of `last_bwd_use`.

`budget_sweep` runs the algorithm at 10 budget levels for Pareto analysis.

### Phase 3 — `graph_rewriter.py`

`apply_ac_to_graph(gm, profiler, decision)`:

1. Calls `convert_inplace_to_outofplace` to swap `relu_` → `relu` etc. (required for `_extract_graph_with_inputs_outputs` to identify distinct outputs in ResNet-style graphs).
2. Sorts recomputed activations by `first_bwd_use` to ensure FX linked-list pointer stability during insertion.
3. For each recomputed activation: `find_recomp_inputs` BFS-walks backward through deps (tracing through other recomputed nodes), calls `_extract_graph_with_inputs_outputs` to get the minimal recomputation subgraph, inserts it with `inserting_before(first_bwd_node)`, and calls `replace_subsequent_uses_of` to redirect backward uses.

`replace_subsequent_uses_of` snapshots `dict(old_node.users)` before iterating — `node.users` is a live dict that mutates during `replace_input_with`, causing silent bugs without the snapshot.

### Data flow between phases

```
graph_tracer.compile()
    └─ GraphProfiler.__init__()  →  static analysis (node regions, activations, last_user)
    └─ GraphProfiler.run() ×N    →  _node_runtimes, _node_output_mem, _timelines
    └─ aggregate_stats()         →  avg_runtimes, avg_fwdbwd_peak, memory_timeline

mu_two_algorithm(profiler)       →  ACDecision (retain/recompute lists, projected_peak)

apply_ac_to_graph(gm, profiler, decision)  →  modified GraphModule
```

### Key invariants to maintain

- `NodeType.OPT_STATE` must not be classified as `ACT` — `param_nodes` exclusion in activation detection handles this for parameters but optimizer states are excluded by region (`optimizer` region nodes are never checked for backward users).
- The alive-set in `run_node` and in `simulate_peak_memory` must use `last_user` (not `node.users` directly) to correctly model free-after-last-use semantics — this mirrors what `fx.Interpreter` does internally when `garbage_collect_values=True`.
- `_extract_graph_with_inputs_outputs` requires in-place ops to be converted first; otherwise it cannot identify the activation as a distinct output.
