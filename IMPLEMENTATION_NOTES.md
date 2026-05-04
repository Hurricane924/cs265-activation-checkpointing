how # CS265 Project Implementation Notes — Joy Lai

## Files Written

| File | Phase | Lines | Purpose |
|------|-------|-------|---------|
| `graph_prof.py` | 1 | 354 | Graph profiler — runtime measurement + memory simulation |
| `ac_algorithm.py` | 2 | 296 | μ-TWO greedy activation checkpointing algorithm |
| `graph_rewriter.py` | 3 | 292 | FX graph rewriter — inserts recomputation subgraphs |
| `run_joy.py` | Entry | 356 | Ties all phases together + generates plots |

Run with: `python run_joy.py` (CUDA GPU required)

---

## Phase 1 — `graph_prof.py`

### What it does
Executes the joint forward+backward+optimizer FX graph node-by-node, collecting
per-node runtime (CUDA events) and simulating GPU memory usage via an alive-set.

### Static analysis (runs once in `__init__`)

1. **Find sentinel nodes** — scans for three landmark nodes that mark phase transitions:
   - `torch.ops.separator.sep.default` → end of forward pass (`sep_idx`)
   - `torch.ops.separator.sep_backward.default` → start of backward (`sep_backward_idx`)
   - `torch.ops.aten._fused_adam.default` → start of optimizer (`fused_adam_idx`)
   - Fallback: if no `_fused_adam`, finds first `_foreach_*` node after `sep_backward`

2. **Region classification** — labels every node as one of four regions:
   - `forward` : index ≤ sep_idx
   - `loss`    : sep_idx < index < sep_backward_idx
   - `backward`: sep_backward_idx ≤ index < optimizer_start_idx
   - `optimizer`: index ≥ optimizer_start_idx

3. **Tensor type extraction** — reads directly from `_fused_adam.args`:
   - `args[0]` → param nodes (PARAM)
   - `args[1]` → gradient nodes (GRAD)
   - `args[2..5]` → optimizer state nodes (OPT_STATE: exp_avg, exp_avg_sq, max_exp_avg_sq, step)
   - Propagates types to `getitem` output nodes (two levels deep)

4. **Activation identification** — a node is an activation if:
   - Its region is `"forward"`
   - Its op is `CALL_FUNCTION` or `CALL_METHOD`
   - It is not in `param_nodes`
   - At least one of its users is in the `"backward"` region

5. **Idle span analysis** — for each activation records:
   - `created_at`: index when tensor was produced
   - `last_fwd_use`: last node in forward/loss that reads it
   - `first_bwd_use`: first node in backward that reads it
   - `last_bwd_use`: last node in backward that reads it
   - `idle_span = first_bwd_use - last_fwd_use` — steps tensor sits unused

6. **`last_user` precomputation** — walks graph in reverse; first appearance of a
   node as input = its last use. Used by memory simulation to know when to free.

### Runtime hooks

**`run_node(n)`**
- Creates fresh CUDA `Event` objects per node (avoids state carryover)
- Order: `synchronize` → `start.record` → execute → `end.record` → `synchronize` → `elapsed_time`
- Computes output size via `_tensor_mem(result)` = `element_size * nelement` (not `memory_allocated()`)
- Updates alive-set: add new tensor, remove inputs at their `last_user`
- Snapshots `{node_name, total_memory, breakdown_by_type}` to timeline

**`run()`**
- Resets `_alive` and `_timeline` at the start of each iteration
- After execution: records overall peak and separate fwd+bwd peak

**`aggregate_stats()`** — averages runtimes and peaks across measurement iterations

**`print_stats()`** — prints region timing table, peak breakdown, activation idle span table

### Key design decisions
- Two separate peaks: overall (all regions) and fwd+bwd (what AC can target)
- `garbage_collect_values=True` passed to parent so FX frees tensors at last use
  during execution, matching the alive-set simulation
- String-free boundary detection: uses exact `node.target == torch.ops.separator.sep.default`

---

## Phase 2 — `ac_algorithm.py`

### What it does
Implements the μ-TWO greedy algorithm from the MLSys 2023 paper. Decides which
activations to checkpoint (retain in memory) vs recompute (discard after forward,
recreate just before backward needs them).

### Data structures

**`ActivationInfo`** (per activation)
- Static: node, name, memory_bytes, op_runtime_ms, lifetime indices
- Dynamic (updated during greedy): recomp_time, recomp_srcs, recompute_ratio
- Output: recompute (bool)

**`ACDecision`** (algorithm output)
- retain / recompute: lists of activation names
- baseline_peak, projected_peak, memory_saved (bytes)
- iteration_log: per-step record of what was evicted and why

### Algorithm: `mu_two_algorithm(profiler, memory_budget)`

1. Build `ActivationInfo` for each activation from profiler measurements
2. Precompute which activations are alive at the baseline peak node (`_precompute_peak_contributors`)
3. Greedy loop (while estimated_peak > budget and candidates remain):
   - **Select**: pick activation with highest `memory_bytes / max(recomp_time, 1e-6)` ratio
   - **Fast update**: if evicted activation was alive at peak, subtract its memory
   - **Side-effect propagation**: for every remaining candidate B where evicted A ∈ B.recomp_srcs:
     - `B.recomp_srcs.discard(A)` + `B.recomp_srcs.update(A.recomp_srcs)`
     - `B.recomp_time += A.recomp_time`  (transitive cost inheritance)
     - Recompute B's ratio — it decreases, making B less attractive to evict
4. One full `simulate_peak_memory` call for accurate final projected peak

### `simulate_peak_memory(profiler, recomputed_names)`
Replays the alive-set with adjusted `last_user`: recomputed activations are freed
at `last_fwd_use` instead of `last_bwd_use`. Returns (peak_bytes, full_timeline).
This timeline is used for the post-AC memory plot.

### Why fast peak estimation works
Peak memory is almost always in early backward (all forward activations still alive).
By precomputing which activations overlap the peak, each greedy step is O(1)
instead of O(graph_size). One accurate simulation at the end corrects any drift.

### `budget_sweep(profiler, fractions)`
Runs the algorithm at 10 budget levels (95%→50% of baseline) for the Pareto plot.

---

## Phase 3 — `graph_rewriter.py`

### What it does
Modifies the FX `GraphModule` in-place. For each recomputed activation:
1. Finds available inputs (traces backward through dependency graph)
2. Extracts a minimal recomputation subgraph
3. Inserts it before the activation's first backward use
4. Redirects all backward uses from the original to the recomputed node

### Key functions

**`replace_subsequent_uses_of(graph, old_node, new_node)`**
- Iterates graph in reverse; stops at `new_node`; redirects any use of `old_node` → `new_node`
- Snapshots `dict(old_node.users)` before iterating — `node.users` is a live dict that
  mutates during `replace_input_with`, causing `RuntimeError` without the snapshot

**`find_recomp_inputs(act_node, retained_names, all_act_names)`**
- BFS backward from `act_node`'s inputs
- If input is a recomputed activation: trace through it (add its inputs to queue)
- If input is available (placeholder, param, retained activation): add to result
- Deduplicates while preserving order (handles skip connections in ResNet)

**`convert_inplace_to_outofplace(gm)`**
- Swaps `relu_` → `relu`, `silu_` → `silu`, etc.
- Required so `_extract_graph_with_inputs_outputs` can identify distinct output tensors
- Without this, subgraph extraction silently fails for ResNet-style networks

**`apply_ac_to_graph(gm, profiler, decision)`**
- Converts in-place ops first
- Sorts recomputed activations by `first_bwd_use` (earliest first) — FX linked-list
  pointers are stable so earlier insertions don't shift later insertion points
- For each activation: find inputs → extract subgraph → insert before first_bwd_use →
  redirect backward uses via `replace_subsequent_uses_of`
- Calls `gm.graph.lint()` + `gm.recompile()` at the end

**`verify_correctness(original_gm, modified_gm, flat_args)`**
- Clones all inputs independently (optimizer does in-place mutations)
- Runs both graphs, recursively flattens all output tensors
- Two tolerances: tight (1e-4) for most outputs, loose (0.5) for optimizer states
  (recomputation changes float rounding → small divergence in Adam momentum)

---

## Entry Point — `run_joy.py`

### Flow
```
DummyModel setup (10 layers, dim=256, batch=64)
    ↓
Phase 1: compile(train_step, graph_transformation)
         → GraphProfiler: 2 warmup + 3 measure iterations
         → aggregate_stats(), print_stats()
    ↓
Phase 2: mu_two_algorithm(profiler, budget=0.75 * baseline_peak)
         → format_ac_decision() printed
    ↓
Phase 3: deepcopy(gm) → apply_ac_to_graph() → verify_correctness()
    ↓
Plots:   memory_timeline.png  +  pareto.png
```

### Memory timeline plot (`memory_timeline.png`)
- **X axis**: node index (0 to N)
- **Y axis**: MB alive at that step (from alive-set simulation)
- **Blue solid**: baseline memory (from `profiler.memory_timeline`)
- **Red dashed**: post-AC memory (from `simulate_peak_memory`)
- **Dotted vertical lines**: forward end, backward start, optimizer start
- **Shaded regions**: forward (blue), loss (orange), backward (red), optimizer (green)
- **Arrows**: annotate baseline peak and AC peak values
- Expected behavior: AC curve has a lower peak during early backward (activations freed
  earlier), possibly a longer tail if recomputation ops extend the backward region

### Pareto plot (`pareto.png`)
- X axis: number of activations recomputed (proxy for compute overhead)
- Y axis: memory saved (MB)
- Runs `budget_sweep` at 10 budget levels from 95% down to 50% of baseline

---

## Bugs Fixed vs `Joy_Lai_old_wrong/graph_prof.py`

| # | Bug | Fix |
|---|-----|-----|
| 1 | CUDA sync before `end.record()` — measures wrong time | Moved sync after `end.record()` |
| 2 | `memory_allocated()` = total GPU memory, not tensor size | `element_size * nelement` on result |
| 3 | No alive-set / last_user / peak tracking | Full alive-set simulation added |
| 4 | Param nodes not excluded from activations | `and node not in self.param_nodes` |
| 5 | Loss-region users excluded from `last_fwd_use` | Check `region in ("forward","loss")` |
| 6 | `activation_nodes` is a set (unordered) | Changed to `List[fx.Node]` |
| 7 | Recompute cost = only own runtime | Phase 2 propagates transitive costs |
| 8 | No `run()` override — state bleeds across iterations | `run()` resets `_alive`/`_timeline` |
