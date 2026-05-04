# `graph_prof.py` — Line-by-Line Explanation

This file implements `GraphProfiler`, the Phase 1 component of the activation
checkpointing project. It executes a PyTorch FX computational graph node-by-node
and collects two things: **how long each operation takes** and **how much GPU memory
is live at each step**. The results feed directly into the Phase 2 algorithm that
decides which activations to recompute.

---

## Table of Contents
1. [Imports and Enums](#1-imports-and-enums)
2. [Class declaration — why inherit `fx.Interpreter`?](#2-class-declaration)
3. [`__init__` — Static Analysis](#3-__init__--static-analysis)
   - [3a. Find phase-boundary sentinel nodes](#3a-find-phase-boundary-sentinel-nodes)
   - [3b. Classify every node into a region](#3b-classify-every-node-into-a-region)
   - [3c. Identify params, grads, optimizer states](#3c-identify-params-grads-optimizer-states)
   - [3d. Assign NodeType to every node](#3d-assign-nodetype-to-every-node)
   - [3e. Identify activation nodes](#3e-identify-activation-nodes)
   - [3f. Static lifetime analysis — idle spans](#3f-static-lifetime-analysis--idle-spans)
   - [3g. Precompute `last_user`](#3g-precompute-last_user)
   - [3h. Runtime storage variables](#3h-runtime-storage-variables)
4. [`_tensor_mem` — Output size calculator](#4-_tensor_mem--output-size-calculator)
5. [`run` — Per-iteration entry point](#5-run--per-iteration-entry-point)
6. [`run_node` — Per-node measurement](#6-run_node--per-node-measurement)
7. [`reset_stats`](#7-reset_stats)
8. [`aggregate_stats`](#8-aggregate_stats)
9. [`print_stats`](#9-print_stats)
10. [How to use `GraphProfiler`](#10-how-to-use-graphprofiler)
11. [Data flow diagram](#11-data-flow-diagram)

---

## 1. Imports and Enums

```python
import operator
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.fx as fx
```

- `operator` — needed to recognize `operator.getitem` calls when parsing Adam's output
  nodes (Adam returns a tuple; `getitem` extracts individual tensors from it).
- `torch.fx` — provides `fx.Interpreter` (the base class) and `fx.Node`/`fx.GraphModule`
  types used throughout.

```python
class OP(str, Enum):
    CALL_FUNCTION = "call_function"
    CALL_MODULE   = "call_module"
    CALL_METHOD   = "call_method"
    GET_ATTR      = "get_attr"
    OUTPUT        = "output"
    PLACEHOLDER   = "placeholder"
```

Every node in an FX graph has a `.op` field that is one of these six string values.
This enum gives them readable names so we can write `node.op == OP.PLACEHOLDER`
instead of `node.op == "placeholder"`.

| Op type | What it represents |
|---|---|
| `PLACEHOLDER` | An input argument to the graph (model weights, batch, optimizer states) |
| `CALL_FUNCTION` | A free function call, e.g. `torch.relu(x)` |
| `CALL_MODULE` | A call to a sub-module (rare after `make_fx` decomposition) |
| `CALL_METHOD` | A method call on a tensor, e.g. `x.sum()` |
| `GET_ATTR` | Reading an attribute from the graph module |
| `OUTPUT` | The return node — marks the end of the graph |

```python
class NodeType(Enum):
    PARAM     = 0   # model weight tensor
    ACT       = 1   # intermediate activation (forward op consumed in backward)
    GRAD      = 2   # gradient of a weight
    OPT_STATE = 3   # Adam exp_avg, exp_avg_sq, step counter
    OTHER     = 4   # loss scalar, misc temporaries
```

This is used to **categorize every tensor** that flows through the graph so we can
break down peak memory by type. The key category for this project is `ACT` —
activations are the only tensors we can eliminate with checkpointing.

---

## 2. Class Declaration

```python
class GraphProfiler(fx.Interpreter):
```

`fx.Interpreter` is a PyTorch class that walks an FX graph and executes each node
one at a time. It calls `run_node(n)` for each node and handles wiring up
inputs/outputs between nodes. By subclassing it we get to:
- **Override `run_node`** to wrap every operation with timing and memory tracking
- **Override `run`** to reset per-iteration state before execution begins
- **Add `__init__`** to perform static analysis of the graph structure before any execution

`garbage_collect_values=True` (passed to the parent) tells the interpreter to free
intermediate values as soon as their last consumer has run. This matches the
behavior our alive-set simulation assumes.

---

## 3. `__init__` — Static Analysis

Static analysis runs **once** when the profiler is constructed, before any actual
execution. It reads the graph structure to compute everything that can be derived
purely from the graph topology — regions, types, lifetimes — so that `run_node`
doesn't need to recompute these on every call.

```python
self.nodes_list = list(self.module.graph.nodes)
self.node_to_idx = {n: i for i, n in enumerate(self.nodes_list)}
```

`nodes_list` captures the graph's topological order as a plain Python list.
`node_to_idx` is an inverse lookup: given a node object, instantly get its position
in the graph. Both are used throughout the analysis to compare "which comes first."

---

### 3a. Find phase-boundary sentinel nodes

```python
for i, node in enumerate(self.nodes_list):
    if node.target == torch.ops.separator.sep.default:
        self.sep_idx = i
    elif node.target == torch.ops.separator.sep_backward.default:
        self.sep_backward_idx = i
    elif node.target == torch.ops.aten._fused_adam.default:
        self.fused_adam_idx = i
```

The FX graph for a full training step is **one flat sequence of nodes** — forward,
backward, and optimizer all concatenated. There are no labels saying "this is a
forward op." To know which region each node belongs to, we look for three
**sentinel nodes** that were deliberately inserted as landmarks:

| Sentinel | Inserted by | Marks |
|---|---|---|
| `separator.sep` | `SEPFunction.apply(loss)` in `train_step` | End of forward pass |
| `separator.sep_backward` | The `.backward()` of `sep` | Start of backward pass |
| `_fused_adam` | `optim.step()` with `fused=True` | Start of optimizer |

These are identity operations mathematically (they pass their input through unchanged)
but they create unique, searchable nodes in the graph.

**Fallback for `foreach` optimizer** (lines 56–62):

```python
self.optimizer_start_idx = self.fused_adam_idx
if self.optimizer_start_idx is None and self.sep_backward_idx is not None:
    for i in range(self.sep_backward_idx + 1, len(self.nodes_list)):
        if node.op == OP.CALL_FUNCTION and "_foreach_" in str(node.target):
            self.optimizer_start_idx = i
            break
```

When the optimizer is created with `foreach=True` instead of `fused=True`, there is
no single `_fused_adam` node — instead there are many separate `_foreach_add`,
`_foreach_mul`, etc. nodes. The fallback finds the **first** such node after
`sep_backward` and uses that as the optimizer boundary.

---

### 3b. Classify every node into a region

```python
for i, node in enumerate(self.nodes_list):
    if self.sep_idx is not None and i <= self.sep_idx:
        self.node_region[node] = "forward"
    elif self.sep_backward_idx is not None and i < self.sep_backward_idx:
        self.node_region[node] = "loss"
    elif self.optimizer_start_idx is not None and i < self.optimizer_start_idx:
        self.node_region[node] = "backward"
    else:
        self.node_region[node] = "optimizer"
```

Using the three index boundaries, every node is stamped with one of four region labels:

```
index:  0 ──────────── sep_idx ──── sep_bwd_idx ──── opt_start_idx ──── end
region: [   forward   ] [ loss ]   [   backward   ] [    optimizer     ]
```

- **forward**: all ops from the first placeholder through `sep` (inclusive)
- **loss**: the tiny gap between `sep` and `sep_backward` (just the loss computation)
- **backward**: from `sep_backward` through the last gradient op
- **optimizer**: Adam update ops

The four-way split matters because:
- Activations must be created in `forward` and consumed in `backward`
- Peak memory targets fwd+bwd only (optimizer temporarily spikes but AC can't reduce it)
- `last_fwd_use` for an activation includes both `forward` and `loss` regions

---

### 3c. Identify params, grads, optimizer states

```python
adam = self.nodes_list[self.fused_adam_idx]
self.param_nodes   = set(adam.args[0])   # list of weight nodes
self.grad_nodes    = set(adam.args[1])   # list of gradient nodes
for idx in range(2, min(len(adam.args), 6)):
    self.opt_state_nodes.update(adam.args[idx])  # exp_avg, exp_avg_sq, max_exp_avg_sq, step
```

The `_fused_adam` node takes all model weights, gradients, and optimizer states as
explicit arguments. Its signature is:

```
_fused_adam(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, steps, ...)
             ↑ pos 0  ↑ pos 1   ↑ pos 2    ↑ pos 3         ↑ pos 4      ↑ pos 5
```

Reading `args[0]` through `args[5]` directly gives us three sets of nodes that
represent every named tensor category except activations.

**Why this works:** Because `graph_tracer.py`'s `compile()` uses the "stateless"
tracing pattern — all parameters and optimizer states are lifted into explicit
function arguments. They appear as `PLACEHOLDER` nodes at the top of the graph,
and `_fused_adam` lists them all explicitly in its args.

---

### 3d. Assign NodeType to every node

```python
for node in self.nodes_list:
    if node in self.param_nodes:      → PARAM
    elif node in self.grad_nodes:     → GRAD
    elif node in self.opt_state_nodes:→ OPT_STATE
    else:                             → OTHER
```

Initial assignment: every node starts as one of PARAM/GRAD/OPT_STATE/OTHER.
Activations are not yet identified (that happens in step 5).

**Then handle Adam's output nodes** (lines 104–118):

```python
adam_out_type = {0: NodeType.PARAM, 1: NodeType.OPT_STATE, 2: NodeType.OPT_STATE}
for user in adam.users:          # e.g. getitem(%_fused_adam, 0)
    ntype = adam_out_type[user.args[1]]
    self.node_type_map[user] = ntype
    for sub_user in user.users:  # e.g. getitem(%getitem, 3)  — individual tensor
        self.node_type_map[sub_user] = ntype
```

`_fused_adam` returns a tuple of three lists: `(updated_params, updated_exp_avgs,
updated_exp_avg_sqs)`. These are extracted via nested `getitem` calls:

```
_fused_adam → getitem(result, 0) → getitem(params_list, i) → individual updated param
_fused_adam → getitem(result, 1) → getitem(exp_avgs_list, i) → individual updated exp_avg
```

Without this two-level propagation, the updated parameter nodes would remain labeled
`OTHER` and not show up in the `PARAM` memory breakdown.

---

### 3e. Identify activation nodes

```python
for node in self.nodes_list:
    if (self.node_region.get(node) == "forward"
            and node.op in (OP.CALL_FUNCTION, OP.CALL_METHOD)
            and node not in self.param_nodes
            and any(self.node_region.get(u) == "backward" for u in node.users)):
        self.node_type_map[node] = NodeType.ACT
        self.activation_nodes.append(node)
```

**Definition of an activation:** a tensor that is
1. Created by a compute op (not a placeholder/input) in the forward pass
2. Consumed by at least one op in the backward pass

This is the precise definition from the project spec. The four conditions enforce it:

| Condition | Why |
|---|---|
| `region == "forward"` | Must be created in forward, not backward or optimizer |
| `op in (CALL_FUNCTION, CALL_METHOD)` | Must be a compute op, not an input |
| `not in param_nodes` | Parameters pass through forward and are read in the optimizer update — they'd falsely qualify without this guard |
| `any user in "backward"` | Must actually be needed in backward (not just a forward-only intermediate) |

The collected `activation_nodes` list is **in topological order** (the same order as
`nodes_list`) because we iterate `nodes_list` sequentially. Order matters for Phase 3
graph rewriting.

---

### 3f. Static lifetime analysis — idle spans

```python
for act in self.activation_nodes:
    info = {"created_at": ..., "last_fwd_use": ...,
            "first_bwd_use": None, "last_bwd_use": None}
    for user in act.users:
        if region in ("forward", "loss"):
            info["last_fwd_use"] = max(info["last_fwd_use"], uidx)
        elif region == "backward":
            info["first_bwd_use"] = min(first_bwd_use, uidx)
            info["last_bwd_use"]  = max(last_bwd_use,  uidx)
```

For each activation tensor we record four positions in the graph (as node indices):

```
created_at                last_fwd_use   first_bwd_use              last_bwd_use
    |                          |               |                          |
    ↓                          ↓               ↓                          ↓
[forward ops ...] [loss] [backward ops .......................................]
                               ←── idle span ──→
```

**Idle span** = `first_bwd_use - last_fwd_use` — the number of graph steps during
which the activation is alive in memory but not being read. This is the window
where the tensor is wasted memory. Larger idle span = better candidate for
recomputation (it sits idle longer, and freeing it saves memory for more steps).

Early layers (layer 0's relu) have large idle spans — the backward pass processes
layers in reverse, so their gradients are computed last. Late layers (the final relu
before loss) have idle spans of nearly zero.

---

### 3g. Precompute `last_user`

```python
self.last_user: Dict[fx.Node, fx.Node] = {}
for node in reversed(self.nodes_list):
    for inp in node.all_input_nodes:
        if inp not in self.last_user:
            self.last_user[inp] = node
```

This answers: "for tensor X, which is the **last** node in the graph that uses X
as an input?"

**The trick:** walk the graph in **reverse** order. The first time we see tensor X
appear as an input (in reverse = the last time in forward order), record that node.
Skip if already recorded (already found a later user).

`last_user` is used in `run_node` to simulate memory freeing: when node N finishes
executing, any of its inputs whose `last_user` is N get removed from `_alive`.
This exactly mirrors what `fx.Interpreter` itself does when
`garbage_collect_values=True`, giving us an accurate simulation of live memory.

---

### 3h. Runtime storage variables

```python
self._node_runtimes    # {node_name: [ms, ms, ms, ...]} — one per profiling iter
self._node_output_mem  # {node_name: bytes} — size of the node's output tensor
self._peak_per_iter    # [bytes] — peak overall memory across all iterations
self._fwdbwd_peak_per_iter   # [bytes] — peak restricted to fwd+bwd region
self._timelines        # [[{node_name, total_memory, breakdown}, ...], ...] per iter
self._alive            # {node: bytes} — currently live tensors this iteration
self._timeline         # [{...}, ...] — snapshot list for the current iteration
```

These are the **mutable** fields populated during `run()` / `run_node()`.
The fields prefixed with `avg_` (populated later by `aggregate_stats()`) are the
final averaged results exposed to external code.

---

## 4. `_tensor_mem` — Output size calculator

```python
@staticmethod
def _tensor_mem(val: Any) -> int:
    if isinstance(val, torch.Tensor):
        return val.element_size() * val.nelement()
    if isinstance(val, (tuple, list)):
        return sum(GraphProfiler._tensor_mem(v) for v in val)
    return 0
```

Computes how many bytes a tensor (or a tuple/list of tensors) occupies.

`element_size()` returns bytes per element (4 for float32, 2 for float16, 8 for
float64). `nelement()` returns the total number of elements. Their product is the
raw tensor size in bytes.

**Why not use `torch.cuda.memory_allocated()`?**
`memory_allocated()` returns the cumulative total of all GPU memory currently
allocated — it grows monotonically and tells you nothing about a single tensor.
`_tensor_mem` measures the actual size of *this* node's output, which is what we
need for the alive-set simulation.

The recursive case handles ops that return tuples (e.g., `_fused_adam` returns
a tuple of three lists, `native_layer_norm` returns `(output, mean, rstd)`).

---

## 5. `run` — Per-iteration entry point

```python
def run(self, *args, initial_env=None, enable_io_processing=True):
    self._alive = {}      # start with empty alive set
    self._timeline = []   # start with empty timeline
    result = super().run(...)   # execute the graph (calls run_node for each node)

    if self._timeline:
        # Record overall peak
        peak_entry = max(self._timeline, key=lambda e: e["total_memory"])
        self._peak_per_iter.append(peak_entry["total_memory"])
        self._peak_bd_per_iter.append(peak_entry["breakdown"])

        # Record fwd+bwd peak (excludes optimizer)
        fwdbwd = [e for e in self._timeline
                  if region in ("forward", "loss", "backward")]
        fb_peak = max(fwdbwd, key=lambda e: e["total_memory"])
        self._fwdbwd_peak_per_iter.append(fb_peak["total_memory"])

    self._timelines.append(list(self._timeline))
    return result
```

Called once per profiling iteration. It:

1. **Resets `_alive` and `_timeline`** — these are per-iteration state. Without this
   reset, the alive set from the previous run would carry over.

2. **Calls the parent's `run()`** — this is what actually executes the graph by
   calling `run_node` for each node in topological order.

3. **Records two peaks:**
   - **Overall peak**: the maximum memory across all nodes including the optimizer.
     The optimizer step often spikes because Adam temporarily creates copies of all
     parameters.
   - **Fwd+bwd peak**: the maximum restricted to the forward and backward regions.
     This is what activation checkpointing actually targets — we can't reduce the
     optimizer spike.

4. **Saves the full timeline** for later plotting.

---

## 6. `run_node` — Per-node measurement

This is the core measurement function, called once for every node in the graph.

### Part A — CUDA timing

```python
start = torch.cuda.Event(enable_timing=True)
end   = torch.cuda.Event(enable_timing=True)
torch.cuda.synchronize()   # drain any queued GPU work before starting
start.record()             # place start marker in GPU command stream

result = super().run_node(n)   # execute the actual op

end.record()               # place end marker in GPU command stream
torch.cuda.synchronize()   # wait for end marker to be stamped on GPU
elapsed = start.elapsed_time(end)   # GPU wall-clock time in ms
```

**Why CUDA Events, not `time.time()`?**

GPU operations are **asynchronous**. When you call `torch.relu(x)`, Python returns
immediately — the GPU is still computing in the background. `time.time()` would only
measure how long it took to *enqueue* the op on the CPU (microseconds), not how long
the GPU spent *executing* it (could be milliseconds).

CUDA Events are placed directly in the GPU's command stream. `start.elapsed_time(end)`
measures the actual GPU wall-clock time between the two markers, regardless of what
the CPU was doing in between.

**Why synchronize before and after?**

- Before `start.record()`: ensures any previously queued GPU work has finished, so
  the start marker isn't entangled with a previous op.
- After `end.record()`: blocks the CPU until the GPU has reached and stamped the end
  marker, making `elapsed_time` immediately readable.

Fresh Event objects are created **per node** rather than reusing a pair, avoiding any
possibility of stale state from a previous node's measurement.

### Part B — Memory tracking

```python
mem = self._tensor_mem(result)
self._node_output_mem[n.name] = mem
if mem > 0 and n.op != OP.OUTPUT:
    self._alive[n] = mem
```

After executing the node, compute the size of its output and add it to `_alive`.
The OUTPUT node is excluded because it doesn't produce a new tensor — it just
references existing ones.

```python
for inp in n.all_input_nodes:
    if self.last_user.get(inp) == n:
        self._alive.pop(inp, None)
```

If this node is the **last consumer** of any of its inputs (according to the
`last_user` map computed in `__init__`), remove those inputs from `_alive`.
This simulates GPU memory being freed after the tensor is no longer needed.

### Part C — Memory snapshot

```python
total = sum(self._alive.values())
bd = {nt: 0 for nt in NodeType}
for alive_n, alive_mem in self._alive.items():
    bd[self.node_type_map.get(alive_n, NodeType.OTHER)] += alive_mem
self._timeline.append({"node_name": n.name, "total_memory": total, "breakdown": bd})
```

After updating `_alive`, take a snapshot: how much total memory is live right now,
and how is it broken down by tensor type (PARAM, ACT, GRAD, OPT_STATE, OTHER)?

This snapshot list — one entry per node — is what becomes the memory timeline plot.
Its shape looks like:

```
Memory
  ▲
  │           ████████
  │       ████        ████
  │   ████                ████████
  │███                            ████████
  └──────────────────────────────────────→ Node index
   [←── forward ──→][←── backward ──→][opt]
```

---

## 7. `reset_stats`

```python
def reset_stats(self) -> None:
    self._node_runtimes = {n.name: [] for n in self.nodes_list}
    self._peak_per_iter = []
    self._fwdbwd_peak_per_iter = []
    self._timelines = []
    ...
```

Clears all accumulated measurements. Called between warm-up iterations (which prime
the GPU caches but whose measurements we discard) and the actual measurement
iterations.

**Warm-up is important** because:
- The first CUDA kernel launch is slow (JIT compilation, cache cold)
- PyTorch's memory allocator needs a few iterations to reach a stable steady state
- Timer overhead is higher on the first few calls

Typical pattern: 2 warm-up iterations → `reset_stats()` → 3 measurement iterations
→ `aggregate_stats()`.

---

## 8. `aggregate_stats`

```python
def aggregate_stats(self) -> None:
    for name, times in self._node_runtimes.items():
        self.avg_runtimes[name] = sum(times) / len(times)
    self.avg_peak_memory  = mean(self._peak_per_iter)
    self.avg_fwdbwd_peak  = mean(self._fwdbwd_peak_per_iter)
    self.peak_breakdown   = mean_dict(self._peak_bd_per_iter)
    self.memory_timeline  = self._timelines[-1]   # last iteration's timeline
```

Converts the raw per-iteration sample lists into final averages:

- `avg_runtimes[name]` — average GPU time in ms for each node
- `avg_peak_memory` — average overall peak memory in bytes
- `avg_fwdbwd_peak` — average fwd+bwd-only peak (what Phase 2 targets)
- `peak_breakdown` — average memory by tensor type at the peak moment
- `memory_timeline` — the full node-by-node memory trace from the last iteration
  (used for the memory plot)

Averaging over 3 iterations smooths out measurement noise from GPU scheduling
variance and memory allocator non-determinism.

---

## 9. `print_stats`

Prints three tables:

**Table 1 — Region timing:**
```
Region       Nodes    Time (ms)        %
forward        142        8.341    34.2%
loss             3        0.021     0.1%
backward       285       15.422    63.2%
optimizer       56        0.615     2.5%
```

**Table 2 — Peak memory breakdown:**
```
Overall peak memory :   312.451 MB
Fwd+Bwd peak memory :   287.103 MB

  Breakdown at fwd+bwd peak:
    PARAM     :   45.000 MB  ( 15.7%)
    ACT       :  198.234 MB  ( 69.1%)   ← this is what AC targets
    GRAD      :   43.869 MB  ( 15.3%)
    OPT_STATE :    0.000 MB  (  0.0%)
    OTHER     :    0.000 MB  (  0.0%)
```

**Table 3 — Activation idle spans:**
```
Activation                          Created  LastFwd   1stBwd  Idle       MB
relu                                      5        5      287   282   12.5000
relu_1                                   12       12      280   268   12.5000
...
```

The idle span column is the key output — it shows exactly how many graph steps each
activation sits idle in memory. Large values indicate tensors that are excellent
candidates for recomputation (they sit unused for a long time, wasting memory).

---

## 10. How to use `GraphProfiler`

```python
# 1. Profile (called inside graph_transformation callback)
profiler = GraphProfiler(gm)

with torch.no_grad():
    for _ in range(2):          # warm-up
        profiler.run(*flat_args)
    profiler.reset_stats()      # discard warm-up measurements
    for _ in range(3):          # actual measurement
        profiler.run(*flat_args)

profiler.aggregate_stats()      # compute averages
profiler.print_stats()          # display results

# 2. Access results for Phase 2
profiler.activation_nodes       # List[fx.Node] — all activations in topo order
profiler.act_info               # Dict[Node, {created_at, last_fwd_use, first_bwd_use, ...}]
profiler.avg_runtimes           # Dict[str, float] — ms per node
profiler._node_output_mem       # Dict[str, int] — bytes per node output
profiler.avg_fwdbwd_peak        # float — bytes (target for Phase 2 budget)
profiler.memory_timeline        # List[Dict] — per-node memory snapshot (for plotting)
profiler.last_user              # Dict[Node, Node] — used by Phase 2 simulation
```

---

## 11. Data flow diagram

```
                         graph_tracer.compile()
                               │
                               ▼
                    FX GraphModule (joint fwd+bwd+opt graph)
                               │
                    ┌──────────┴────────────┐
                    │    __init__()         │
                    │  (static analysis)    │
                    │                       │
                    │  nodes_list           │
                    │  node_to_idx          │
                    │  sep_idx              │  ← from sentinel nodes
                    │  sep_backward_idx     │
                    │  optimizer_start_idx  │
                    │  node_region          │  ← forward/loss/backward/optimizer
                    │  param_nodes          │  ← from _fused_adam args
                    │  grad_nodes           │
                    │  opt_state_nodes      │
                    │  node_type_map        │  ← PARAM/GRAD/OPT_STATE/ACT/OTHER
                    │  activation_nodes     │  ← forward nodes used in backward
                    │  act_info             │  ← idle spans
                    │  last_user            │  ← for memory simulation
                    └──────────┬────────────┘
                               │
               ┌───────────────┼───────────────┐
               │  2× warmup    │               │  3× measure
               ▼               │               ▼
           run() → run_node()  │        run() → run_node()
           (discard)           │        - CUDA Event timing
                               │        - alive-set simulation
                        reset_stats()   - timeline snapshots
                               │
                               ▼
                       aggregate_stats()
                               │
                    ┌──────────┴──────────┐
                    │  avg_runtimes       │  → Phase 2: recompute cost
                    │  _node_output_mem   │  → Phase 2: memory per activation
                    │  avg_fwdbwd_peak    │  → Phase 2: budget target
                    │  memory_timeline    │  → Plot: baseline memory curve
                    │  last_user          │  → Phase 2: simulate_peak_memory
                    └─────────────────────┘
```
