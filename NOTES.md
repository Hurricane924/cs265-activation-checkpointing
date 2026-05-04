# CS265 Activation Checkpointing — Code Walkthrough

These notes trace the four logical steps of activation checkpointing through the
project's source files. Each section identifies the responsible code, then
explains it line-by-line: **what** the code does and **why** it's written that
way.

The four steps:

1. **Trace** the train step into a single FX graph (forward + backward + optimizer).
2. **Identify** activation nodes — tensors created in forward and consumed in backward.
3. **Decide** which activations to evict and recompute, ranked by a memory-vs-compute metric.
4. **Rewrite** the graph: free chosen activations after their last forward use and recompute them just before their first backward use.

---

## Step 1 — Trace and generate the graph

**File:** [`graph_tracer.py`](graph_tracer.py)

The tracer turns a Python `train_step` function into a single flat
`torch.fx.Graph` containing every op of forward, backward, and optimizer
phases. We need this flat representation because we want to manipulate
backward-pass nodes (insert recomputation), which is impossible at the Python
level — autograd usually hides backward as a runtime callback.

### 1.1 Phase-boundary sentinels — `SEPFunction`

```python
# graph_tracer.py:35-39
separator_lib = torch.library.Library("separator", "DEF")
separator_lib.define("sep(Tensor x) -> Tensor")
separator_lib.impl("sep", sep, "CompositeExplicitAutograd")
separator_lib.define("sep_backward(Tensor x) -> Tensor")
separator_lib.impl("sep_backward", sep_backward, "CompositeExplicitAutograd")
```

- **What:** Registers two custom identity ops (`separator.sep` and
  `separator.sep_backward`) with PyTorch's dispatcher.
- **Why:** Plain Python identity functions get inlined and disappear during
  tracing. By registering them as real ops in a `torch.library`, `make_fx`
  records them as visible nodes in the graph — they survive as landmarks we
  can later search for.

```python
# graph_tracer.py:59-66
class SEPFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.ops.separator.sep(x)

    @staticmethod
    def backward(ctx, grad_x):
        return torch.ops.separator.sep_backward(grad_x)
```

- **What:** A custom autograd Function whose forward emits `sep` and whose
  backward emits `sep_backward`.
- **Why:** Calling `loss = SEPFunction.apply(loss)` plants `sep` at the very
  end of the forward graph, and autograd will plant `sep_backward` at the very
  start of backward. The profiler later finds these two nodes by exact
  `node.target` comparison and uses their indices as phase boundaries.

### 1.2 Forcing the optimizer into the graph — `_enable_compile`

```python
# graph_tracer.py:162-175
@contextmanager
def _enable_compile():
    def f_true():
        return True
    orig_is_compiling_code = torch._utils.is_compiling.__code__
    torch._utils.is_compiling.__code__ = f_true.__code__
    try:
        yield
    finally:
        torch._utils.is_compiling.__code__ = orig_is_compiling_code
```

- **What:** Temporarily monkey-patches `torch._utils.is_compiling` to always
  return `True`.
- **Why:** PyTorch's optimizers behave differently when they think they're
  being compiled: they emit explicit op sequences (e.g. `_foreach_add_`,
  `_fused_adam`) instead of running fast Python loops. Without this patch,
  Adam would not appear as graph nodes at all, and we couldn't reason about
  optimizer-state memory.

### 1.3 The actual trace — `_compile`

```python
# graph_tracer.py:215-234
def stateless_func(func, params, buffers, named_states, args, kwargs):
    with stateless._reparametrize_module(mod, {**params, **buffers}), \
         _rematerialize_optimizer(opt, named_states, params) if opt else nullcontext():
        with gradients_tagging(params):
            ret = func(*args, **kwargs)
        return ret, list(mod.parameters()), list(named_states.values())
```

- **What:** Wraps `train_step` as a *pure* function: parameters, buffers, and
  optimizer states are passed in as arguments (lifted to graph inputs)
  instead of being read from the module's `self`.
- **Why:** `make_fx` traces a function from its inputs to its outputs. By
  lifting state, every parameter and optimizer-state tensor becomes a
  placeholder node in the resulting graph — we can then identify them by
  graph position rather than by Python attribute name.

```python
# graph_tracer.py:236-252
tracing_mode = "fake"
fake_mode = FakeTensorMode()

def _get_fake_args(arg):
    return fake_mode.from_tensor(arg)

args = pytree.tree_map_only(torch.Tensor, _get_fake_args, args)
kwargs = pytree.tree_map_only(torch.Tensor, _get_fake_args, kwargs)

with _enable_compile(), torch.autograd.detect_anomaly(check_nan=False):
    gm = make_fx(
        partial(stateless_func, func),
        tracing_mode=tracing_mode,
        decomposition_table=SPMD_DECOMP_TABLE,
        _allow_non_fake_inputs=False,
    )(params, buffers, named_states, args, kwargs)
```

- **What:** Replaces every real tensor with a `FakeTensor` (carries shape and
  dtype but no actual data), then runs `make_fx` to record the op sequence.
- **Why:** Tracing with fake tensors avoids running real CUDA kernels, so
  tracing is fast and side-effect-free. The decomposition table breaks
  composite ops into primitive ones so the graph is uniform.

### 1.4 Graph cleanup

```python
# graph_tracer.py:261-271
for node in gm.graph.nodes:
    if node.target == torch.ops.aten.detach.default:
        input_node = node.all_input_nodes[0]
        node.replace_all_uses_with(input_node)
        if len(node.users) == 0:
            gm.graph.erase_node(node)
    if node.target == torch.ops.dummy.tag_grad.default:
        ...
```

- **What:** Removes `detach` ops (no-op pass-throughs in eager) and the
  gradient-tagging hooks that were only used during tracing.
- **Why:** These nodes would inflate the graph and confuse downstream
  analysis. `replace_all_uses_with` rewires every consumer of the node to use
  the node's input directly, then the node is erased.

### 1.5 The `compile()` API

```python
# graph_tracer.py:283-300
def compile(func, gm_transformation):
    @wraps(func)
    def wrapper(*args, **kwargs):
        first_iter = False
        compiled_obj = wrapper.__dict__.get(COMPILED_OBJECT_KEY, None)
        if compiled_obj is None:
            first_iter = True
            compiled_obj = _compile(func, *args, **kwargs)
            wrapper.__dict__[COMPILED_OBJECT_KEY] = compiled_obj
        flat_inps = compiled_obj.flat_state + pytree.tree_flatten([args, kwargs])[0]
        if first_iter and gm_transformation:
            compiled_obj.gm = gm_transformation(compiled_obj.gm, flat_inps)
        with torch.no_grad():
            output = compiled_obj.gm(*flat_inps)[0]
        return output
    return wrapper
```

- **What:** `compile` returns a wrapper that traces on the first call, lets
  the user transform the graph (e.g. profile and rewrite), then executes the
  graph on every subsequent call.
- **Why:** Single-trace, multi-call is the right pattern for training — we
  pay the tracing cost once.

---

## Step 2 — Identify activation nodes

**File:** [`graph_prof.py`](graph_prof.py) — the `__init__` of
`GraphProfiler`. This is pure static analysis on the FX graph; no execution
yet.

### 2.1 Phase-boundary discovery

```python
# graph_prof.py:47-54
self.sep_idx = None
self.sep_backward_idx = None
self.fused_adam_idx = None
for i, node in enumerate(self.nodes_list):
    if node.target == torch.ops.separator.sep.default:
        self.sep_idx = i
    elif node.target == torch.ops.separator.sep_backward.default:
        self.sep_backward_idx = i
    elif node.target == torch.ops.aten._fused_adam.default:
        self.fused_adam_idx = i
```

- **What:** Linear scan that records the integer indices of the three
  landmark nodes.
- **Why:** Every later analysis (region classification, last-use, peak
  detection) is just an index comparison — fast and unambiguous.

### 2.2 Region classification

```python
# graph_prof.py:65-74
self.node_region = {}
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

- **What:** Tags every node with one of four region labels purely by index.
- **Why:** Activation detection asks "is this node in forward?" and
  "are any of its consumers in backward?" — region tags make those queries
  O(1).

### 2.3 Activation detection — the heart of Step 2

```python
# graph_prof.py:120-129
self.activation_nodes = []
for node in self.nodes_list:
    if (self.node_region.get(node) == "forward"
            and node.op in (OP.CALL_FUNCTION, OP.CALL_METHOD)
            and node not in self.param_nodes
            and any(self.node_region.get(u) == "backward" for u in node.users)):
        self.node_type_map[node] = NodeType.ACT
        self.activation_nodes.append(node)
```

The four conjuncts each rule out a different non-activation:

| Filter | What it excludes |
|---|---|
| `node_region == "forward"` | Backward and optimizer outputs |
| `node.op in (CALL_FUNCTION, CALL_METHOD)` | Placeholders, constants, attribute reads |
| `node not in self.param_nodes` | Model parameters (read in forward but not "produced" by a forward op) |
| `any(... user.region == "backward")` | Forward intermediates that are *not* needed in backward (already free) |

The result is exactly the set of tensors that:
1. Are produced inside the forward pass, and
2. Need to live until backward to be used as gradient inputs,
3. Sit idle in GPU memory during the entire backward computation up to that
   point — i.e. the **prime candidates for checkpointing**.

### 2.4 Lifetime metadata for each activation

```python
# graph_prof.py:131-152
self.act_info = {}
for act in self.activation_nodes:
    info = {
        "name": act.name,
        "created_at": self.node_to_idx[act],
        "last_fwd_use": self.node_to_idx[act],
        "first_bwd_use": None,
        "last_bwd_use": None,
    }
    for user in act.users:
        uidx = self.node_to_idx[user]
        region = self.node_region.get(user)
        if region in ("forward", "loss"):
            info["last_fwd_use"] = max(info["last_fwd_use"], uidx)
        elif region == "backward":
            if info["first_bwd_use"] is None or uidx < info["first_bwd_use"]:
                info["first_bwd_use"] = uidx
            if info["last_bwd_use"] is None or uidx > info["last_bwd_use"]:
                info["last_bwd_use"] = uidx
    self.act_info[act] = info
```

- **What:** For every activation, collects four indices: when it was created,
  when it was last used in forward, when it was first used in backward, when
  it was last used in backward.
- **Why:** These four numbers fully describe an activation's memory
  footprint over time:
  - `idle_span = first_bwd_use - last_fwd_use` is how long the tensor sits
    unused in memory — bigger span ⇒ more attractive eviction candidate.
  - `last_fwd_use` is where we'd free it if we eviction.
  - `first_bwd_use` is where we'd insert the recomputation.

### 2.5 Last-use map — for accurate memory simulation

```python
# graph_prof.py:154-160
self.last_user = {}
for node in reversed(self.nodes_list):
    for inp in node.all_input_nodes:
        if inp not in self.last_user:
            self.last_user[inp] = node
```

- **What:** Walks the graph in reverse; the *first* time a node appears as an
  input is its *last* use in forward execution order.
- **Why:** Mirrors what `fx.Interpreter` does internally with
  `garbage_collect_values=True` — when we simulate memory we free a tensor
  exactly when the node identified by `last_user` finishes executing. Without
  this map we'd have to scan `node.users` repeatedly.

### 2.6 Runtime measurement of memory and time

```python
# graph_prof.py:246-282
def run_node(self, n: fx.Node) -> Any:
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()

    result = super().run_node(n)

    if use_cuda:
        end.record()
        torch.cuda.synchronize()
        self._node_runtimes[n.name].append(start.elapsed_time(end))

    mem = self._tensor_mem(result)
    self._node_output_mem[n.name] = mem
    if mem > 0 and n.op != OP.OUTPUT:
        self._alive[n] = mem

    for inp in n.all_input_nodes:
        if self.last_user.get(inp) == n:
            self._alive.pop(inp, None)

    total = sum(self._alive.values())
    bd = {nt: 0 for nt in NodeType}
    for alive_n, alive_mem in self._alive.items():
        bd[self.node_type_map.get(alive_n, NodeType.OTHER)] += alive_mem
    self._timeline.append({"node_name": n.name, "total_memory": total, "breakdown": bd})
    return result
```

- **What:** Wraps each op execution with CUDA events to measure runtime, then
  updates an "alive set" dict that simulates GPU memory.
- **Why each piece:**
  - `torch.cuda.synchronize()` before/after each timing — CUDA kernels are
    asynchronous; without sync we'd be timing only the launch latency.
  - `_alive[n] = mem` adds the freshly produced tensor.
  - The `for inp in n.all_input_nodes` loop frees inputs at their last use,
    matching how the interpreter would garbage-collect.
  - Snapshot `{node_name, total_memory, breakdown}` per node — this gives us
    the full memory timeline for plotting and for the AC algorithm to find
    the peak node.

---

## Step 3 — Choose which activations to evict (μ-TWO)

**File:** [`ac_algorithm.py`](ac_algorithm.py)

The greedy μ-TWO algorithm picks activations to evict until the predicted
peak is below a memory budget. The ranking metric balances memory savings
against compute cost.

### 3.1 The ranking metric

```python
# ac_algorithm.py:62-90
def _build_activation_infos(profiler):
    act_names = {a.name for a in profiler.activation_nodes}
    infos = {}
    for act in profiler.activation_nodes:
        static = profiler.act_info[act]
        mem_bytes = profiler._node_output_mem.get(act.name, 0)
        rt_ms = profiler.avg_runtimes.get(act.name, 0.0)

        recomp_srcs = set()
        for inp in act.all_input_nodes:
            if inp.name in act_names:
                recomp_srcs.add(inp.name)

        ai = ActivationInfo(
            ...
            recomp_time=rt_ms,
            recomp_srcs=recomp_srcs,
        )
        ai.recompute_ratio = mem_bytes / max(rt_ms, 1e-6)
        infos[act.name] = ai
    return infos
```

- **`recompute_ratio = memory_bytes / recomp_time_ms`** is the greedy key.
  - Bigger numerator (more memory saved per eviction) ⇒ better.
  - Smaller denominator (cheaper to recompute) ⇒ better.
  - Ratio captures both: we always pick the activation that gives the most
    memory per millisecond of extra compute.
- **`recomp_srcs`**: the *direct activation inputs* of this activation. Used
  later for transitive cost propagation: if A is evicted and B depends on A,
  then to recompute B we must also recompute A — B's recompute time grows.

### 3.2 Finding what's alive at the peak — for fast updates

```python
# ac_algorithm.py:93-128
def _precompute_peak_contributors(profiler):
    fwdbwd = [e for e in profiler.memory_timeline
              if profiler.node_region.get(
                  profiler._name_to_node.get(e["node_name"]))
              in ("forward", "loss", "backward")]
    candidates = fwdbwd if fwdbwd else profiler.memory_timeline
    peak_entry = max(candidates, key=lambda e: e["total_memory"])
    baseline_peak = peak_entry["total_memory"]
    peak_node_name = peak_entry["node_name"]

    act_names = {a.name for a in profiler.activation_nodes}
    alive = {}
    for node in profiler.nodes_list:
        mem = profiler._node_output_mem.get(node.name, 0)
        if mem > 0 and node.op != "output":
            alive[node] = mem
        for inp in node.all_input_nodes:
            if profiler.last_user.get(inp) == node:
                alive.pop(inp, None)
        if node.name == peak_node_name:
            break

    peak_alive_acts = {n.name for n in alive if n.name in act_names}
    return baseline_peak, peak_alive_acts
```

- **What:** Replays the alive-set up to the peak node and records *which
  activations are alive at the peak*.
- **Why:** Inside the greedy loop we want to update the predicted peak in
  O(1) per eviction. We can do that by simply subtracting the evicted
  activation's memory from the peak — but only if that activation was
  actually contributing to the peak. Activations alive at *other* moments
  don't affect the peak.

### 3.3 The greedy loop

```python
# ac_algorithm.py:175-238
def mu_two_algorithm(profiler, memory_budget=None):
    decision = ACDecision()
    decision.baseline_peak = (profiler.avg_fwdbwd_peak
                              if profiler.avg_fwdbwd_peak > 0
                              else profiler.avg_peak_memory)

    if memory_budget is None:
        total_act_mem = sum(profiler._node_output_mem.get(a.name, 0)
                            for a in profiler.activation_nodes)
        memory_budget = decision.baseline_peak - total_act_mem * 0.5

    infos = _build_activation_infos(profiler)
    baseline_peak, peak_alive_acts = _precompute_peak_contributors(profiler)

    estimated_peak = baseline_peak
    recomputed = set()
    candidates = dict(infos)

    while estimated_peak > memory_budget and candidates:
        # 1. Pick best candidate
        best_name = max(candidates, key=lambda n: candidates[n].recompute_ratio)
        best = candidates.pop(best_name)
        best.recompute = True
        recomputed.add(best_name)

        # 2. Update predicted peak in O(1)
        if best_name in peak_alive_acts:
            estimated_peak -= best.memory_bytes
            peak_alive_acts.discard(best_name)

        # 3. Propagate cost to dependents
        for ai in candidates.values():
            if best_name in ai.recomp_srcs:
                ai.recomp_srcs.discard(best_name)
                ai.recomp_srcs.update(best.recomp_srcs)
                ai.recomp_time += best.recomp_time
                ai.recompute_ratio = ai.memory_bytes / max(ai.recomp_time, 1e-6)
        ...
```

- **(1) Pick:** O(N) max by ratio. We could keep a heap, but eviction
  invalidates ratios and the loop runs at most |activations| times — O(N²)
  total is fine here.
- **(2) Update peak:** Subtract memory only if this activation was in the
  alive-set at the peak node. This is the trick that makes the greedy step
  O(1) instead of re-running a full simulation every iteration.
- **(3) Cost propagation:** When A is evicted, every B that depended on A
  must now recompute A as part of recomputing itself — B's `recomp_time` and
  `recomp_srcs` are updated, and its ratio is recomputed. A's `recomp_srcs`
  are merged in so that further evictions cascade transitively.

### 3.4 Final accurate simulation

```python
# ac_algorithm.py:240-245
decision.projected_peak, _ = simulate_peak_memory(profiler, recomputed)
decision.memory_saved = decision.baseline_peak - decision.projected_peak
decision.recompute = [n for n in infos if infos[n].recompute]
decision.retain = [n for n in infos if not infos[n].recompute]
return decision
```

- **What:** After the greedy loop ends, run `simulate_peak_memory` once with
  the chosen recompute set to get the *exact* projected peak.
- **Why:** The O(1) updates inside the loop are an approximation —
  deallocating activation A might also let some other tensor X be freed
  earlier, etc. The full simulation captures these second-order effects for
  the reported number, while the loop just needs a "good enough" estimate to
  decide when to stop.

### 3.5 The simulator with adjusted lifetimes

```python
# ac_algorithm.py:131-176
def simulate_peak_memory(profiler, recomputed_names):
    act_map = {a.name: a for a in profiler.activation_nodes}
    adjusted_last_user = dict(profiler.last_user)

    for name in recomputed_names:
        if name in act_map:
            act = act_map[name]
            info = profiler.act_info[act]
            free_at_node = profiler.nodes_list[info["last_fwd_use"]]
            adjusted_last_user[act] = free_at_node

    alive = {}
    timeline = []
    for node in profiler.nodes_list:
        mem = profiler._node_output_mem.get(node.name, 0)
        if mem > 0 and node.op != "output":
            alive[node] = mem
        for inp in node.all_input_nodes:
            if adjusted_last_user.get(inp) == node:
                alive.pop(inp, None)
        ...
```

- **What:** Replays the alive-set, but for every recomputed activation,
  rewrites its `last_user` to be its `last_fwd_use` instead of its real last
  user (which is in backward).
- **Why:** This is the simplest possible model of "what would memory look
  like if we freed this tensor right after forward?" The peak of the
  resulting timeline is exactly what AC would achieve.

---

## Step 4 — Free and recompute (graph rewriting)

**File:** [`graph_rewriter.py`](graph_rewriter.py)

This is the engineering step: take the chosen activations and physically
modify the FX graph so that recomputation actually happens at runtime.

### 4.1 In-place op conversion (prerequisite)

```python
# graph_rewriter.py:95-112
INPLACE_TO_OUTOFPLACE = {
    torch.ops.aten.relu_.default: torch.ops.aten.relu.default,
    torch.ops.aten.silu_.default: torch.ops.aten.silu.default,
    ...
}

def convert_inplace_to_outofplace(gm):
    for node in gm.graph.nodes:
        if node.target in INPLACE_TO_OUTOFPLACE:
            node.target = INPLACE_TO_OUTOFPLACE[node.target]
```

- **What:** Replaces `relu_` with `relu`, `silu_` with `silu`, etc.
- **Why:** ResNet-style models use `relu_(x)` which writes the result back
  into `x`'s storage. The subgraph extractor we're about to call
  (`_extract_graph_with_inputs_outputs`) needs distinct output tensors to
  trace dependencies — if `relu_(x)` aliases `x`, the extractor can't
  identify the activation as a separate output. The out-of-place version
  produces a new tensor.

### 4.2 Finding available inputs for recomputation

```python
# graph_rewriter.py:50-88
def find_recomp_inputs(act_node, retained_names, all_act_names):
    recomputed_names = all_act_names - retained_names

    result = []
    seen_result = set()
    queue = list(act_node.all_input_nodes)
    visited = set()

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
```

- **What:** BFS backward through the graph looking for inputs we can use to
  recompute the target activation.
- **Why:** Some of the activation's direct inputs are themselves marked for
  recomputation — they won't be in memory when we need to recompute. So we
  trace through them recursively until we hit something that *will* be
  available: a parameter, a placeholder, or a retained activation. The
  resulting list is the inputs to the recomputation subgraph.

### 4.3 Sorting evictions for stable insertion

```python
# graph_rewriter.py:140-149
def _first_bwd(name):
    act_map = {a.name: a for a in profiler.activation_nodes}
    act = act_map.get(name)
    if act is None:
        return int(1e9)
    return profiler.act_info[act].get("first_bwd_use") or int(1e9)

sorted_recompute = sorted(recompute_names, key=_first_bwd)
```

- **What:** Process activations in order of when they're first needed in
  backward.
- **Why:** Inserting a node into an FX graph mutates the linked list of
  nodes. If we insert later first, earlier insertions might invalidate
  cached `first_bwd_use` indices. Going in chronological order keeps the
  insertion points stable.

### 4.4 Subgraph extraction — the FX magic

```python
# graph_rewriter.py:196-205
try:
    recomp_subgraph = _extract_graph_with_inputs_outputs(
        joint_graph=gm.graph,
        inputs=current_inputs,
        outputs=[current_act],
    )
except Exception:
    skipped += 1
    continue
```

- **What:** Asks PyTorch's partitioner to extract the *minimal* subgraph
  that, given `current_inputs`, produces `current_act`.
- **Why:** This is exactly the "recompute the activation" recipe. The
  partitioner walks back from `current_act` collecting every op needed to
  reproduce it, stopping when it hits an `inputs` node. We don't have to
  recreate this logic ourselves.

### 4.5 Inserting before the first backward use

```python
# graph_rewriter.py:208-218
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
```

- **What:** Splices each non-placeholder node from the recomputation subgraph
  into the main graph, just before the first backward consumer.
- **Why each piece:**
  - `inserting_before(first_bwd_in_graph)` puts the recomp ops at exactly
    the right spot — late enough that the original activation has been
    freed, early enough that backward can use the result.
  - `arg_transform` rewires references: the subgraph's nodes referenced
    nodes from the *extracted* subgraph; we map them to the *original*
    graph's nodes by name.
  - `replace_subsequent_uses_of` (see 4.6) is the critical step that makes
    backward actually use the recomputed value.

### 4.6 The subtle redirect — `replace_subsequent_uses_of`

```python
# graph_rewriter.py:26-43
def replace_subsequent_uses_of(graph, old_node, new_node):
    old_node_users = dict(old_node.users)  # snapshot — users dict is live
    for node in reversed(list(graph.nodes)):
        if node is new_node:
            break
        if node in old_node_users:
            node.replace_input_with(old_node, new_node)
```

- **What:** Walks every node *after* `new_node` in execution order. If it
  uses `old_node`, redirect to `new_node`.
- **Why each piece:**
  - We can't use `old_node.replace_all_uses_with(new_node)` — that would
    redirect *forward* uses too, breaking the forward pass.
  - We walk in reverse and stop at `new_node` — that means we only touch
    consumers strictly after the recomputed copy.
  - `dict(old_node.users)` snapshots the users dict, because
    `node.users` is a *live* dict that mutates as we call
    `replace_input_with`. Iterating a live mutating dict raises
    `RuntimeError`. This is the single trickiest line in the entire project.

After this redirect, every backward op that used to use `old_node` now uses
`new_node`. The original `old_node` (still produced by the forward pass) has
no more consumers after `new_node`, so the FX runtime / interpreter will
free its output tensor immediately after `last_fwd_use`. **That's the memory
saving.**

### 4.7 Verification

```python
# graph_rewriter.py:233-292
def verify_correctness(original_gm, modified_gm, flat_args, ...):
    args_orig = _clone_args(flat_args)
    args_mod = _clone_args(flat_args)
    with torch.no_grad():
        out_orig = original_gm(*args_orig)
        out_mod = modified_gm(*args_mod)
    ...
    if not torch.allclose(a, b, atol=atol_loose, rtol=1e-3):
        ...
```

- **What:** Runs both graphs on cloned inputs and compares outputs.
- **Why:** Sanity check that the rewrite preserves semantics. Inputs are
  cloned because Adam's `step()` mutates parameters in-place — without
  cloning, the second graph would see updated weights.

---

## End-to-end data flow

```text
┌─ Step 1: graph_tracer.compile(train_step) ────────────────────────┐
│   make_fx + fake tensors + _enable_compile                        │
│     → fx.GraphModule with placeholder/forward/backward/optimizer  │
└────────────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─ Step 2: GraphProfiler.__init__(gm) ──────────────────────────────┐
│   Static analysis:                                                │
│     • find sep / sep_backward / _fused_adam → region map          │
│     • detect activation_nodes (forward op + backward user)        │
│     • compute act_info (last_fwd_use, first_bwd_use, idle_span)   │
│     • build last_user map                                         │
│   Then GraphProfiler.run() × N (warmup + measure):                │
│     • CUDA-event timing per node                                  │
│     • alive-set memory simulation                                 │
│     • peak memory + breakdown by NodeType                         │
└────────────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─ Step 3: mu_two_algorithm(profiler, budget) ──────────────────────┐
│   • _build_activation_infos: ratio = mem / recomp_time            │
│   • _precompute_peak_contributors: O(1) peak updates              │
│   • Greedy loop: pick max-ratio, subtract from peak, propagate    │
│   • Final simulate_peak_memory for accurate projected peak        │
│     → ACDecision(retain, recompute, projected_peak)               │
└────────────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─ Step 4: apply_ac_to_graph(gm, profiler, decision) ───────────────┐
│   • convert_inplace_to_outofplace                                 │
│   • Sort recomputed activations by first_bwd_use                  │
│   • For each: find_recomp_inputs (BFS through evicted deps)       │
│   •          _extract_graph_with_inputs_outputs (recipe subgraph) │
│   •          inserting_before(first_bwd_node)                     │
│   •          replace_subsequent_uses_of (redirect backward only)  │
│     → modified GraphModule                                        │
└────────────────────────────────────────────────────────────────────┘
```

## Key invariants to preserve when modifying this code

1. **`NodeType.OPT_STATE` must not be misclassified as `ACT`.** The
   activation detector uses `node_region == "forward"`, which excludes
   optimizer-region nodes. Don't loosen that filter.
2. **The alive-set in `run_node` and `simulate_peak_memory` must use
   `last_user`, not `node.users` directly.** This mirrors how the FX
   interpreter garbage-collects when `garbage_collect_values=True`.
3. **`_extract_graph_with_inputs_outputs` requires out-of-place ops.** If
   you skip `convert_inplace_to_outofplace`, ResNet rewriting silently
   produces wrong subgraphs.
4. **`replace_subsequent_uses_of` must snapshot `node.users` before
   iterating** — it's a live dict that mutates during iteration.
