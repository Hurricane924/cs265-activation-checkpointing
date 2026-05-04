# CS265 Activation Checkpointing

A PyTorch FX implementation of the **μ-TWO** activation-checkpointing algorithm
([Purandare et al., MLSys 2023](https://proceedings.mlsys.org/paper_files/paper/2023/file/a72071d84c001596e97a2c7e1e880559-Paper-mlsys2023.pdf)).
Activations (intermediate tensors created in the forward pass) sit idle in GPU
memory until backward; this project frees them after their last forward use
and recomputes them on demand during backward — trading compute for memory.

The project covers three phases on a single flat FX graph that contains
forward + backward + optimizer:

1. **Profile** — measure per-node runtime and simulate peak GPU memory.
2. **Decide** — greedily pick activations to recompute, ranked by
   `memory / recompute_time`, until estimated peak fits a target budget.
3. **Rewrite** — modify the FX graph: free chosen activations after forward
   and insert minimal recomputation subgraphs before their first backward use.

Demonstrated on **ResNet-152** and **BERT-base** with batch sizes 2, 4, 8, 16.

---

## Repository layout

### Core implementation

| File | Purpose |
|---|---|
| [`graph_tracer.py`](graph_tracer.py) | Traces a `train_step` Python function into one flat FX graph using `make_fx` with fake tensors. Defines `SEPFunction` — a custom `torch.autograd.Function` that plants `sep` / `sep_backward` sentinel nodes marking the forward/backward boundary. Patches `is_compiling` so the optimizer emits its full op sequence into the graph. |
| [`graph_prof.py`](graph_prof.py) | `GraphProfiler(fx.Interpreter)`. Static analysis on `__init__`: finds phase boundaries, classifies each node as PARAM / ACT / GRAD / OPT_STATE / OTHER, computes per-activation `last_fwd_use` / `first_bwd_use` / `idle_span`, and pre-computes `last_user` for memory simulation. `run_node` wraps each op with CUDA events and updates an alive-set that simulates GPU memory without calling `torch.cuda.memory_allocated()`. |
| [`ac_algorithm.py`](ac_algorithm.py) | The μ-TWO greedy algorithm. Builds `ActivationInfo` per activation, pre-computes which activations are alive at the peak node for O(1) updates, then greedily evicts the activation with the highest `memory_bytes / recomp_time` ratio. When activation A is evicted, all dependents inherit A's recomputation cost transitively. Final peak is verified by a full alive-set simulation with adjusted lifetimes. |
| [`graph_rewriter.py`](graph_rewriter.py) | Phase 3. For each chosen activation: BFS backward to find available inputs, extract a minimal recomputation subgraph with `_extract_graph_with_inputs_outputs`, splice it in just before the first backward use, and redirect *only* backward-pass uses to the recomputed copy. Includes `convert_inplace_to_outofplace` (required for ResNet-style `relu_`) and `verify_correctness` for sanity-checking outputs. |

### Entry points (run these)

| File | Purpose |
|---|---|
| [`run_joy.py`](run_joy.py) | Main driver. Profiles a model, runs μ-TWO, rewrites the graph, and produces all plots. CLI flags for model / budget / batch-size sweep. |
| [`run_ac_memory_plot.py`](run_ac_memory_plot.py) | Generates an *exact* post-AC memory timeline by actually re-profiling the rewritten graph (instead of the algebraic estimate `run_joy.py` uses). Useful for verifying the rewrite. |
| [`colab_run.ipynb`](colab_run.ipynb) | Colab notebook: mounts Drive, installs deps, runs all three models, and displays plots inline. Designed for an A100 or T4 runtime. |

### Starter / reference code (kept from the original assignment)

| File | Purpose |
|---|---|
| [`starter_code.py`](starter_code.py) | Pre-implementation scaffold from the course staff. Wires `compile()` + `GraphProfiler` against a `DummyModel`. |
| [`activation_checkpoint.py`](activation_checkpoint.py) | Reference implementation of `_extract_graph_with_inputs_outputs` on a tiny two-layer linear net — illustrates the subgraph-extraction primitive that `graph_rewriter.py` builds on. |
| [`benchmarks.py`](benchmarks.py) | Model + batch-size definitions (Transformer, ResNet18/50). |
| [`utils.py`](utils.py) | Decomposition table for `make_fx` so `_foreach_*` and `native_layer_norm_backward` ops appear cleanly in the traced graph. |

### Documentation

| File | Purpose |
|---|---|
| [`NOTES.md`](NOTES.md) | Code walkthrough organized by the four logical steps of activation checkpointing. Each step cites file:line and explains *what* and *why* line by line. **Start here if you're reading the code.** |
| [`IMPLEMENTATION_NOTES.md`](IMPLEMENTATION_NOTES.md) | Higher-level design decisions and project-specific gotchas. |
| [`graph_prof_explained.md`](graph_prof_explained.md) | Deep dive on `graph_prof.py`'s static analysis. |
| [`CLAUDE.md`](CLAUDE.md) | Architecture notes (originally written for Claude Code, but useful as a quick reference). |

---

## Setup

A CUDA GPU is required for meaningful timing and memory numbers. CPU-only runs
will execute but skip CUDA events and report zero memory.

### Local (recommended for reproducibility)

```bash
conda create -n cs265
conda activate cs265

conda install conda-forge::python=3.12 conda-forge::numpy=2.2.2 \
  pytorch::pytorch=2.5.1 pytorch::pytorch-cuda=12.4 -n cs265

pip install transformers torchvision   # for BERT and ResNet models
```

### Colab

Open [`colab_run.ipynb`](colab_run.ipynb). The first cell installs PyTorch
2.5.1+cu124 and triggers a runtime restart; subsequent cells mount Drive,
install `transformers`, and run all three models with inline plots.
Tested on T4 (16 GB) and A100 (40 GB).

---

## Usage

### Quick sanity check

```bash
python run_joy.py --model dummy
```
Runs on a small `DummyModel` (10-layer Linear+ReLU stack) — finishes in ~30 s
on GPU.

### Full runs

```bash
python run_joy.py --model resnet152 --budget 0.75
python run_joy.py --model bert      --budget 0.75
```

`--budget` is the target peak memory as a fraction of the baseline fwd+bwd
peak (default 0.75 = "save 25 %").

### Batch-size sweep

```bash
python run_joy.py --model resnet152 --budget 0.75 --batch-sweep --batch-sizes 2 4 8 16
```

Profiles each batch size with and without AC, then plots:
- iteration latency vs batch size (with / without AC)
- fwd+bwd peak memory vs batch size (grouped bar chart)

### CLI options

| Flag | Default | Meaning |
|---|---|---|
| `--model` | `dummy` | `dummy`, `resnet152`, or `bert` |
| `--budget` | `0.75` | target peak as fraction of baseline (0–1) |
| `--warmup` | `2` | profiling warm-up iterations |
| `--measure` | `3` | profiling measurement iterations |
| `--batch-sweep` | off | run batch-size sweep after main profile |
| `--batch-sizes` | `2 4 8 16` | batch sizes for the sweep |

### Verifying the rewrite

```bash
python run_ac_memory_plot.py --model bert --budget 0.75
```

Re-profiles the rewritten graph end-to-end so the post-AC memory line on the
plot is measured (not estimated).

---

## Output artifacts

A successful run produces, in the project directory:

- `<model>_profiler_stats.txt` — full per-node timing + memory table
- `<model>_profiler_memory.png` — baseline memory-vs-node-index timeline
- `<model>_memory_timeline.png` — baseline vs post-AC overlay (estimated)
- `<model>_memory_breakdown_bars.png` — stacked bar chart of memory by tensor
  type (PARAM / ACT / GRAD / OPT_STATE / OTHER) at five execution stages
- `<model>_pareto.png` — Pareto frontier: memory saved vs activations recomputed
- `<model>_latency_and_memory_vs_batchsize.png` — when `--batch-sweep` is on
- `<model>_peak_memory_vs_batchsize.png` — grouped bar chart, with / without AC

These files are gitignored by default.

---

## How it fits together

```
graph_tracer.compile(train_step)
    │
    ▼
GraphProfiler.__init__()      ← static analysis (regions, activations, last_user)
GraphProfiler.run() × N       ← measured runtime + simulated memory
aggregate_stats()
    │
    ▼
mu_two_algorithm(profiler)    ← greedy pick of activations to recompute
    │
    ▼
apply_ac_to_graph(gm, ...)    ← splice recomputation subgraphs into backward
    │
    ▼
verify_correctness(...)       ← outputs match within tolerance
```

For a line-by-line tour of each phase, see [`NOTES.md`](NOTES.md).

---

## References

- Sanket Purandare, Abdul Wasay, Animesh Jain, Stratos Idreos.
  **μ-TWO: 3× Faster Multi-Model Training with Orchestration and Memory
  Optimization.** MLSys 2023.
  [Paper PDF](https://proceedings.mlsys.org/paper_files/paper/2023/file/a72071d84c001596e97a2c7e1e880559-Paper-mlsys2023.pdf)
- [Harvard CS265 — ML Systems](http://daslab.seas.harvard.edu/classes/cs265)
- [`torch.fx`](https://pytorch.org/docs/2.5/fx.html) — the FX graph API used throughout

## License

MIT — see [LICENSE](LICENSE). Inherited from the course's starter code.
