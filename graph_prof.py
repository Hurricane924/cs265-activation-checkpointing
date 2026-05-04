import operator
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.fx as fx


class OP(str, Enum):
    CALL_FUNCTION = "call_function"
    CALL_MODULE = "call_module"
    CALL_METHOD = "call_method"
    GET_ATTR = "get_attr"
    OUTPUT = "output"
    PLACEHOLDER = "placeholder"


class NodeType(Enum):
    PARAM = 0
    ACT = 1
    GRAD = 2
    OPT_STATE = 3
    OTHER = 4


class GraphProfiler(fx.Interpreter):
    """
    Executes the joint forward+backward+optimizer FX graph node-by-node,
    collecting per-node runtime (CUDA events) and simulating GPU memory usage
    via an alive-set. Call aggregate_stats() after profiling, then print_stats().
    """

    def __init__(self, module: fx.GraphModule, garbage_collect_values: bool = True):
        super().__init__(module, garbage_collect_values)

        # =====================================================================
        # STATIC ANALYSIS
        # =====================================================================

        self.nodes_list: List[fx.Node] = list(self.module.graph.nodes)
        self.node_to_idx: Dict[fx.Node, int] = {n: i for i, n in enumerate(self.nodes_list)}

        # --- 1. Find sentinel nodes that mark phase boundaries ---
        self.sep_idx: Optional[int] = None
        self.sep_backward_idx: Optional[int] = None
        self.fused_adam_idx: Optional[int] = None

        for i, node in enumerate(self.nodes_list):
            if node.target == torch.ops.separator.sep.default:
                self.sep_idx = i
            elif node.target == torch.ops.separator.sep_backward.default:
                self.sep_backward_idx = i
            elif node.target == torch.ops.aten._fused_adam.default:
                self.fused_adam_idx = i

        # Fallback: foreach-style optimizer has no single _fused_adam node
        self.optimizer_start_idx: Optional[int] = self.fused_adam_idx
        if self.optimizer_start_idx is None and self.sep_backward_idx is not None:
            for i in range(self.sep_backward_idx + 1, len(self.nodes_list)):
                node = self.nodes_list[i]
                if node.op == OP.CALL_FUNCTION and "_foreach_" in str(node.target):
                    self.optimizer_start_idx = i
                    break

        # --- 2. Classify every node into a region ---
        self.node_region: Dict[fx.Node, str] = {}
        for i, node in enumerate(self.nodes_list):
            if self.sep_idx is not None and i <= self.sep_idx:
                self.node_region[node] = "forward"
            elif self.sep_backward_idx is not None and i < self.sep_backward_idx:
                self.node_region[node] = "loss"
            elif self.optimizer_start_idx is not None and i < self.optimizer_start_idx:
                self.node_region[node] = "backward"
            else:
                self.node_region[node] = "optimizer"

        # --- 3. Identify params, grads, and optimizer states ---
        self.param_nodes: set = set()
        self.grad_nodes: set = set()
        self.opt_state_nodes: set = set()

        if self.fused_adam_idx is not None:
            # _fused_adam(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, steps, ...)
            adam = self.nodes_list[self.fused_adam_idx]
            if len(adam.args) >= 1 and isinstance(adam.args[0], (list, tuple)):
                self.param_nodes = set(adam.args[0])
            if len(adam.args) >= 2 and isinstance(adam.args[1], (list, tuple)):
                self.grad_nodes = set(adam.args[1])
            for idx in range(2, min(len(adam.args), 6)):
                if isinstance(adam.args[idx], (list, tuple)):
                    self.opt_state_nodes.update(adam.args[idx])
        else:
            # Fallback for _foreach_* and per-tensor Adam paths.
            # Classify by which regions each placeholder is consumed in:
            #   PARAM     — placeholder used in forward AND optimizer
            #   OPT_STATE — placeholder used only in optimizer
            #   GRAD      — backward-computed node consumed by optimizer
            for node in self.nodes_list:
                if node.op == OP.PLACEHOLDER:
                    regions = {self.node_region.get(u) for u in node.users}
                    if "forward" in regions and "optimizer" in regions:
                        self.param_nodes.add(node)
                    elif "optimizer" in regions and "forward" not in regions:
                        self.opt_state_nodes.add(node)
                elif (self.node_region.get(node) == "backward"
                      and node.op in (OP.CALL_FUNCTION, OP.CALL_METHOD)
                      and any(self.node_region.get(u) == "optimizer"
                              for u in node.users)):
                    self.grad_nodes.add(node)

        # --- 4. Assign NodeType to every node ---
        self.node_type_map: Dict[fx.Node, NodeType] = {}
        for node in self.nodes_list:
            if node in self.param_nodes:
                self.node_type_map[node] = NodeType.PARAM
            elif node in self.grad_nodes:
                self.node_type_map[node] = NodeType.GRAD
            elif node in self.opt_state_nodes:
                self.node_type_map[node] = NodeType.OPT_STATE
            else:
                self.node_type_map[node] = NodeType.OTHER

        # Propagate type to _fused_adam getitem output nodes (updated params / opt states)
        if self.fused_adam_idx is not None:
            adam = self.nodes_list[self.fused_adam_idx]
            adam_out_type = {0: NodeType.PARAM, 1: NodeType.OPT_STATE, 2: NodeType.OPT_STATE}
            self.node_type_map[adam] = NodeType.OPT_STATE
            for user in adam.users:
                if (user.op == OP.CALL_FUNCTION
                        and user.target == operator.getitem
                        and len(user.args) >= 2):
                    ntype = adam_out_type.get(user.args[1], NodeType.OPT_STATE)
                    self.node_type_map[user] = ntype
                    for sub_user in user.users:
                        if (sub_user.op == OP.CALL_FUNCTION
                                and sub_user.target == operator.getitem):
                            self.node_type_map[sub_user] = ntype

        # --- 5. Identify activation nodes ---
        # Activations: forward compute ops whose output is consumed in backward.
        self.activation_nodes: List[fx.Node] = []
        for node in self.nodes_list:
            if (self.node_region.get(node) == "forward"
                    and node.op in (OP.CALL_FUNCTION, OP.CALL_METHOD)
                    and node not in self.param_nodes
                    and any(self.node_region.get(u) == "backward" for u in node.users)):
                self.node_type_map[node] = NodeType.ACT
                self.activation_nodes.append(node)

        # --- 6. Static lifetime analysis for each activation ---
        # idle_span = first_bwd_use - last_fwd_use  (steps tensor sits unused in memory)
        self.act_info: Dict[fx.Node, Dict] = {}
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

        # --- 7. Precompute last_user for memory-simulation free-after-last-use ---
        # Walk in reverse: first appearance of a node as input = its last use.
        self.last_user: Dict[fx.Node, fx.Node] = {}
        for node in reversed(self.nodes_list):
            for inp in node.all_input_nodes:
                if inp not in self.last_user:
                    self.last_user[inp] = node

        # =====================================================================
        # RUNTIME STATS STORAGE
        # =====================================================================

        self._node_runtimes: Dict[str, List[float]] = {n.name: [] for n in self.nodes_list}
        self._node_output_mem: Dict[str, int] = {}        # bytes of each node's output tensor
        self._peak_per_iter: List[float] = []
        self._peak_bd_per_iter: List[Dict] = []
        self._fwdbwd_peak_per_iter: List[float] = []
        self._fwdbwd_peak_bd_per_iter: List[Dict] = []
        self._timelines: List[List[Dict]] = []
        self._alive: Dict[fx.Node, int] = {}              # node -> bytes currently live
        self._timeline: List[Dict] = []                    # snapshot per node this iter
        self._name_to_node: Dict[str, fx.Node] = {n.name: n for n in self.nodes_list}

        # Filled by aggregate_stats()
        self.avg_runtimes: Dict[str, float] = {}
        self.avg_peak_memory: float = 0.0
        self.peak_breakdown: Dict[NodeType, float] = {}
        self.avg_fwdbwd_peak: float = 0.0
        self.fwdbwd_peak_breakdown: Dict[NodeType, float] = {}
        self.memory_timeline: List[Dict] = []

    # =========================================================================
    # STATIC HELPER
    # =========================================================================

    @staticmethod
    def _tensor_mem(val: Any) -> int:
        """Bytes occupied by a tensor or nested container of tensors."""
        if isinstance(val, torch.Tensor):
            return val.element_size() * val.nelement()
        if isinstance(val, (tuple, list)):
            return sum(GraphProfiler._tensor_mem(v) for v in val)
        return 0

    # =========================================================================
    # RUNTIME HOOKS
    # =========================================================================

    def run(self, *args,
            initial_env: Optional[Dict[fx.Node, Any]] = None,
            enable_io_processing: bool = True) -> Any:
        self._alive = {}
        self._timeline = []
        result = super().run(*args, initial_env=initial_env,
                             enable_io_processing=enable_io_processing)

        if self._timeline:
            peak_entry = max(self._timeline, key=lambda e: e["total_memory"])
            self._peak_per_iter.append(peak_entry["total_memory"])
            self._peak_bd_per_iter.append(peak_entry["breakdown"])

            # Separate fwd+bwd peak (excludes optimizer spike)
            fwdbwd = [e for e in self._timeline
                      if self.node_region.get(
                          self._name_to_node.get(e["node_name"]))
                      in ("forward", "loss", "backward")]
            if fwdbwd:
                fb_peak = max(fwdbwd, key=lambda e: e["total_memory"])
                self._fwdbwd_peak_per_iter.append(fb_peak["total_memory"])
                self._fwdbwd_peak_bd_per_iter.append(fb_peak["breakdown"])

        self._timelines.append(list(self._timeline))
        return result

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

        # Compute output tensor size and update alive set
        mem = self._tensor_mem(result)
        self._node_output_mem[n.name] = mem
        if mem > 0 and n.op != OP.OUTPUT:
            self._alive[n] = mem

        # Free tensors that will never be used again after this node
        for inp in n.all_input_nodes:
            if self.last_user.get(inp) == n:
                self._alive.pop(inp, None)

        # Snapshot: total alive memory + breakdown by tensor type
        total = sum(self._alive.values())
        bd: Dict[NodeType, int] = {nt: 0 for nt in NodeType}
        for alive_n, alive_mem in self._alive.items():
            bd[self.node_type_map.get(alive_n, NodeType.OTHER)] += alive_mem
        self._timeline.append({
            "node_name": n.name,
            "total_memory": total,
            "breakdown": bd,
        })
        return result

    # =========================================================================
    # STAT MANAGEMENT
    # =========================================================================

    def reset_stats(self) -> None:
        self._node_runtimes = {n.name: [] for n in self.nodes_list}
        self._peak_per_iter = []
        self._peak_bd_per_iter = []
        self._fwdbwd_peak_per_iter = []
        self._fwdbwd_peak_bd_per_iter = []
        self._timelines = []

    def aggregate_stats(self) -> None:
        for name, times in self._node_runtimes.items():
            self.avg_runtimes[name] = sum(times) / len(times) if times else 0.0

        if self._peak_per_iter:
            self.avg_peak_memory = sum(self._peak_per_iter) / len(self._peak_per_iter)

        if self._peak_bd_per_iter:
            self.peak_breakdown = {nt: 0.0 for nt in NodeType}
            for bd in self._peak_bd_per_iter:
                for nt, val in bd.items():
                    self.peak_breakdown[nt] += val
            n = len(self._peak_bd_per_iter)
            self.peak_breakdown = {nt: v / n for nt, v in self.peak_breakdown.items()}

        if self._fwdbwd_peak_per_iter:
            self.avg_fwdbwd_peak = sum(self._fwdbwd_peak_per_iter) / len(self._fwdbwd_peak_per_iter)

        if self._fwdbwd_peak_bd_per_iter:
            self.fwdbwd_peak_breakdown = {nt: 0.0 for nt in NodeType}
            for bd in self._fwdbwd_peak_bd_per_iter:
                for nt, val in bd.items():
                    self.fwdbwd_peak_breakdown[nt] += val
            n = len(self._fwdbwd_peak_bd_per_iter)
            self.fwdbwd_peak_breakdown = {nt: v / n for nt, v in self.fwdbwd_peak_breakdown.items()}

        if self._timelines:
            self.memory_timeline = self._timelines[-1]

    def _format_stats(self) -> str:
        """Build the full stats report as a string (used by both print and save)."""
        MB = 1024 * 1024
        sep = "=" * 90
        lines = []
        w = lines.append

        w(f"\n{sep}")
        w("GRAPH PROFILER STATISTICS")
        w(sep)

        # Timing per region
        region_time = {"forward": 0.0, "loss": 0.0, "backward": 0.0, "optimizer": 0.0}
        region_count = {k: 0 for k in region_time}
        for node in self.nodes_list:
            r = self.node_region.get(node, "other")
            if r in region_time:
                region_time[r] += self.avg_runtimes.get(node.name, 0.0)
                region_count[r] += 1
        total_time = sum(region_time.values()) or 1.0

        w(f"\n{'Region':<12} {'Nodes':>6} {'Time (ms)':>12} {'%':>8}")
        w("-" * 42)
        for r in ["forward", "loss", "backward", "optimizer"]:
            pct = region_time[r] / total_time * 100
            w(f"{r:<12} {region_count[r]:>6} {region_time[r]:>12.3f} {pct:>7.1f}%")
        w(f"{'TOTAL':<12} {sum(region_count.values()):>6} {total_time:>12.3f}")

        # Peak memory
        w(f"\nOverall peak memory : {self.avg_peak_memory / MB:>9.3f} MB")
        w(f"Fwd+Bwd peak memory : {self.avg_fwdbwd_peak / MB:>9.3f} MB")
        if self.fwdbwd_peak_breakdown:
            w("\n  Breakdown at fwd+bwd peak:")
            for nt in [NodeType.PARAM, NodeType.ACT, NodeType.GRAD,
                       NodeType.OPT_STATE, NodeType.OTHER]:
                v = self.fwdbwd_peak_breakdown.get(nt, 0)
                pct = v / self.avg_fwdbwd_peak * 100 if self.avg_fwdbwd_peak > 0 else 0
                w(f"    {nt.name:<10}: {v / MB:>8.3f} MB  ({pct:>5.1f}%)")

        # Activation idle spans
        w(f"\n{'Activation':<35} {'Created':>7} {'LastFwd':>7} "
          f"{'1stBwd':>7} {'Idle':>5} {'MB':>8}")
        w("-" * 75)
        for act in self.activation_nodes:
            info = self.act_info[act]
            mem_mb = self._node_output_mem.get(act.name, 0) / MB
            idle = ((info["first_bwd_use"] - info["last_fwd_use"])
                    if info["first_bwd_use"] is not None else 0)
            fb = str(info["first_bwd_use"]) if info["first_bwd_use"] is not None else "N/A"
            w(f"{act.name:<35} {info['created_at']:>7} {info['last_fwd_use']:>7} "
              f"{fb:>7} {idle:>5} {mem_mb:>8.4f}")
        w(sep)
        return "\n".join(lines)

    def print_stats(self) -> None:
        print(self._format_stats())

    def save_stats(self, path: str = "profiler_stats.txt") -> None:
        """Write the full stats report to a text file."""
        with open(path, "w") as f:
            f.write(self._format_stats() + "\n")
        print(f"[GraphProfiler] Stats saved to '{path}'")

    def save_memory_plot(self, path: str = "profiler_memory.png",
                         title: str = "") -> None:
        """
        Save a memory-vs-node-index plot of the last profiling iteration.
        Shows total live memory at each step, with vertical lines marking
        the forward/backward and backward/optimizer boundaries.
        """
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import matplotlib.patches as mpatches
        except ImportError:
            print("[GraphProfiler] matplotlib not installed — skipping plot.")
            return

        if not self.memory_timeline:
            print("[GraphProfiler] No timeline data — run aggregate_stats() first.")
            return

        MB = 1024 * 1024
        mem_mb = [e["total_memory"] / MB for e in self.memory_timeline]
        xs = list(range(len(mem_mb)))

        fig, ax = plt.subplots(figsize=(14, 5))

        # Shaded phase regions
        n = len(xs)
        alpha = 0.08
        if self.sep_idx is not None:
            ax.axvspan(0, self.sep_idx, color="steelblue", alpha=alpha)
        if self.sep_backward_idx is not None and self.sep_idx is not None:
            ax.axvspan(self.sep_idx, self.sep_backward_idx, color="orange", alpha=alpha)
        if self.optimizer_start_idx is not None and self.sep_backward_idx is not None:
            ax.axvspan(self.sep_backward_idx, self.optimizer_start_idx,
                       color="tomato", alpha=alpha)
        if self.optimizer_start_idx is not None:
            ax.axvspan(self.optimizer_start_idx, n - 1, color="green", alpha=alpha)

        ax.plot(xs, mem_mb, color="royalblue", linewidth=1.6, label="Live memory")

        # Vertical boundary lines
        line_kw = dict(linewidth=1.3, linestyle=":", color="black", alpha=0.7)
        labels = [(self.sep_idx, "fwd end"),
                  (self.sep_backward_idx, "bwd start"),
                  (self.optimizer_start_idx, "opt start")]
        for idx, label in labels:
            if idx is not None:
                ax.axvline(idx, **line_kw)
                ax.text(idx + 0.5, max(mem_mb) * 0.02, label,
                        fontsize=8, rotation=90, va="bottom", color="black")

        # Peak annotation
        peak = max(mem_mb)
        peak_idx = mem_mb.index(peak)
        ax.annotate(f"Peak {peak:.1f} MB",
                    xy=(peak_idx, peak),
                    xytext=(peak_idx + max(n // 20, 3), peak * 0.92),
                    fontsize=9, color="royalblue",
                    arrowprops=dict(arrowstyle="->", color="royalblue", lw=1.2))

        # Legend patches for regions
        patches = [
            mpatches.Patch(color="steelblue", alpha=0.3, label="Forward"),
            mpatches.Patch(color="orange",    alpha=0.3, label="Loss"),
            mpatches.Patch(color="tomato",    alpha=0.3, label="Backward"),
            mpatches.Patch(color="green",     alpha=0.3, label="Optimizer"),
        ]
        ax.legend(handles=[ax.lines[0]] + patches, fontsize=9, loc="upper right")

        ax.set_xlabel("Node index", fontsize=12)
        ax.set_ylabel("Live memory (MB)", fontsize=12)
        ax.set_title(title or "GraphProfiler — Memory Timeline", fontsize=12)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"[GraphProfiler] Memory plot saved to '{path}'")
