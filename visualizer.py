"""
SCDG-T2V: Visualization Module
================================
Renders:
  1. Conceptual Graph diagrams (networkx → matplotlib)
  2. Temporal chain overview
  3. Layout specification previews
  4. Pipeline summary report (text + figure)
"""

import matplotlib
matplotlib.use("Agg")   # non-interactive backend

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import networkx as nx
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import os

from conceptual_graph import TemporalCGChain, ConceptualGraph
from conditioning_converter import VideoScript, LayoutSpec


# ── Color palette per node type ────────────────────────────────
NODE_COLORS = {
    "Person":  "#4A90D9",
    "Object":  "#7ED321",
    "Place":   "#F5A623",
    "Event":   "#9B59B6",
    "Action":  "#E74C3C",
    "Concept": "#95A5A6",
    "Motive":  "#E91E63",
    "Unknown": "#BDC3C7",
}

EDGE_COLORS = {
    "Agent":       "#2C3E50",
    "Theme":       "#27AE60",
    "Recipient":   "#2980B9",
    "Cause":       "#E91E63",
    "Location":    "#F39C12",
    "Manner":      "#8E44AD",
    "Direction":   "#16A085",
    "PRECEDES":    "#E74C3C",
    "CAUSES":      "#FF6B35",   # causal chain within same surface verb (orange)
    "SAME_ENTITY": "#95A5A6",
}

PRIMITIVE_COLORS = {
    "ATRANS": "#3498DB", "PTRANS": "#2ECC71", "MTRANS": "#9B59B6",
    "MBUILD": "#E67E22", "PROPEL": "#E74C3C", "MOVE":   "#1ABC9C",
    "INGEST": "#F39C12", "EXPEL":  "#7F8C8D", "GRASP":  "#D35400",
    "ATTEND": "#2980B9", "SPEAK":  "#8E44AD", "UNKNOWN":"#95A5A6",
}


class SCDGVisualizer:
    """Visualization utilities for the SCDG-T2V pipeline."""

    def __init__(self, output_dir: str = "/home/claude/scdg_t2v/output"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    # ── Main pipeline visualization ────────────────────────────

    def visualize_full_pipeline(
        self,
        chain: TemporalCGChain,
        script: VideoScript,
        save_path: Optional[str] = None,
    ) -> str:
        """Master figure: CG(s) + layout + conditioning summary."""
        n_events = len(chain.cgs)
        fig = plt.figure(figsize=(20, 6 + 5 * n_events), constrained_layout=True)
        fig.patch.set_facecolor("#1A1A2E")

        # Title
        fig.suptitle(
            f"SCDG-T2V Pipeline: {script.title}",
            fontsize=16, fontweight="bold", color="white", y=1.0,
        )

        outer = gridspec.GridSpec(n_events + 1, 1, figure=fig, hspace=0.4)

        # Row 0: pipeline overview banner
        ax_banner = fig.add_subplot(outer[0])
        self._draw_pipeline_banner(ax_banner, chain, script)

        # One row per event
        for i, (cg, frame_signal) in enumerate(
            zip(chain.cgs, script.frames)
        ):
            inner = gridspec.GridSpecFromSubplotSpec(
                1, 3, subplot_spec=outer[i + 1], wspace=0.3
            )
            ax_cg  = fig.add_subplot(inner[0])
            ax_lay = fig.add_subplot(inner[1])
            ax_inf = fig.add_subplot(inner[2])

            self._draw_cg(ax_cg, cg, title=f"Event {i+1}: {cg.frame.primitive}")
            self._draw_layout(ax_lay, frame_signal.layout, title="Scene Layout")
            self._draw_info_panel(ax_inf, frame_signal, title="Conditioning Info")

        save_path = save_path or os.path.join(self.output_dir, "full_pipeline.png")
        plt.savefig(save_path, dpi=120, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        return save_path

    def visualize_cg_only(
        self, cg: ConceptualGraph, save_path: Optional[str] = None
    ) -> str:
        """Render a single CG diagram."""
        fig, ax = plt.subplots(figsize=(10, 7))
        fig.patch.set_facecolor("#1A1A2E")
        ax.set_facecolor("#1A1A2E")
        self._draw_cg(ax, cg, title=f"CG: {cg.frame.primitive} — '{cg.frame.raw_predicate}'")
        save_path = save_path or os.path.join(
            self.output_dir, f"cg_event_{cg.frame.event_index}.png"
        )
        plt.savefig(save_path, dpi=120, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        return save_path

    def visualize_unified_graph(
        self, chain: TemporalCGChain, save_path: Optional[str] = None
    ) -> str:
        """Render the full unified temporal graph."""
        G = chain.unified_graph
        fig, ax = plt.subplots(figsize=(16, 10))
        fig.patch.set_facecolor("#1A1A2E")
        ax.set_facecolor("#1A1A2E")
        ax.set_title(
            "Unified Temporal Conceptual Graph",
            color="white", fontsize=14, fontweight="bold",
        )

        if G.number_of_nodes() == 0:
            ax.text(0.5, 0.5, "No graph data", ha="center", va="center",
                    color="white", fontsize=14)
        else:
            self._draw_networkx_graph(ax, G)

        save_path = save_path or os.path.join(self.output_dir, "unified_graph.png")
        plt.savefig(save_path, dpi=120, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        return save_path

    def visualize_srps_scores(
        self,
        srps_results: List[Dict],
        save_path: Optional[str] = None,
    ) -> str:
        """Bar chart of SRPS scores per event and role."""
        if not srps_results:
            return ""
        roles = [r for r in srps_results[0] if r != "SRPS"]
        n_events = len(srps_results)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.patch.set_facecolor("#1A1A2E")

        # Left: per-role scores per event
        ax1 = axes[0]
        ax1.set_facecolor("#16213E")
        x = np.arange(len(roles))
        width = 0.8 / max(n_events, 1)
        colors = plt.cm.Set2(np.linspace(0, 1, n_events))

        for i, res in enumerate(srps_results):
            scores = [res.get(r, 0.0) for r in roles]
            bars = ax1.bar(
                x + i * width - (n_events - 1) * width / 2,
                scores,
                width * 0.9,
                label=f"Event {i+1}",
                color=colors[i],
                alpha=0.85,
            )
        ax1.set_xticks(x)
        ax1.set_xticklabels(roles, color="white", fontsize=9, rotation=15)
        ax1.set_ylim(0, 1.05)
        ax1.set_ylabel("Score", color="white")
        ax1.set_title("SRPS by Role", color="white", fontweight="bold")
        ax1.legend(facecolor="#1A1A2E", labelcolor="white", fontsize=8)
        ax1.tick_params(colors="white")
        for spine in ax1.spines.values():
            spine.set_edgecolor("#444")

        # Right: overall SRPS gauge per event
        ax2 = axes[1]
        ax2.set_facecolor("#16213E")
        event_srps = [r.get("SRPS", 0.0) for r in srps_results]
        event_labels = [f"Event {i+1}" for i in range(n_events)]
        bar_colors = ["#2ECC71" if s >= 0.7 else "#F39C12" if s >= 0.4 else "#E74C3C"
                      for s in event_srps]
        ax2.barh(event_labels, event_srps, color=bar_colors, alpha=0.85)
        ax2.set_xlim(0, 1.05)
        ax2.set_xlabel("SRPS Score", color="white")
        ax2.set_title("Overall SRPS per Event", color="white", fontweight="bold")
        ax2.axvline(0.7, color="#2ECC71", linestyle="--", alpha=0.6, label="Good (0.7)")
        ax2.axvline(0.4, color="#F39C12", linestyle="--", alpha=0.6, label="Fair (0.4)")
        for i, (label, score) in enumerate(zip(event_labels, event_srps)):
            ax2.text(score + 0.02, i, f"{score:.2f}", va="center",
                     color="white", fontsize=10)
        ax2.legend(facecolor="#1A1A2E", labelcolor="white", fontsize=8)
        ax2.tick_params(colors="white")
        for spine in ax2.spines.values():
            spine.set_edgecolor("#444")

        plt.tight_layout()
        save_path = save_path or os.path.join(self.output_dir, "srps_scores.png")
        plt.savefig(save_path, dpi=120, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        return save_path

    # ── Drawing helpers ─────────────────────────────────────────

    def _draw_cg(
        self, ax: plt.Axes, cg: ConceptualGraph, title: str = ""
    ) -> None:
        G = cg.graph
        ax.set_facecolor("#16213E")
        if title:
            prim_color = PRIMITIVE_COLORS.get(cg.frame.primitive, "#95A5A6")
            ax.set_title(title, color=prim_color, fontsize=10, fontweight="bold")

        if G.number_of_nodes() == 0:
            ax.text(0.5, 0.5, "No nodes", ha="center", va="center",
                    color="white")
            ax.axis("off")
            return

        self._draw_networkx_graph(ax, G)

    def _draw_networkx_graph(self, ax: plt.Axes, G: nx.DiGraph) -> None:
        """Draw a NetworkX graph with typed node/edge colors."""
        if G.number_of_nodes() == 0:
            ax.axis("off")
            return

        try:
            pos = nx.spring_layout(G, seed=42, k=2.5)
        except Exception:
            pos = nx.circular_layout(G)

        # Node colors and sizes
        node_color_list = []
        node_size_list  = []
        for n, data in G.nodes(data=True):
            ntype = data.get("node_type", "Unknown")
            color = NODE_COLORS.get(ntype, NODE_COLORS["Unknown"])
            node_color_list.append(color)
            size = 2800 if ntype == "Action" else 1800
            node_size_list.append(size)

        # Draw nodes
        nx.draw_networkx_nodes(
            G, pos, ax=ax,
            node_color=node_color_list,
            node_size=node_size_list,
            alpha=0.9,
        )

        # Draw labels
        labels = {n: self._truncate(data.get("label", n), 14)
                  for n, data in G.nodes(data=True)}
        nx.draw_networkx_labels(
            G, pos, labels=labels, ax=ax,
            font_size=7, font_color="white", font_weight="bold",
        )

        # Draw edges by relation type
        edge_groups: Dict[str, list] = {}
        for u, v, data in G.edges(data=True):
            rel = data.get("relation", "")
            edge_groups.setdefault(rel, []).append((u, v))

        for rel, edges in edge_groups.items():
            color = EDGE_COLORS.get(rel, "#BDC3C7")
            style = "dashed" if rel in ("PRECEDES", "SAME_ENTITY") else "solid"
            nx.draw_networkx_edges(
                G, pos, edgelist=edges, ax=ax,
                edge_color=color,
                style=style,
                arrows=True,
                arrowsize=15,
                width=1.8,
                connectionstyle="arc3,rad=0.1",
            )

        # Edge labels
        edge_labels = {
            (u, v): data.get("relation", "")
            for u, v, data in G.edges(data=True)
        }
        nx.draw_networkx_edge_labels(
            G, pos, edge_labels=edge_labels, ax=ax,
            font_size=6, font_color="#FFD700",
            bbox=dict(boxstyle="round,pad=0.2", fc="#1A1A2E", alpha=0.7),
        )

        # Legend
        legend_patches = [
            mpatches.Patch(color=color, label=ntype)
            for ntype, color in NODE_COLORS.items()
            if any(
                G.nodes[n].get("node_type") == ntype
                for n in G.nodes
            )
        ]
        if legend_patches:
            ax.legend(
                handles=legend_patches, loc="lower left",
                fontsize=6, facecolor="#1A1A2E", labelcolor="white",
                framealpha=0.8,
            )
        ax.axis("off")

    def _draw_layout(
        self, ax: plt.Axes, layout: List[LayoutSpec], title: str = ""
    ) -> None:
        """Draw bounding box scene layout."""
        ax.set_facecolor("#0F3460")
        if title:
            ax.set_title(title, color="white", fontsize=10, fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.invert_yaxis()
        ax.axis("off")

        # Draw background grid
        ax.add_patch(mpatches.FancyBboxPatch(
            (0, 0), 1, 1, linewidth=1, edgecolor="#444",
            facecolor="#0D2137", boxstyle="square,pad=0",
        ))

        role_palette = {
            "Actor":     "#4A90D9",
            "Recipient": "#E74C3C",
            "Object":    "#7ED321",
            "Location":  "#F5A623",
            "Motive":    "#E91E63",
            "Action":    "#9B59B6",
        }

        for spec in layout:
            if spec.depth == "background":
                continue
            color = role_palette.get(spec.role, "#95A5A6")
            rect = mpatches.FancyBboxPatch(
                (spec.x, spec.y), spec.w, spec.h,
                linewidth=2, edgecolor=color,
                facecolor=color, alpha=0.25,
                boxstyle="round,pad=0.01",
            )
            ax.add_patch(rect)
            ax.text(
                spec.x + spec.w / 2,
                spec.y + spec.h / 2,
                f"{spec.role}\n{self._truncate(spec.entity_label, 10)}",
                ha="center", va="center",
                color="white", fontsize=7, fontweight="bold",
                wrap=True,
            )

    def _draw_info_panel(
        self, ax: plt.Axes, signal: Any, title: str = ""
    ) -> None:
        """Text panel showing conditioning signal details."""
        ax.set_facecolor("#16213E")
        ax.axis("off")
        if title:
            ax.set_title(title, color="white", fontsize=10, fontweight="bold")

        lines = [
            ("Primitive", signal.primitive),
            ("Prompt", self._truncate(signal.simplified_prompt, 40)),
            ("Duration", f"{signal.duration_s:.1f}s"),
            ("Confidence", f"{signal.confidence:.0%}"),
            ("Camera", signal.visual_properties.get("camera", "—").replace("_", " ")),
            ("Lighting", signal.visual_properties.get("lighting", "—")),
            ("Motion", signal.visual_properties.get("motion_type", "—").replace("_", " ")),
            ("Entities", str(len(signal.layout))),
            ("Embed dims", str(sum(v.shape[0] for v in signal.entity_embeddings.values()))),
        ]
        y = 0.92
        for key, val in lines:
            ax.text(0.05, y, f"{key}:", color="#AAB7B8", fontsize=8, fontweight="bold",
                    transform=ax.transAxes)
            ax.text(0.42, y, str(val), color="white", fontsize=8,
                    transform=ax.transAxes, wrap=True)
            y -= 0.10

        # Primitive color badge
        prim_color = PRIMITIVE_COLORS.get(signal.primitive, "#95A5A6")
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.05, 0.02), 0.3, 0.06, transform=ax.transAxes,
            facecolor=prim_color, alpha=0.8,
            boxstyle="round,pad=0.01",
        ))
        ax.text(0.20, 0.05, signal.primitive, color="white", fontsize=8,
                fontweight="bold", ha="center", transform=ax.transAxes)

    def _draw_pipeline_banner(
        self, ax: plt.Axes, chain: TemporalCGChain, script: VideoScript
    ) -> None:
        """Top banner with pipeline summary stats."""
        ax.set_facecolor("#0D0D1A")
        ax.axis("off")
        stats = chain.get_statistics()

        items = [
            ("Events", str(stats["num_events"])),
            ("Total Nodes", str(stats["total_nodes"])),
            ("Total Edges", str(stats["total_edges"])),
            ("Entities", str(stats["entity_count"])),
            ("Primitives", ", ".join(stats["primitives_used"])),
            ("Duration", f"{script.total_duration_s:.1f}s"),
            ("Avg Confidence", f"{stats['avg_confidence']:.0%}"),
        ]
        x = 0.02
        for key, val in items:
            ax.text(x, 0.65, key, color="#AAB7B8", fontsize=9,
                    fontweight="bold", transform=ax.transAxes)
            ax.text(x, 0.25, val, color="white", fontsize=10,
                    transform=ax.transAxes)
            x += 1.0 / len(items)

        ax.set_title(
            "Pipeline Summary", color="white",
            fontsize=11, fontweight="bold",
        )

    @staticmethod
    def _truncate(text: str, maxlen: int) -> str:
        if len(text) <= maxlen:
            return text
        return text[:maxlen - 1] + "…"
