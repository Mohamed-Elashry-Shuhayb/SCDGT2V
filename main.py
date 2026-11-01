"""
SCDG-T2V: Main Pipeline & Test Suite
======================================
Orchestrates the full SCDG-T2V pipeline and runs comprehensive tests.

Usage:
    python main.py

Pipeline stages:
  1. Semantic Parsing  (SemanticParser)
  2. CG Construction   (TemporalCGChain)
  3. Conditioning      (ConditioningConverter)
  4. Visualization     (SCDGVisualizer)
  5. SRPS Evaluation   (ConditioningConverter.compute_srps)
"""

import json
import os
import sys
import time
from typing import Dict, List, Any

# Ensure local imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from semantic_parser import SemanticParser, CDFrame, TemporalChain
from semantic_parser_v2 import SemanticParserV2
from cinematic_enricher import CinematicEnricher
from llm_parser import LLMParser
from conceptual_graph import TemporalCGChain, ConceptualGraph
from conditioning_converter import ConditioningConverter, VideoScript
from visualizer import SCDGVisualizer

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# Test sentences covering all 11 CD primitives
# ─────────────────────────────────────────────────────────────

TEST_CASES = {
    "ATRANS — Simple transfer": (
        "John gives Mary a book in the kitchen."
    ),
    "ATRANS — With motive": (
        "John sends the letter to Sarah because she needs it for the exam."
    ),
    "PTRANS — Movement": (
        "Mary runs quickly to the park."
    ),
    "MTRANS — Communication": (
        "David tells Alice about the meeting urgently."
    ),
    "MBUILD — Cognitive": (
        "The student thinks carefully about the problem."
    ),
    "PROPEL — Force": (
        "John kicks the ball toward the goal."
    ),
    "MOVE — Body part": (
        "Mary waves her hand at David."
    ),
    "INGEST — Eating": (
        "Alice eats the food slowly at the table."
    ),
    "GRASP — Manipulation": (
        "John grabs the key from the bag."
    ),
    "ATTEND — Perception": (
        "Mary watches the game carefully."
    ),
    "SPEAK — Utterance": (
        "David whispers to Mary in the library."
    ),
    "Multi-event — Temporal chain": (
        "John gives Mary a book. Then she reads it quietly in the library. "
        "Later David tells John about the results."
    ),
    "Multi-event — Causal chain": (
        "Alice runs to the store because she needs food. "
        "Then she buys water and gives it to Bob."
    ),
    "Complex — All roles": (
        "John urgently sends Mary the important document in the office "
        "because she needs it for the meeting."
    ),
    "Instrumental — Hit by throwing": (
        "John hit Mary by throwing a stick at her."
    ),
}

# Simulated generated captions for SRPS evaluation
SIMULATED_CAPTIONS = {
    "ATRANS — Simple transfer":       "John hands a book to Mary.",
    "ATRANS — With motive":           "John sends a letter to Sarah.",
    "PTRANS — Movement":              "Mary walks to the park.",
    "MTRANS — Communication":         "David speaks to Alice about the meeting.",
    "MBUILD — Cognitive":             "A student thinks about a problem.",
    "PROPEL — Force":                 "John pushes the ball.",
    "MOVE — Body part":               "Mary raises her hand.",
    "INGEST — Eating":                "Alice eats at a table.",
    "GRASP — Manipulation":           "John picks up a key.",
    "ATTEND — Perception":            "Mary watches a game.",
    "SPEAK — Utterance":              "David whispers in a library.",
    "Multi-event — Temporal chain":   "John gives Mary a book and she reads it.",
    "Multi-event — Causal chain":     "Alice goes to the store and buys water.",
    "Complex — All roles":            "John sends Mary a document in the office.",
    "Instrumental — Hit by throwing": "John throws a stick and it hits Mary.",
}


class SCDGPipeline:
    """Full SCDG-T2V pipeline orchestrator."""

    def __init__(self, use_llm: bool = False, use_spacy: bool = True):
        self.use_llm = use_llm
        self.use_spacy = use_spacy
        
        # Always use a structured parser for Stage 1 now
        if use_spacy:
            self.parser = SemanticParserV2()
        else:
            self.parser = SemanticParser()
            
        # If use_llm is True, we use it as an enricher AFTER parsing
        self.enricher = CinematicEnricher() if use_llm else None
        
        self.converter = ConditioningConverter()
        self.visualizer = SCDGVisualizer(OUTPUT_DIR)

    def run(self, text: str, label: str = "test") -> Dict[str, Any]:
        """Run the complete pipeline on input text."""
        results: Dict[str, Any] = {"label": label, "input": text}

        # ── Stage 1: Semantic Parsing ──────────────────────────
        t0 = time.time()
        temporal_chain: TemporalChain = self.parser.parse(text)
        results["parse_time_ms"] = (time.time() - t0) * 1000
        results["num_events"]    = len(temporal_chain.frames)
        results["entities"]      = temporal_chain.entities
        results["connectives"]   = temporal_chain.connectives

        if not temporal_chain.frames:
            results["error"] = "No CD frames extracted"
            return results

        results["cd_frames"] = [
            {
                "event":     f.event_index,
                "primitive": f.primitive,
                "actor":     f.actor,
                "object":    f.object,
                "recipient": f.recipient,
                "motive":    f.motive,
                "manner":    f.manner,
                "location":  f.location,
                "temporal":  f.temporal,
                "confidence":f.confidence,
            }
            for f in temporal_chain.frames
        ]

        # ── Stage 2: CG Construction ───────────────────────────
        t1 = time.time()
        cg_chain = TemporalCGChain(temporal_chain)
        results["cg_time_ms"]  = (time.time() - t1) * 1000
        results["cg_stats"]    = cg_chain.get_statistics()
        results["cg_data"]     = cg_chain.to_dict()

        # ── Stage 2.5: Cinematic Enrichment (Optional) ─────────
        enrichments = None
        unified_enrichment = None
        if self.enricher:
            t_enrich = time.time()
            enrichments = self.enricher.enrich_chain(cg_chain)
            try:
                # NEW (Phase 1 fix): Use primary-only enrichment to avoid verb decomposition leaking
                unified_enrichment = self.enricher.enrich_unified_primary_only(cg_chain)
            except Exception as e:
                print(f"Failed to generate unified enrichment: {e}")
            results["enrich_time_ms"] = (time.time() - t_enrich) * 1000
            results["enrichments"] = enrichments
            if unified_enrichment:
                results["unified_enrichment"] = unified_enrichment

        # ── Stage 3: Conditioning Signals ──────────────────────
        t2 = time.time()
        script: VideoScript = self.converter.convert(
            cg_chain, enrichments=enrichments, unified_enrichment=unified_enrichment
        )
        results["conditioning_time_ms"] = (time.time() - t2) * 1000
        results["video_script"] = {
            "title":         script.title,
            "total_duration":script.total_duration_s,
            "frames": [
                {
                    "event":            f.event_index,
                    "primitive":        f.primitive,
                    "structured_prompt":f.structured_prompt,
                    "simplified_prompt":f.simplified_prompt,
                    "duration_s":       f.duration_s,
                    "confidence":       f.confidence,
                    "layout": [
                        {
                            "entity": sp.entity_label,
                            "role":   sp.role,
                            "type":   sp.entity_type,
                            "bbox":   [sp.x, sp.y, sp.w, sp.h],
                            "depth":  sp.depth,
                        }
                        for sp in f.layout
                    ],
                    "embedding_keys": list(f.entity_embeddings.keys()),
                    "embedding_dims": {
                        k: int(v.shape[0])
                        for k, v in f.entity_embeddings.items()
                    },
                    "camera":   f.visual_properties.get("camera", ""),
                    "lighting": f.visual_properties.get("lighting", ""),
                    "motion":   f.visual_properties.get("motion_type", ""),
                }
                for f in script.frames
            ],
        }

        results["total_pipeline_ms"] = (time.time() - t0) * 1000
        return results

    def run_with_srps(
        self, text: str, caption: str, label: str = "test"
    ) -> Dict[str, Any]:
        """Run pipeline + compute SRPS against a simulated generated caption."""
        result = self.run(text, label)
        if "error" in result:
            return result

        # Compute SRPS for each frame
        srps_results = []
        for frame_data in result["cd_frames"]:
            # Reconstruct CDFrame
            original_frame = CDFrame(
                primitive=frame_data["primitive"],
                actor=frame_data["actor"],
                object=frame_data["object"],
                recipient=frame_data["recipient"],
                motive=frame_data["motive"],
                location=frame_data["location"],
                manner=frame_data["manner"],
                event_index=frame_data["event"],
            )
            srps = self.converter.compute_srps(
                original_frame, caption, self.parser
            )
            srps_results.append(srps)

        result["srps"] = srps_results
        result["avg_srps"] = (
            sum(r.get("SRPS", 0.0) for r in srps_results) / len(srps_results)
            if srps_results else 0.0
        )
        return result

    def visualize(
        self, text: str, label: str = "vis"
    ) -> Dict[str, str]:
        """Run pipeline and generate all visualizations."""
        temporal_chain = self.parser.parse(text)
        if not temporal_chain.frames:
            return {"error": "No frames extracted"}

        cg_chain = TemporalCGChain(temporal_chain)
        script   = self.converter.convert(cg_chain)

        paths: Dict[str, str] = {}

        # Full pipeline figure
        safe_label = label.replace(" ", "_").replace("—", "").replace("/", "_")[:30]
        full_path = os.path.join(OUTPUT_DIR, f"{safe_label}_full.png")
        paths["full_pipeline"] = self.visualizer.visualize_full_pipeline(
            cg_chain, script, save_path=full_path
        )

        # Unified temporal graph
        unified_path = os.path.join(OUTPUT_DIR, f"{safe_label}_unified.png")
        paths["unified_graph"] = self.visualizer.visualize_unified_graph(
            cg_chain, save_path=unified_path
        )

        return paths


def print_separator(title: str, width: int = 70) -> None:
    pad = (width - len(title) - 2) // 2
    print("\n" + "═" * pad + f" {title} " + "═" * pad)


def print_result(result: Dict, verbose: bool = False) -> None:
    """Pretty-print pipeline result."""
    print(f"\n  Input   : {result['input'][:80]}")
    print(f"  Events  : {result.get('num_events', 0)}")

    for i, frame in enumerate(result.get("cd_frames", [])):
        print(f"\n  ┌─ Event {i+1} {'─'*40}")
        print(f"  │  Primitive : {frame['primitive']}")
        print(f"  │  Actor     : {frame['actor'] or '—'}")
        print(f"  │  Object    : {frame['object'] or '—'}")
        print(f"  │  Recipient : {frame['recipient'] or '—'}")
        print(f"  │  Motive    : {frame['motive'] or '—'}")
        print(f"  │  Location  : {frame['location'] or '—'}")
        print(f"  │  Manner    : {frame['manner'] or '—'}")
        print(f"  │  Confidence: {frame['confidence']:.0%}")

    for i, vs_frame in enumerate(
        result.get("video_script", {}).get("frames", [])
    ):
        print(f"\n  ┌─ Video Frame {i+1} {'─'*35}")
        print(f"  │  Structured  : {vs_frame['structured_prompt'][:70]}")
        print(f"  │  Simplified  : {vs_frame['simplified_prompt'][:70]}")
        print(f"  │  Camera      : {vs_frame['camera']}")
        print(f"  │  Lighting    : {vs_frame['lighting']}")
        print(f"  │  Motion      : {vs_frame['motion']}")
        print(f"  │  Duration    : {vs_frame['duration_s']}s")
        if verbose and vs_frame.get("layout"):
            print(f"  │  Layout      :")
            for sp in vs_frame["layout"]:
                print(f"  │    {sp['role']:12s} {sp['entity']:15s} bbox={sp['bbox']}")

    if "srps" in result:
        print(f"\n  ┌─ SRPS Evaluation {'─'*35}")
        for i, s in enumerate(result["srps"]):
            print(f"  │  Event {i+1} SRPS: {s.get('SRPS', 0):.3f}")
        print(f"  │  Avg SRPS    : {result.get('avg_srps', 0):.3f}")

    print(f"\n  Timing  : parse={result.get('parse_time_ms',0):.1f}ms  "
          f"cg={result.get('cg_time_ms',0):.1f}ms  "
          f"cond={result.get('conditioning_time_ms',0):.1f}ms  "
          f"total={result.get('total_pipeline_ms',0):.1f}ms")


def run_all_tests() -> None:
    """Run all test cases and summarize."""
    pipeline = SCDGPipeline(use_llm=True)
    all_results = []
    n_pass = 0
    n_fail = 0

    print_separator("SCDG-T2V FULL PIPELINE TEST SUITE", 70)
    print(f"  Testing {len(TEST_CASES)} cases across all 11 CD primitives\n")

    for label, text in TEST_CASES.items():
        caption = SIMULATED_CAPTIONS.get(label, "")
        result = pipeline.run_with_srps(text, caption, label)

        has_frames = result.get("num_events", 0) > 0
        has_prompt = any(
            f.get("structured_prompt")
            for f in result.get("video_script", {}).get("frames", [])
        )
        passed = has_frames and has_prompt

        status = "✓ PASS" if passed else "✗ FAIL"
        if passed:
            n_pass += 1
        else:
            n_fail += 1

        print_separator(f"{status}  {label}")
        print_result(result, verbose=False)
        all_results.append({"label": label, "passed": passed, "result": result})

    # ── Summary ──────────────────────────────────────────────
    print_separator("TEST SUMMARY", 70)
    print(f"\n  Total : {len(TEST_CASES)}")
    print(f"  Pass  : {n_pass}")
    print(f"  Fail  : {n_fail}")

    # Primitive coverage
    primitives_seen = set()
    for r in all_results:
        for f in r["result"].get("cd_frames", []):
            primitives_seen.add(f["primitive"])

    print(f"\n  CD Primitives detected: {len(primitives_seen)}/11")
    print(f"  Primitives: {', '.join(sorted(primitives_seen))}")

    avg_srps_all = []
    for r in all_results:
        if "avg_srps" in r["result"]:
            avg_srps_all.append(r["result"]["avg_srps"])
    if avg_srps_all:
        print(f"\n  Avg SRPS across all tests: {sum(avg_srps_all)/len(avg_srps_all):.3f}")

    return all_results


def run_visualizations() -> None:
    """Generate visualization outputs."""
    pipeline = SCDGPipeline(use_llm=True)

    print_separator("GENERATING VISUALIZATIONS", 70)

    # Visualize the multi-event and complex cases
    viz_cases = {
        "Multi-event — Temporal chain": TEST_CASES["Multi-event — Temporal chain"],
        "Complex — All roles":          TEST_CASES["Complex — All roles"],
        "ATRANS — With motive":         TEST_CASES["ATRANS — With motive"],
        "Instrumental — Hit by throwing": TEST_CASES["Instrumental — Hit by throwing"],
    }

    for label, text in viz_cases.items():
        print(f"\n  Generating: {label}")
        paths = pipeline.visualize(text, label)
        for k, p in paths.items():
            if p and os.path.exists(p):
                size_kb = os.path.getsize(p) / 1024
                print(f"    [{k}] → {p} ({size_kb:.1f} KB)")

    # SRPS visualization
    print(f"\n  Generating SRPS visualization...")
    temporal_chain = pipeline.parser.parse(
        TEST_CASES["Multi-event — Temporal chain"]
    )
    cg_chain = TemporalCGChain(temporal_chain)

    srps_results = []
    for cg in cg_chain.cgs:
        caption = SIMULATED_CAPTIONS.get("Multi-event — Temporal chain", "")
        srps = pipeline.converter.compute_srps(cg.frame, caption, pipeline.parser)
        srps_results.append(srps)

    srps_path = pipeline.visualizer.visualize_srps_scores(srps_results)
    if srps_path and os.path.exists(srps_path):
        print(f"    [srps] → {srps_path} ({os.path.getsize(srps_path)/1024:.1f} KB)")


def export_json_report(results: list) -> str:
    """Export full test results as JSON."""
    report_path = os.path.join(OUTPUT_DIR, "test_report.json")

    # Make results JSON-serializable
    def sanitize(obj):
        if isinstance(obj, dict):
            return {k: sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [sanitize(v) for v in obj]
        if hasattr(obj, "tolist"):
            return obj.tolist()
        if hasattr(obj, "item"):
            return obj.item()
        return obj

    clean = sanitize(results)
    with open(report_path, "w") as f:
        json.dump(clean, f, indent=2)
    return report_path


if __name__ == "__main__":
    print("\n" + "█" * 70)
    print("  SCDG-T2V: Semantically Grounded Text-to-Video Pipeline")
    print("  Stage 1→3 Implementation + Test Suite")
    print("█" * 70)

    # Run all tests
    results = run_all_tests()

    # Generate visualizations
    run_visualizations()

    # Export JSON report
    report_path = export_json_report(results)
    print(f"\n  JSON report → {report_path}")

    print("\n" + "█" * 70)
    print("  Pipeline complete. Check output/ for visualizations.")
    print("█" * 70 + "\n")
