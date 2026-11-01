"""
human_eval_scorer.py
=====================
Scores filled-in human_eval_*.csv sheets and produces:
  - Per-prompt win/tie/loss breakdown (SCDG vs Baseline)
  - Per-role aggregate win rates
  - Inter-annotator agreement (Cohen's kappa for 2, Fleiss' kappa for 3+)
  - Combined report alongside the automated SRPS results (if available)

USAGE
-----
  # Score one evaluator
  py human_eval_scorer.py human_eval_alice.csv

  # Score multiple evaluators + compute inter-annotator agreement
  py human_eval_scorer.py human_eval_alice.csv human_eval_bob.csv

  # With glob (Windows PowerShell)
  py human_eval_scorer.py (Get-Item human_eval_*.csv)

  # Export JSON
  py human_eval_scorer.py human_eval_*.csv --export output/human_eval_results.json

PREFERENCE COLUMN VALUES
------------------------
  A    — Video A is better
  Tie  — No clear winner
  B    — Video B is better
  (case-insensitive; "a", "A", "tie", "TIE", "b", "B" all accepted)
"""

import sys
import os
import csv
import json
import argparse
import math
from collections import defaultdict
from typing import Dict, List, Tuple, Optional


# ── Constants ──────────────────────────────────────────────────────────────────

PREF_COLS = ["actor_pref", "object_pref", "location_pref", "overall_pref", "quality_pref"]

COL_LABELS = {
    "actor_pref":    "Actor preservation",
    "object_pref":   "Object/recipient preservation",
    "location_pref": "Location preservation",
    "overall_pref":  "Overall semantic fidelity",
    "quality_pref":  "Visual quality",
}

# Role weights mirror SRPS weights (for a weighted win-rate headline number)
COL_WEIGHTS = {
    "actor_pref":    0.35,
    "object_pref":   0.25,
    "location_pref": 0.10,
    "overall_pref":  0.25,
    "quality_pref":  0.05,
}

VALID_PREFS = {"a", "tie", "b", ""}


# ── CSV reading ────────────────────────────────────────────────────────────────

def read_eval_csv(path: str) -> List[Dict]:
    """
    Read a filled human_eval CSV.
    Skips # comment lines and blank rows.
    Returns list of row dicts with _scdg_wins / _baseline_wins / _tie resolved.
    """
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        lines = [l for l in f if not l.startswith("#") and l.strip()]
    reader = csv.DictReader(lines)
    for row in reader:
        row = {k.strip(): v.strip() for k, v in row.items()}
        if not row.get("prompt_id"):
            continue
        rows.append(row)
    return rows


def deblind(row: Dict, col: str) -> str:
    """
    Convert an evaluator's 'A'/'Tie'/'B' answer into 'scdg'/'tie'/'baseline'
    using the hidden _assignment column.
    Returns '' if the preference is empty (unanswered).
    """
    pref = row.get(col, "").strip().lower()
    if pref == "" or pref not in ("a", "tie", "b"):
        return ""
    if pref == "tie":
        return "tie"
    assignment = row.get("_assignment", "baseline_is_A").strip()
    # assignment: "baseline_is_A" → A=baseline, B=scdg
    #             "scdg_is_A"     → A=scdg,     B=baseline
    if assignment == "baseline_is_A":
        return "baseline" if pref == "a" else "scdg"
    else:  # scdg_is_A
        return "scdg" if pref == "a" else "baseline"


# ── Per-annotator scoring ──────────────────────────────────────────────────────

def score_annotator(rows: List[Dict], annotator_name: str) -> Dict:
    """
    Compute win/tie/loss counts and win rates for one annotator.
    Returns a dict with per-column and aggregate stats.
    """
    stats = {
        col: {"scdg": 0, "tie": 0, "baseline": 0, "unanswered": 0}
        for col in PREF_COLS
    }
    per_prompt = []

    for row in rows:
        tid = row.get("prompt_id", "?")
        prompt_result = {"prompt_id": tid, "prompt_text": row.get("prompt_text", "")}
        for col in PREF_COLS:
            verdict = deblind(row, col)
            if verdict == "":
                stats[col]["unanswered"] += 1
                prompt_result[col] = "unanswered"
            else:
                stats[col][verdict] += 1
                prompt_result[col] = verdict
        per_prompt.append(prompt_result)

    # Compute win rates per column
    col_win_rates = {}
    for col, counts in stats.items():
        answered = counts["scdg"] + counts["tie"] + counts["baseline"]
        col_win_rates[col] = {
            "scdg_win_rate":     round(counts["scdg"]     / answered, 3) if answered else 0.0,
            "tie_rate":          round(counts["tie"]       / answered, 3) if answered else 0.0,
            "baseline_win_rate": round(counts["baseline"]  / answered, 3) if answered else 0.0,
            "answered":          answered,
            "unanswered":        counts["unanswered"],
            **counts,
        }

    # Weighted headline win rate (using COL_WEIGHTS, excluding quality_pref)
    semantic_cols = [c for c in PREF_COLS if c != "quality_pref"]
    w_scdg = sum(
        COL_WEIGHTS[c] * col_win_rates[c]["scdg_win_rate"]
        for c in semantic_cols
    ) / sum(COL_WEIGHTS[c] for c in semantic_cols)

    return {
        "annotator": annotator_name,
        "n_prompts": len(rows),
        "col_stats": col_win_rates,
        "weighted_scdg_win_rate": round(w_scdg, 3),
        "per_prompt": per_prompt,
    }


# ── Inter-annotator agreement ──────────────────────────────────────────────────

def _to_ordinal(verdict: str) -> int:
    """Map verdict to ordinal: baseline=0, tie=1, scdg=2, unanswered=-1."""
    return {"baseline": 0, "tie": 1, "scdg": 2}.get(verdict, -1)


def cohen_kappa(ann1: List[str], ann2: List[str]) -> float:
    """
    Cohen's kappa for two annotators on the same items.
    Only items where both annotators answered are counted.
    Categories: baseline / tie / scdg
    """
    cats = ["baseline", "tie", "scdg"]
    n = 0
    agree = 0
    count = defaultdict(int)  # (ann1_label, ann2_label) → count
    marginal1 = defaultdict(int)
    marginal2 = defaultdict(int)

    for a, b in zip(ann1, ann2):
        if a == "" or b == "":
            continue
        n += 1
        count[(a, b)] += 1
        marginal1[a] += 1
        marginal2[b] += 1
        if a == b:
            agree += 1

    if n == 0:
        return 0.0

    p_o = agree / n  # observed agreement
    p_e = sum(
        (marginal1[c] / n) * (marginal2[c] / n)
        for c in cats
    )  # expected agreement by chance

    if p_e >= 1.0:
        return 1.0
    return round((p_o - p_e) / (1.0 - p_e), 3)


def fleiss_kappa(ratings: List[List[str]], n_categories: int = 3) -> float:
    """
    Fleiss' kappa for k annotators across N subjects.
    ratings[i][j] = verdict of annotator j for subject i.
    Only subjects where all annotators answered are used.
    Categories: baseline(0), tie(1), scdg(2).
    """
    cats = ["baseline", "tie", "scdg"]
    valid_rows = []
    for row in ratings:
        if any(v == "" for v in row):
            continue
        valid_rows.append(row)

    N = len(valid_rows)
    if N == 0:
        return 0.0
    k = len(valid_rows[0])  # annotators

    # n_ij: matrix N x 3  (subjects x categories)
    n_mat = [[row.count(c) for c in cats] for row in valid_rows]

    # p_j: proportion of all assignments to category j
    total = N * k
    p_j = [sum(n_mat[i][j] for i in range(N)) / total for j in range(3)]

    # P_i: extent of agreement for subject i
    P_i = [
        (sum(n_mat[i][j] ** 2 for j in range(3)) - k) / (k * (k - 1))
        for i in range(N)
    ]

    P_bar  = sum(P_i) / N
    P_e    = sum(p ** 2 for p in p_j)

    if P_e >= 1.0:
        return 1.0
    return round((P_bar - P_e) / (1.0 - P_e), 3)


def kappa_interpretation(kappa: float) -> str:
    if kappa < 0:      return "Poor (less than chance)"
    if kappa < 0.20:   return "Slight"
    if kappa < 0.40:   return "Fair"
    if kappa < 0.60:   return "Moderate"
    if kappa < 0.80:   return "Substantial"
    return "Almost perfect"


def compute_agreement(annotator_results: List[Dict]) -> Dict:
    """
    Compute inter-annotator agreement across all annotators.
    Returns kappa per preference column + overall_pref.
    """
    if len(annotator_results) < 2:
        return {"note": "Need at least 2 annotators for agreement metrics."}

    agreement = {}
    for col in PREF_COLS:
        # Build per-subject verdict lists for each annotator
        # Align by prompt_id
        prompt_ids = [r["prompt_id"] for r in annotator_results[0]["per_prompt"]]
        annotations = []  # list of lists: [ann1_verdicts, ann2_verdicts, ...]
        for ann_result in annotator_results:
            pmap = {r["prompt_id"]: r[col] for r in ann_result["per_prompt"]}
            annotations.append([pmap.get(tid, "") for tid in prompt_ids])

        if len(annotator_results) == 2:
            kappa = cohen_kappa(annotations[0], annotations[1])
            kappa_type = "Cohen's kappa"
        else:
            # Fleiss: transpose to (subjects × annotators)
            ratings_matrix = list(zip(*annotations))
            ratings_matrix = [list(row) for row in ratings_matrix]
            kappa = fleiss_kappa(ratings_matrix)
            kappa_type = "Fleiss' kappa"

        agreement[col] = {
            "kappa": kappa,
            "kappa_type": kappa_type,
            "interpretation": kappa_interpretation(kappa),
        }

    return agreement


# ── Reporting ──────────────────────────────────────────────────────────────────

def print_report(annotator_results: List[Dict], agreement: Dict) -> None:
    W = 72
    print("\n" + "█" * W)
    print("  SCDG-T2V  Human Preference Evaluation Report")
    print(f"  {len(annotator_results)} annotator(s)")
    print("█" * W)

    # ── Per-annotator summary ──────────────────────────────────────
    for res in annotator_results:
        print(f"\n  Annotator: {res['annotator']}  ({res['n_prompts']} prompts)")
        print(f"  {'Role':28s}  {'SCDG wins':>9}  {'Tie':>6}  {'Base wins':>9}  {'Win rate':>8}")
        print("  " + "─" * 64)
        for col in PREF_COLS:
            st = res["col_stats"][col]
            answered = st["answered"]
            label = COL_LABELS[col]
            scdg_pct = f"{st['scdg_win_rate']*100:.0f}%"
            base_pct = f"{st['baseline_win_rate']*100:.0f}%"
            tie_pct  = f"{st['tie_rate']*100:.0f}%"
            print(f"  {label:28s}  {st['scdg']:>3} ({scdg_pct:>4})  "
                  f"{st['tie']:>3}({tie_pct:>4})  "
                  f"{st['baseline']:>3} ({base_pct:>4})  "
                  f"{answered:>3} ans")
        print(f"\n  Weighted semantic win rate (SCDG): "
              f"{res['weighted_scdg_win_rate']*100:.1f}%")

    # ── Average across annotators ──────────────────────────────────
    if len(annotator_results) > 1:
        print("\n  " + "─" * 64)
        print("  AVERAGE ACROSS ALL ANNOTATORS")
        for col in PREF_COLS:
            avg_scdg = sum(
                r["col_stats"][col]["scdg_win_rate"] for r in annotator_results
            ) / len(annotator_results)
            avg_base = sum(
                r["col_stats"][col]["baseline_win_rate"] for r in annotator_results
            ) / len(annotator_results)
            avg_tie  = sum(
                r["col_stats"][col]["tie_rate"] for r in annotator_results
            ) / len(annotator_results)
            label = COL_LABELS[col]
            print(f"  {label:28s}  SCDG {avg_scdg*100:.0f}%  "
                  f"Tie {avg_tie*100:.0f}%  Base {avg_base*100:.0f}%")

        avg_w = sum(r["weighted_scdg_win_rate"] for r in annotator_results) / len(annotator_results)
        print(f"\n  Avg weighted semantic win rate (SCDG): {avg_w*100:.1f}%")

    # ── Inter-annotator agreement ──────────────────────────────────
    if "note" in agreement:
        print(f"\n  Agreement: {agreement['note']}")
    else:
        print("\n  INTER-ANNOTATOR AGREEMENT")
        print(f"  {'Role':28s}  {'Kappa':>7}  {'Type':>15}  Interpretation")
        print("  " + "─" * 64)
        for col in PREF_COLS:
            a = agreement[col]
            label = COL_LABELS[col]
            print(f"  {label:28s}  {a['kappa']:>7.3f}  "
                  f"{a['kappa_type']:>15}  {a['interpretation']}")

        # Overall kappa (overall_pref column)
        if "overall_pref" in agreement:
            oa = agreement["overall_pref"]
            print(f"\n  Overall preference kappa: {oa['kappa']:.3f} "
                  f"({oa['interpretation']})")

    print("\n" + "█" * W + "\n")


def export_json(
    annotator_results: List[Dict],
    agreement: Dict,
    path: str,
) -> None:
    data = {
        "n_annotators": len(annotator_results),
        "annotators": annotator_results,
        "inter_annotator_agreement": agreement,
        "summary": {
            col: {
                "avg_scdg_win_rate": round(
                    sum(r["col_stats"][col]["scdg_win_rate"]
                        for r in annotator_results) / len(annotator_results), 3
                ),
                "avg_tie_rate": round(
                    sum(r["col_stats"][col]["tie_rate"]
                        for r in annotator_results) / len(annotator_results), 3
                ),
                "avg_baseline_win_rate": round(
                    sum(r["col_stats"][col]["baseline_win_rate"]
                        for r in annotator_results) / len(annotator_results), 3
                ),
            }
            for col in PREF_COLS
        } if annotator_results else {},
    }
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"[human_eval] Results saved → {path}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Score human preference evaluation CSVs for SCDG-T2V"
    )
    parser.add_argument(
        "csv_files", nargs="+",
        help="One or more filled human_eval_<name>.csv files"
    )
    parser.add_argument(
        "--export", default="output/human_eval_results.json",
        help="Path to export JSON results (default: output/human_eval_results.json)"
    )
    args = parser.parse_args()

    annotator_results = []
    for path in args.csv_files:
        if not os.path.isfile(path):
            print(f"  [WARN] File not found, skipping: {path}")
            continue
        rows = read_eval_csv(path)
        if not rows:
            print(f"  [WARN] No data rows found in: {path}")
            continue
        name = os.path.splitext(os.path.basename(path))[0]
        # Strip "human_eval_" prefix for a cleaner name
        name = name.replace("human_eval_", "").replace("_", " ").strip() or name
        result = score_annotator(rows, name)
        annotator_results.append(result)
        print(f"  [OK] Scored: {path}  ({len(rows)} prompts)")

    if not annotator_results:
        print("\n  [ERROR] No valid CSV files found. Nothing to score.\n")
        sys.exit(1)

    agreement = compute_agreement(annotator_results)
    print_report(annotator_results, agreement)
    export_json(annotator_results, agreement, args.export)


if __name__ == "__main__":
    main()
