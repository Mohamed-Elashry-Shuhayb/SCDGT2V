"""
EXP 2: Score Aggregation Tool
=============================

After you've manually scored all videos, use this tool to:
1. Import your scores from CSV
2. Aggregate by model, tier, category
3. Generate statistical summaries
4. Visualize win rates and role preservation

Usage:
  1. Score all 72 videos (24 per model, 2 variants per case)
  2. Create CSV file: exp2_outputs/scores.csv
  3. Run: python exp2_score_aggregator.py
  4. Get: Comprehensive results report
"""

import json
import csv
from pathlib import Path
from typing import Dict, List
from dataclasses import dataclass
from collections import defaultdict

@dataclass
class VideoScore:
    """Score for a single video pair."""
    case_id: str
    tier: str
    category: str
    model: str
    baseline_role_clarity: float  # 1-5
    baseline_role_order: float    # 1-5
    scdg_role_clarity: float      # 1-5
    scdg_role_order: float        # 1-5
    winner: str                   # "baseline", "scdg", "tie"
    notes: str = ""


class ScoreAggregator:
    """Aggregates manual scores across all video pairs."""

    def __init__(self, scores_file: str = "exp2_outputs/scores.csv"):
        self.scores_file = Path(scores_file)
        self.scores: List[VideoScore] = []
        self.results = {}

    def load_scores(self) -> bool:
        """Load scores from CSV file."""
        if not self.scores_file.exists():
            print(f"❌ Score file not found: {self.scores_file}")
            print("\nCreate CSV with headers:")
            print("case_id,tier,category,model,baseline_role_clarity,baseline_role_order,scdg_role_clarity,scdg_role_order,winner,notes")
            return False

        try:
            with open(self.scores_file, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    score = VideoScore(
                        case_id=row['case_id'],
                        tier=row['tier'],
                        category=row['category'],
                        model=row['model'],
                        baseline_role_clarity=float(row['baseline_role_clarity']),
                        baseline_role_order=float(row['baseline_role_order']),
                        scdg_role_clarity=float(row['scdg_role_clarity']),
                        scdg_role_order=float(row['scdg_role_order']),
                        winner=row['winner'],
                        notes=row.get('notes', '')
                    )
                    self.scores.append(score)

            print(f"✅ Loaded {len(self.scores)} scores from {self.scores_file}")
            return True

        except Exception as e:
            print(f"❌ Failed to load scores: {str(e)}")
            return False

    def aggregate_by_model(self) -> Dict:
        """Aggregate scores by model."""
        by_model = defaultdict(lambda: {
            'total': 0,
            'scdg_wins': 0,
            'baseline_wins': 0,
            'ties': 0,
            'avg_baseline_clarity': 0.0,
            'avg_baseline_order': 0.0,
            'avg_scdg_clarity': 0.0,
            'avg_scdg_order': 0.0,
        })

        for score in self.scores:
            model = score.model
            by_model[model]['total'] += 1
            by_model[model]['avg_baseline_clarity'] += score.baseline_role_clarity
            by_model[model]['avg_baseline_order'] += score.baseline_role_order
            by_model[model]['avg_scdg_clarity'] += score.scdg_role_clarity
            by_model[model]['avg_scdg_order'] += score.scdg_role_order

            if score.winner == 'scdg':
                by_model[model]['scdg_wins'] += 1
            elif score.winner == 'baseline':
                by_model[model]['baseline_wins'] += 1
            else:
                by_model[model]['ties'] += 1

        # Calculate averages
        for model in by_model:
            total = by_model[model]['total']
            if total > 0:
                by_model[model]['avg_baseline_clarity'] /= total
                by_model[model]['avg_baseline_order'] /= total
                by_model[model]['avg_scdg_clarity'] /= total
                by_model[model]['avg_scdg_order'] /= total
                by_model[model]['scdg_win_rate'] = by_model[model]['scdg_wins'] / total
                by_model[model]['baseline_win_rate'] = by_model[model]['baseline_wins'] / total
                by_model[model]['tie_rate'] = by_model[model]['ties'] / total

        return dict(by_model)

    def aggregate_by_tier(self) -> Dict:
        """Aggregate scores by difficulty tier."""
        by_tier = defaultdict(lambda: {
            'total': 0,
            'scdg_wins': 0,
            'baseline_wins': 0,
            'ties': 0,
            'avg_clarity_gain': 0.0,  # SCDG clarity - baseline clarity
            'avg_order_gain': 0.0,
        })

        for score in self.scores:
            tier = score.tier
            by_tier[tier]['total'] += 1
            clarity_gain = score.scdg_role_clarity - score.baseline_role_clarity
            order_gain = score.scdg_role_order - score.baseline_role_order
            by_tier[tier]['avg_clarity_gain'] += clarity_gain
            by_tier[tier]['avg_order_gain'] += order_gain

            if score.winner == 'scdg':
                by_tier[tier]['scdg_wins'] += 1
            elif score.winner == 'baseline':
                by_tier[tier]['baseline_wins'] += 1
            else:
                by_tier[tier]['ties'] += 1

        # Calculate averages
        for tier in by_tier:
            total = by_tier[tier]['total']
            if total > 0:
                by_tier[tier]['avg_clarity_gain'] /= total
                by_tier[tier]['avg_order_gain'] /= total
                by_tier[tier]['scdg_win_rate'] = by_tier[tier]['scdg_wins'] / total

        return dict(by_tier)

    def aggregate_by_category(self) -> Dict:
        """Aggregate scores by semantic category."""
        by_category = defaultdict(lambda: {
            'total': 0,
            'scdg_wins': 0,
            'baseline_wins': 0,
            'avg_clarity_gain': 0.0,
        })

        for score in self.scores:
            category = score.category
            by_category[category]['total'] += 1
            clarity_gain = score.scdg_role_clarity - score.baseline_role_clarity
            by_category[category]['avg_clarity_gain'] += clarity_gain

            if score.winner == 'scdg':
                by_category[category]['scdg_wins'] += 1
            elif score.winner == 'baseline':
                by_category[category]['baseline_wins'] += 1

        # Calculate averages
        for category in by_category:
            total = by_category[category]['total']
            if total > 0:
                by_category[category]['avg_clarity_gain'] /= total
                by_category[category]['scdg_win_rate'] = by_category[category]['scdg_wins'] / total

        return dict(by_category)

    def generate_report(self):
        """Generate comprehensive results report."""
        if not self.load_scores():
            return False

        by_model = self.aggregate_by_model()
        by_tier = self.aggregate_by_tier()
        by_category = self.aggregate_by_category()

        # Overall stats
        total_scores = len(self.scores)
        total_scdg_wins = sum(1 for s in self.scores if s.winner == 'scdg')
        total_baseline_wins = sum(1 for s in self.scores if s.winner == 'baseline')
        total_ties = sum(1 for s in self.scores if s.winner == 'tie')

        # Print report
        print("\n" + "="*100)
        print("  EXP 2: SCORE AGGREGATION REPORT")
        print("="*100)

        print(f"\n📊 OVERALL RESULTS")
        print(f"  Total pairs scored: {total_scores}")
        print(f"  SCDG wins: {total_scdg_wins} ({total_scdg_wins/total_scores*100:.1f}%)")
        print(f"  Baseline wins: {total_baseline_wins} ({total_baseline_wins/total_scores*100:.1f}%)")
        print(f"  Ties: {total_ties} ({total_ties/total_scores*100:.1f}%)")

        print(f"\n🏆 BY MODEL")
        for model, stats in sorted(by_model.items()):
            print(f"\n  {model}:")
            print(f"    SCDG wins: {stats['scdg_wins']}/{stats['total']} ({stats['scdg_win_rate']*100:.1f}%)")
            print(f"    Avg baseline clarity: {stats['avg_baseline_clarity']:.2f}/5")
            print(f"    Avg SCDG clarity: {stats['avg_scdg_clarity']:.2f}/5")
            print(f"    Clarity gain: +{stats['avg_scdg_clarity'] - stats['avg_baseline_clarity']:.2f}")
            print(f"    Avg baseline order: {stats['avg_baseline_order']:.2f}/5")
            print(f"    Avg SCDG order: {stats['avg_scdg_order']:.2f}/5")

        print(f"\n🎯 BY TIER (Difficulty)")
        for tier in sorted(by_tier.keys()):
            stats = by_tier[tier]
            tier_name = {
                'A': 'Role-Binding',
                'B': 'Multi-Event',
                'C': 'Instrumental',
                'D': 'Attribute Binding',
                'E': 'Negation'
            }.get(tier, tier)
            print(f"\n  Tier {tier} ({tier_name}):")
            print(f"    SCDG wins: {stats['scdg_wins']}/{stats['total']} ({stats['scdg_win_rate']*100:.1f}%)")
            print(f"    Clarity gain: +{stats['avg_clarity_gain']:.2f}")
            print(f"    Order gain: +{stats['avg_order_gain']:.2f}")

        print(f"\n📁 BY CATEGORY")
        for category, stats in sorted(by_category.items()):
            print(f"\n  {category}:")
            print(f"    SCDG wins: {stats['scdg_wins']}/{stats['total']} ({stats['scdg_win_rate']*100:.1f}%)")
            print(f"    Avg clarity gain: +{stats['avg_clarity_gain']:.2f}")

        # Save detailed report
        report = {
            "exp_id": "EXP2_SCORE_AGGREGATION",
            "timestamp": str(Path(self.scores_file).stat().st_mtime),
            "overall": {
                "total_pairs": total_scores,
                "scdg_wins": total_scdg_wins,
                "scdg_win_rate": total_scdg_wins / total_scores if total_scores > 0 else 0,
                "baseline_wins": total_baseline_wins,
                "ties": total_ties,
            },
            "by_model": {k: {kk: float(vv) if isinstance(vv, (int, float)) else vv
                             for kk, vv in v.items()}
                        for k, v in by_model.items()},
            "by_tier": {k: {kk: float(vv) if isinstance(vv, (int, float)) else vv
                            for kk, vv in v.items()}
                       for k, v in by_tier.items()},
            "by_category": {k: {kk: float(vv) if isinstance(vv, (int, float)) else vv
                                for kk, vv in v.items()}
                           for k, v in by_category.items()},
        }

        report_file = Path("exp2_outputs/aggregated_results.json")
        report_file.parent.mkdir(parents=True, exist_ok=True)
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"\n✅ Detailed report saved → {report_file}")
        print("="*100 + "\n")

        return True


def create_template_csv():
    """Create a template CSV for manual scoring."""
    template_path = Path("exp2_outputs/scores_template.csv")
    template_path.parent.mkdir(parents=True, exist_ok=True)

    # Sample rows for a few cases
    sample_data = [
        ("A01", "A", "role-binding", "LTX-Video", "", "", "", "", "", ""),
        ("A01", "A", "role-binding", "HunyuanVideo", "", "", "", "", "", ""),
        ("A01", "A", "role-binding", "CogVideoX_5B", "", "", "", "", "", ""),
        ("A02", "A", "role-binding", "LTX-Video", "", "", "", "", "", ""),
        # ... continue for all 72 cases
    ]

    with open(template_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "case_id", "tier", "category", "model",
            "baseline_role_clarity", "baseline_role_order",
            "scdg_role_clarity", "scdg_role_order",
            "winner", "notes"
        ])
        for row in sample_data:
            writer.writerow(row)

    print(f"✅ Template CSV created → {template_path}")
    print("\nInstructions:")
    print("1. Copy and complete exp2_outputs/scores_template.csv")
    print("2. For each video pair:")
    print("   - baseline_role_clarity: 1-5 (how clear are roles in baseline?)")
    print("   - baseline_role_order: 1-5 (correct temporal/spatial order?)")
    print("   - scdg_role_clarity: 1-5 (how clear are roles in SCDG version?)")
    print("   - scdg_role_order: 1-5 (correct order in SCDG?)")
    print("   - winner: 'baseline', 'scdg', or 'tie'")
    print("   - notes: optional (e.g., 'Better pass visualization')")
    print("3. Save as exp2_outputs/scores.csv")
    print("4. Run: python exp2_score_aggregator.py")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--template":
        create_template_csv()
    else:
        aggregator = ScoreAggregator()
        aggregator.generate_report()
