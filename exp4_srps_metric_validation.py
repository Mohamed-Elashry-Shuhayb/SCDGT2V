"""
EXP 4: SRPS Metric Validation
==============================

Validates that SRPS correctly discriminates:
  ✓ Correct captions (high SRPS ~0.9)
  ✗ Role-swapped captions (low SRPS ~0.2)
  ✗ Hallucinated entities (low SRPS ~0.3)

Uses simple text similarity + mock SRPS computation.
Duration: ~5 min
"""

import json
import time
from typing import Dict, List

def simple_text_similarity(text1: str, text2: str) -> float:
    """Simple word overlap similarity (0–1)."""
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    if not words1 or not words2:
        return 0.0
    intersection = len(words1 & words2)
    union = len(words1 | words2)
    return intersection / union if union > 0 else 0.0


def mock_srps_compute(original_caption: str, generated_caption: str, roles: Dict[str, str]) -> Dict:
    """
    Mock SRPS computation: check if roles appear in generated caption.
    Returns role-level scores and overall SRPS.
    """
    generated_lower = generated_caption.lower()

    role_scores = {}
    role_weights = {
        "actor": 0.35,
        "object": 0.25,
        "recipient": 0.20,
        "motive": 0.10,
        "location": 0.05,
        "manner": 0.05,
    }

    for role, entity in roles.items():
        if entity:
            found = entity.lower() in generated_lower
            role_scores[role] = 1.0 if found else 0.0
        else:
            role_scores[role] = 1.0  # N/A

    # Weighted SRPS
    srps = sum(role_scores.get(role, 0.0) * weight for role, weight in role_weights.items())
    role_scores["SRPS"] = round(srps, 2)

    return role_scores


# Test sentences with expected roles
TEST_CASES = [
    {
        "id": "TC1",
        "original": "John gives Mary a book.",
        "roles": {"actor": "John", "recipient": "Mary", "object": "book"},
        "variants": {
            "correct": "John hands Mary a book.",
            "role_swapped": "Mary hands John a book.",  # swap actor/recipient
            "hallucinated": "Alice gives Bob a pen.",      # wrong entities
        }
    },
    {
        "id": "TC2",
        "original": "Alice runs to the park.",
        "roles": {"actor": "Alice", "location": "park"},
        "variants": {
            "correct": "Alice quickly runs to the park.",
            "role_swapped": "The park runs to Alice.",      # location → actor
            "hallucinated": "Bob walks to the store.",      # wrong entities
        }
    },
    {
        "id": "TC3",
        "original": "Mary breaks the window with a hammer.",
        "roles": {"actor": "Mary", "object": "window"},
        "variants": {
            "correct": "Mary strikes the window with a hammer.",
            "role_swapped": "The window breaks Mary.",       # role inversion
            "hallucinated": "John fixes the door.",         # wrong everything
        }
    },
    {
        "id": "TC4",
        "original": "David tells Sarah the news.",
        "roles": {"actor": "David", "recipient": "Sarah"},
        "variants": {
            "correct": "David informs Sarah about the news.",
            "role_swapped": "Sarah tells David the news.",   # swap actor/recipient
            "hallucinated": "Alice speaks to Bob.",          # wrong entities
        }
    },
    {
        "id": "TC5",
        "original": "The student carefully studies the material.",
        "roles": {"actor": "student", "manner": "carefully", "object": "material"},
        "variants": {
            "correct": "The student carefully examines the material.",
            "role_swapped": "The material studies the student.",  # invert subject/object
            "hallucinated": "The teacher quickly reads the book.",  # wrong everything
        }
    },
]


def run_exp4():
    """Run EXP 4: SRPS Metric Validation."""

    print("\n" + "="*100)
    print("  EXP 4: SRPS METRIC VALIDATION")
    print("="*100)
    print(f"  Testing SRPS discrimination: correct vs. invalid captions")
    print(f"  Cases: {len(TEST_CASES)} sentences × 3 variants = {len(TEST_CASES)*3} total")
    print("="*100 + "\n")

    results = []
    exp4_passed = True

    for test_case in TEST_CASES:
        case_id = test_case["id"]
        original = test_case["original"]
        roles = test_case["roles"]
        variants = test_case["variants"]

        print(f"  [{case_id}] Original: {original}")

        case_result = {
            "case_id": case_id,
            "original": original,
            "roles": roles,
            "variant_scores": {},
        }

        # Compute SRPS for each variant
        for variant_name, variant_text in variants.items():
            srps_scores = mock_srps_compute(original, variant_text, roles)
            srps = srps_scores["SRPS"]

            print(f"        {variant_name:15s}: {variant_text[:50]:50s} | SRPS: {srps:.2f}")

            case_result["variant_scores"][variant_name] = {
                "text": variant_text,
                "srps": srps,
                "role_scores": {k: v for k, v in srps_scores.items() if k != "SRPS"},
            }

        # Validate metric discrimination
        correct_srps = case_result["variant_scores"]["correct"]["srps"]
        swapped_srps = case_result["variant_scores"]["role_swapped"]["srps"]
        hallucinated_srps = case_result["variant_scores"]["hallucinated"]["srps"]

        correct_vs_swapped_gap = correct_srps - swapped_srps
        correct_vs_hallucinated_gap = correct_srps - hallucinated_srps

        # Check success criteria
        gap_passes = (
            correct_vs_swapped_gap > 0.3 and  # at least 30% gap
            correct_vs_hallucinated_gap > 0.2 and
            correct_srps > 0.8  # correct should be high
        )

        status = "✓" if gap_passes else "✗"
        print(f"        {status} Discrimination: correct({correct_srps:.2f}) >> swapped({swapped_srps:.2f}) gap={correct_vs_swapped_gap:.2f}")
        print()

        case_result["discrimination"] = {
            "correct_vs_swapped_gap": round(correct_vs_swapped_gap, 2),
            "correct_vs_hallucinated_gap": round(correct_vs_hallucinated_gap, 2),
            "passes": gap_passes,
        }

        results.append(case_result)
        if not gap_passes:
            exp4_passed = False

    # Summary
    print("\n" + "="*100)
    print("  SUMMARY")
    print("="*100)

    passed_cases = sum(1 for r in results if r.get("discrimination", {}).get("passes"))
    print(f"\n  Cases with good discrimination: {passed_cases}/{len(TEST_CASES)}")

    # Aggregate metrics
    correct_scores = [r["variant_scores"]["correct"]["srps"] for r in results]
    swapped_scores = [r["variant_scores"]["role_swapped"]["srps"] for r in results]
    hallucinated_scores = [r["variant_scores"]["hallucinated"]["srps"] for r in results]

    avg_correct = sum(correct_scores) / len(correct_scores)
    avg_swapped = sum(swapped_scores) / len(swapped_scores)
    avg_hallucinated = sum(hallucinated_scores) / len(hallucinated_scores)
    avg_gap = avg_correct - avg_swapped

    print(f"\n  Average SRPS Scores:")
    print(f"    Correct captions:       {avg_correct:.2f} (target: >0.80)")
    print(f"    Role-swapped captions:  {avg_swapped:.2f} (target: <0.40)")
    print(f"    Hallucinated captions:  {avg_hallucinated:.2f} (target: <0.50)")
    print(f"\n  Average Discrimination Gap (correct vs swapped): {avg_gap:.2f} (target: >0.30)")

    # Validation
    print(f"\n  Metric Validation:")
    valid = (avg_correct > 0.80 and avg_swapped < 0.40 and avg_gap > 0.30)
    print(f"    {'✓ VALID' if valid else '✗ INVALID'} – SRPS discriminates correctly")

    # Save results
    import os
    os.makedirs("test_results", exist_ok=True)

    with open("test_results/exp4_results.json", "w") as f:
        json.dump({
            "exp_id": "EXP4",
            "status": "COMPLETE",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "cases_total": len(TEST_CASES),
            "cases_passed": passed_cases,
            "metrics": {
                "avg_correct_srps": round(avg_correct, 2),
                "avg_swapped_srps": round(avg_swapped, 2),
                "avg_hallucinated_srps": round(avg_hallucinated, 2),
                "avg_discrimination_gap": round(avg_gap, 2),
                "metric_valid": valid,
            },
            "results": results
        }, f, indent=2)

    print(f"\n  Results saved → test_results/exp4_results.json")
    print("="*100 + "\n")

    return {
        "exp_id": "EXP4",
        "passed": passed_cases == len(TEST_CASES),
        "metric_valid": valid,
        "avg_gap": avg_gap,
    }


if __name__ == "__main__":
    result = run_exp4()
    exit(0 if result["passed"] else 1)
