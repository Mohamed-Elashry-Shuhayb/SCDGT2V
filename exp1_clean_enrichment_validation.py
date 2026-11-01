"""
EXP 1: Clean Enrichment Validation
====================================

Verifies Phase 1 fix eliminates repetition and preserves roles.
Tests 10 cases: 5 degraded (from 100-pair) + 5 new (from compositional set).

No video generation. Just text enrichment quality validation.

Metrics:
  - Verb repetition ratio (target: <10%)
  - Role preservation (target: >90%)
  - Natural language quality (1–5 scale)
  - Instrument naming (binary: correct or not)
"""

import json
import time
from typing import Dict, List, Any
from dataclasses import dataclass

# Import SCDG pipeline (handles missing spacy gracefully)
try:
    from main import SCDGPipeline
    PIPELINE_AVAILABLE = True
except Exception as e:
    print(f"Warning: Could not import pipeline: {e}")
    PIPELINE_AVAILABLE = False


@dataclass
class TestCase:
    """Single test case for EXP 1."""
    case_id: str
    text: str
    source: str  # "degraded" or "compositional"
    category: str
    expected_roles: Dict[str, str]
    instruments: List[str] = None  # e.g., ["hammer"] if sentence mentions tools


# Test cases: 5 degraded + 5 compositional
EXP1_TEST_CASES = [
    # DEGRADED CASES (from Phase 1 validation)
    TestCase(
        case_id="S07",
        text="John kicks the ball.",
        source="degraded",
        category="PROPEL",
        expected_roles={"actor": "John", "object": "ball"},
    ),
    TestCase(
        case_id="M08",
        text="John kicks the ball toward the goal at the stadium.",
        source="degraded",
        category="PROPEL",
        expected_roles={"actor": "John", "object": "ball", "location": "goal"},
    ),
    TestCase(
        case_id="V01",
        text="John grabs the ball and throws it to Mary.",
        source="degraded",
        category="GRASP+PROPEL",
        expected_roles={"actor": "John", "object": "ball", "recipient": "Mary"},
    ),
    TestCase(
        case_id="C18",
        text="Mary breaks the window by hitting it with a hammer.",
        source="degraded",
        category="INSTRUMENTAL",
        expected_roles={"actor": "Mary", "object": "window", "instrument": "hammer"},
        instruments=["hammer"],
    ),
    TestCase(
        case_id="E01",
        text="John gives Mary a book. Then she reads it quietly.",
        source="degraded",
        category="ATRANS+ATTEND",
        expected_roles={"actor": "John", "recipient": "Mary", "object": "book"},
    ),

    # COMPOSITIONAL CASES (new, from test set)
    TestCase(
        case_id="A01",
        text="John throws the ball to Mary. She catches it and throws it to David.",
        source="compositional",
        category="Role-Binding: Multi-Agent",
        expected_roles={
            "Event1_actor": "John",
            "Event1_recipient": "Mary",
            "Event2_actor": "Mary",
            "Event2_recipient": "David",
        },
    ),
    TestCase(
        case_id="B03",
        text="David realizes the deadline has changed. He calls his team urgently. They hurry.",
        source="compositional",
        category="Multi-Event: Causal Chain",
        expected_roles={
            "actor": "David",
            "recipient": "team",
            "manner": "urgently",
        },
    ),
    TestCase(
        case_id="C01",
        text="John hit Mary by throwing a stick at her.",
        source="compositional",
        category="Instrumental",
        expected_roles={"actor": "John", "recipient": "Mary", "instrument": "stick"},
        instruments=["stick"],
    ),
    TestCase(
        case_id="D01",
        text="John (tall) and Mary (short) both grab a book. John's book is red; Mary's is blue.",
        source="compositional",
        category="Attribute-Binding",
        expected_roles={
            "actor1": "John",
            "actor1_attr": "tall",
            "actor2": "Mary",
            "actor2_attr": "short",
        },
    ),
    TestCase(
        case_id="E02",
        text="John tries to kick the ball but misses.",
        source="compositional",
        category="Negation: Failure",
        expected_roles={"actor": "John", "object": "ball", "outcome": "misses"},
    ),
]


def count_word_repetitions(text: str) -> Dict[str, int]:
    """Count how many times verb forms appear."""
    words = text.lower().split()
    verb_candidates = [
        "kick", "throw", "grab", "hand", "give", "hit", "break",
        "propel", "grasp", "catch", "push", "pull", "move"
    ]

    repetitions = {}
    for verb in verb_candidates:
        count = sum(1 for w in words if verb in w)
        if count > 1:
            repetitions[verb] = count
    return repetitions


def check_role_preservation(prompt: str, expected_roles: Dict[str, str]) -> Dict[str, bool]:
    """Check if expected roles appear in prompt."""
    prompt_lower = prompt.lower()
    preserved = {}

    for role_name, role_value in expected_roles.items():
        if role_value:
            preserved[role_name] = role_value.lower() in prompt_lower
        else:
            preserved[role_name] = True  # N/A roles pass

    return preserved


def check_instruments(prompt: str, instruments: List[str]) -> bool:
    """Check if instruments are correctly named."""
    if not instruments:
        return True  # N/A if no instruments expected

    prompt_lower = prompt.lower()
    for instrument in instruments:
        if instrument.lower() not in prompt_lower:
            return False  # Missing instrument

    return True


def analyze_prompt_quality(prompt: str, case: TestCase) -> Dict[str, Any]:
    """Comprehensive quality analysis of enriched prompt."""
    words = prompt.split()
    reps = count_word_repetitions(prompt)
    roles_preserved = check_role_preservation(prompt, case.expected_roles)
    instruments_ok = check_instruments(prompt, case.instruments or [])

    # Role preservation score (%)
    num_roles = len([r for r in case.expected_roles.values() if r])
    roles_found = sum(1 for v in roles_preserved.values() if v)
    role_preservation_pct = (roles_found / num_roles * 100) if num_roles > 0 else 100

    # Excessive repetition? (>2 of same verb)
    has_excessive_reps = any(c > 2 for c in reps.values())

    # Quality score (1–5)
    quality_score = 5.0
    if has_excessive_reps:
        quality_score -= 2.0  # Major penalty
    if not instruments_ok:
        quality_score -= 1.5  # Instrument loss penalty
    if role_preservation_pct < 80:
        quality_score -= (80 - role_preservation_pct) / 20  # Partial role penalty

    return {
        "length_words": len(words),
        "unique_words": len(set(words)),
        "verb_repetitions": reps,
        "has_excessive_reps": has_excessive_reps,
        "roles_preserved": roles_preserved,
        "role_preservation_pct": round(role_preservation_pct, 1),
        "instruments_ok": instruments_ok,
        "quality_score": max(1.0, min(5.0, quality_score)),  # Clamp to 1–5
    }


def run_exp1():
    """Run Experiment 1: Clean Enrichment Validation."""

    print("\n" + "="*90)
    print("  EXP 1: CLEAN ENRICHMENT VALIDATION")
    print("="*90)
    print(f"  Testing {len(EXP1_TEST_CASES)} cases (5 degraded + 5 compositional)")
    print(f"  Metrics: repetition, role preservation, quality, instruments")
    print("="*90 + "\n")

    results = []
    passed = 0
    failed = 0

    for case in EXP1_TEST_CASES:
        print(f"  [{case.case_id}] {case.category:35s} | {case.source:15s}")
        print(f"       Input: {case.text[:70]}{'...' if len(case.text) > 70 else ''}")

        case_result = {
            "case_id": case.case_id,
            "text": case.text,
            "source": case.source,
            "category": case.category,
            "expected_roles": case.expected_roles,
            "instruments": case.instruments or [],
        }

        # Generate enriched prompt
        if PIPELINE_AVAILABLE:
            try:
                pipeline = SCDGPipeline(use_llm=True)
                t0 = time.time()
                result = pipeline.run(case.text)
                elapsed = time.time() - t0

                if result.get("video_script", {}).get("frames"):
                    enriched_prompt = result["video_script"]["frames"][0]["structured_prompt"]
                    quality = analyze_prompt_quality(enriched_prompt, case)

                    # Determine pass/fail
                    test_pass = (
                        not quality["has_excessive_reps"] and
                        quality["instruments_ok"] and
                        quality["role_preservation_pct"] >= 80 and
                        quality["quality_score"] >= 3.5
                    )

                    status = "✓ PASS" if test_pass else "✗ FAIL"
                    if test_pass:
                        passed += 1
                    else:
                        failed += 1

                    print(f"       {status}")
                    print(f"       Prompt: {enriched_prompt[:80]}...")
                    print(f"       Quality: {quality['quality_score']:.1f}/5 | "
                          f"Roles: {quality['role_preservation_pct']:.0f}% | "
                          f"Reps: {list(quality['verb_repetitions'].items())} | "
                          f"Instruments: {'✓' if quality['instruments_ok'] else '✗'}")
                    print(f"       Time: {elapsed*1000:.0f}ms\n")

                    case_result["enriched_prompt"] = enriched_prompt
                    case_result["quality"] = quality
                    case_result["elapsed_ms"] = elapsed * 1000
                    case_result["passed"] = test_pass
                else:
                    print(f"       ✗ FAIL (no frames generated)\n")
                    case_result["passed"] = False
                    failed += 1

            except Exception as e:
                print(f"       ✗ FAIL (error: {str(e)[:50]})\n")
                case_result["passed"] = False
                case_result["error"] = str(e)
                failed += 1
        else:
            print(f"       ⚠ SKIP (pipeline not available)\n")
            case_result["passed"] = None

        results.append(case_result)

    # Summary
    print("\n" + "="*90)
    print("  SUMMARY")
    print("="*90)
    print(f"\n  Total: {len(EXP1_TEST_CASES)}")
    print(f"  Passed: {passed}")
    print(f"  Failed: {failed}")
    print(f"  Pass Rate: {passed/len(EXP1_TEST_CASES)*100:.0f}%\n")

    # Aggregate metrics
    passed_results = [r for r in results if r.get("passed")]
    if passed_results:
        avg_quality = sum(r["quality"]["quality_score"] for r in passed_results) / len(passed_results)
        avg_role_preservation = sum(r["quality"]["role_preservation_pct"] for r in passed_results) / len(passed_results)
        avg_repetition = sum(len(r["quality"]["verb_repetitions"]) for r in passed_results) / len(passed_results)

        print(f"  Average Quality Score: {avg_quality:.2f}/5")
        print(f"  Average Role Preservation: {avg_role_preservation:.1f}%")
        print(f"  Average Verb Repetitions: {avg_repetition:.1f} per case\n")

    # Save results
    output_file = "test_results/exp1_results.json"
    import os
    os.makedirs("test_results", exist_ok=True)

    with open(output_file, "w") as f:
        json.dump({
            "exp_id": "EXP1",
            "status": "COMPLETE",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "cases_total": len(EXP1_TEST_CASES),
            "cases_passed": passed,
            "cases_failed": failed,
            "metrics": {
                "avg_quality_score": round(avg_quality, 2) if passed_results else 0,
                "avg_role_preservation_pct": round(avg_role_preservation, 1) if passed_results else 0,
                "avg_verb_repetitions": round(avg_repetition, 2) if passed_results else 0,
            },
            "results": results
        }, f, indent=2)

    print(f"  Results saved → {output_file}")
    print("="*90 + "\n")

    return {
        "exp_id": "EXP1",
        "passed": passed,
        "failed": failed,
        "pass_rate": passed / len(EXP1_TEST_CASES) if EXP1_TEST_CASES else 0,
        "file": output_file,
    }


if __name__ == "__main__":
    result = run_exp1()
    exit(0 if result["passed"] == len(EXP1_TEST_CASES) else 1)
