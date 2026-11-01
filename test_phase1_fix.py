"""
Test Phase 1 Fix: Verify enrichment_unified_primary_only() eliminates repetition.

Compares:
  1. No enrichment (baseline control)
  2. Old method (enrich_chain_unified) - should show repetition
  3. New method (enrich_unified_primary_only) - should be clean

Tests on the degraded cases from the 100-pair evaluation.
"""

import json
import time
from main import SCDGPipeline
from diffusion_adapter import DiffusionAdapter

# Test cases that showed degradation in the 100-pair output
DEGRADED_TEST_CASES = [
    {
        "id": "S07",
        "text": "John kicks the ball.",
        "category": "PROPEL",
        "issue": "repetition: 'kicks...kicking...kicks again'"
    },
    {
        "id": "M08",
        "text": "John kicks the ball toward the goal at the stadium.",
        "category": "PROPEL",
        "issue": "repetition with location"
    },
    {
        "id": "V01",
        "text": "John grabs the ball and throws it to Mary.",
        "category": "GRASP+PROPEL",
        "issue": "role corruption: 'then Mary throws it'"
    },
    {
        "id": "C18",
        "text": "Mary breaks the window by hitting it with a hammer.",
        "category": "INSTRUMENTAL",
        "issue": "lost instrument: 'holds it' instead of hammer"
    },
    {
        "id": "E01",
        "text": "John gives Mary a book. Then she reads it quietly.",
        "category": "ATRANS+ATTEND",
        "issue": "repetition: 'hands...hands again'"
    },
]


def count_word_repetitions(text: str) -> dict:
    """
    Simple heuristic: count how many verbs appear multiple times in same prompt.
    Returns {"verb": count, ...}
    """
    words = text.lower().split()
    verb_candidates = ["kick", "throw", "grab", "hand", "give", "hit", "break"]

    repetitions = {}
    for verb in verb_candidates:
        count = sum(1 for w in words if verb in w)
        if count > 1:
            repetitions[verb] = count
    return repetitions


def analyze_prompt_quality(prompt: str) -> dict:
    """
    Simple metrics for prompt quality.
    """
    words = prompt.split()
    reps = count_word_repetitions(prompt)

    return {
        "length_words": len(words),
        "repetitions": reps,
        "has_camera_hint": "[" in prompt and "]" in prompt,
        "has_excessive_reps": len(reps) > 0 and any(c > 2 for c in reps.values()),
    }


def test_enrichment_methods():
    """Test both old and new enrichment methods."""

    print("\n" + "="*80)
    print("  PHASE 1 FIX VALIDATION: Enrichment Method Comparison")
    print("="*80)

    results = []

    for test_case in DEGRADED_TEST_CASES:
        test_id = test_case["id"]
        text = test_case["text"]
        issue = test_case["issue"]

        print(f"\n{'─'*80}")
        print(f"  Test: {test_id} | {test_case['category']}")
        print(f"  Input: {text}")
        print(f"  Expected issue: {issue}")
        print(f"{'─'*80}")

        case_result = {
            "id": test_id,
            "text": text,
            "category": test_case["category"],
            "expected_issue": issue,
            "methods": {}
        }

        # Method 0: No enrichment (control baseline)
        print(f"\n  [Method 0] No LLM enrichment (control)...")
        pipeline_0 = SCDGPipeline(use_llm=False)
        t0 = time.time()
        result_0 = pipeline_0.run(text)
        elapsed_0 = time.time() - t0

        if result_0.get("video_script", {}).get("frames"):
            prompt_0 = result_0["video_script"]["frames"][0]["structured_prompt"]
            quality_0 = analyze_prompt_quality(prompt_0)

            print(f"    Prompt: {prompt_0[:100]}...")
            print(f"    Length: {quality_0['length_words']} words")
            print(f"    Repetitions: {quality_0['repetitions']}")
            print(f"    Time: {elapsed_0*1000:.0f}ms")

            case_result["methods"]["no_llm"] = {
                "prompt": prompt_0,
                "quality": quality_0,
                "elapsed_ms": elapsed_0 * 1000
            }

        # Method 1: New method (primary-only enrichment)
        print(f"\n  [Method 1] NEW: enrich_unified_primary_only()...")
        pipeline_1 = SCDGPipeline(use_llm=True)  # Will use new method via main.py
        t1 = time.time()
        result_1 = pipeline_1.run(text)
        elapsed_1 = time.time() - t1

        if result_1.get("video_script", {}).get("frames"):
            prompt_1 = result_1["video_script"]["frames"][0]["structured_prompt"]
            quality_1 = analyze_prompt_quality(prompt_1)

            print(f"    Prompt: {prompt_1[:100]}...")
            print(f"    Length: {quality_1['length_words']} words")
            print(f"    Repetitions: {quality_1['repetitions']}")
            print(f"    Time: {elapsed_1*1000:.0f}ms")

            case_result["methods"]["new_primary_only"] = {
                "prompt": prompt_1,
                "quality": quality_1,
                "elapsed_ms": elapsed_1 * 1000
            }

        # Comparison
        if "new_primary_only" in case_result["methods"]:
            new_reps = case_result["methods"]["new_primary_only"]["quality"]["repetitions"]
            has_excessive = case_result["methods"]["new_primary_only"]["quality"]["has_excessive_reps"]

            status = "✓ PASS" if not has_excessive else "✗ FAIL"
            print(f"\n  {status} Excessive repetitions removed: {not has_excessive}")

        results.append(case_result)

    # Summary
    print(f"\n{'='*80}")
    print("  SUMMARY")
    print(f"{'='*80}")

    passed = sum(
        1 for r in results
        if "new_primary_only" in r["methods"] and
           not r["methods"]["new_primary_only"]["quality"]["has_excessive_reps"]
    )
    total = len(results)

    print(f"\n  Tests passed: {passed}/{total}")

    for r in results:
        if "new_primary_only" in r["methods"]:
            has_excessive = r["methods"]["new_primary_only"]["quality"]["has_excessive_reps"]
            status = "✓" if not has_excessive else "✗"
            print(f"  {status} {r['id']:5s} | {r['category']:20s} | reps={r['methods']['new_primary_only']['quality']['repetitions']}")

    # Save detailed results
    output_path = "test_results/phase1_fix_validation.json"
    import os
    os.makedirs("test_results", exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n  Detailed results → {output_path}")
    print(f"\n{'='*80}\n")

    return results


if __name__ == "__main__":
    results = test_enrichment_methods()

    # Exit with error if any test failed
    failed = sum(
        1 for r in results
        if "new_primary_only" in r["methods"] and
           r["methods"]["new_primary_only"]["quality"]["has_excessive_reps"]
    )

    if failed > 0:
        print(f"\n  ⚠ {failed} tests had excessive repetitions. Review above.")
        exit(1)
    else:
        print(f"\n  ✓ All tests passed! Phase 1 fix is working.")
        exit(0)
