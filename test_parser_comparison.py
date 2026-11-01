"""
Quick comparison: SemanticParser (v1 regex) vs SemanticParserV2 (spaCy).
Tests all 15 original test cases + 5 new cases that v1 cannot handle.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from semantic_parser import SemanticParser
from semantic_parser_v2 import SemanticParserV2

# ── Original test cases ──────────────────────────────────────────
ORIGINAL_TESTS = {
    "ATRANS — Simple":      "John gives Mary a book in the kitchen.",
    "PTRANS — Movement":    "Mary runs quickly to the park.",
    "MTRANS — Comm":        "David tells Alice about the meeting urgently.",
    "PROPEL — Force":       "John kicks the ball toward the goal.",
    "INGEST — Eating":      "Alice eats the food slowly at the table.",
    "GRASP — Manipulation": "John grabs the key from the bag.",
    "ATTEND — Perception":  "Mary watches the game carefully.",
    "SPEAK — Utterance":    "David whispers to Mary in the library.",
    "Multi-event":          "John gives Mary a book. Then she reads it quietly in the library.",
    "Instrumental":         "John hit Mary by throwing a stick at her.",
}

# ── NEW test cases v1 CANNOT handle ──────────────────────────────
HARD_TESTS = {
    "Passive voice":        "The book was given to Mary by John.",
    "Pronoun":              "She gives him the letter quickly.",
    "Relative clause":      "The man who runs the company gives Mary a book.",
    "3 actors":             "Alice throws the ball to Bob while Charlie watches.",
    "Complex causal":       "John pushes the cart because the engine broke down.",
}


def show_frame(frame):
    """Format one CDFrame."""
    parts = []
    parts.append(f"{frame.primitive}")
    if frame.body_part:
        parts[-1] += f"/{frame.body_part}"
    if frame.is_instrumental:
        parts[-1] += " [instr]"
    roles = []
    if frame.actor:     roles.append(f"actor={frame.actor}")
    if frame.object:    roles.append(f"obj={frame.object}")
    if frame.recipient: roles.append(f"recip={frame.recipient}")
    if frame.location:  roles.append(f"loc={frame.location}")
    if frame.manner:    roles.append(f"manner={frame.manner}")
    if frame.motive:    roles.append(f"motive={frame.motive}")
    parts.append(", ".join(roles))
    return " → ".join(parts)


def test_parser(name, parser, tests):
    print(f"\n{'═' * 70}")
    print(f"  {name}")
    print(f"{'═' * 70}")

    n_pass = 0
    for label, text in tests.items():
        chain = parser.parse(text)
        has_frames = len(chain.frames) > 0
        has_actor = any(f.actor for f in chain.frames)
        ok = has_frames and has_actor

        status = "✓" if ok else "✗"
        if ok:
            n_pass += 1

        print(f"\n  {status} {label}")
        print(f"    Input: {text}")
        if chain.frames:
            for f in chain.frames:
                print(f"    → {show_frame(f)}")
        else:
            print(f"    → (no frames extracted)")

    total = len(tests)
    print(f"\n  Result: {n_pass}/{total} passed")
    return n_pass


if __name__ == "__main__":
    v1 = SemanticParser()
    v2 = SemanticParserV2()

    print("\n" + "█" * 70)
    print("  SCDG-T2V Parser Comparison: v1 (regex) vs v2 (spaCy)")
    print("█" * 70)

    # Original tests
    print("\n── ORIGINAL TEST CASES (both should pass) ──")
    v1_orig = test_parser("v1 (regex) — Original Tests", v1, ORIGINAL_TESTS)
    v2_orig = test_parser("v2 (spaCy) — Original Tests", v2, ORIGINAL_TESTS)

    # Hard tests
    print("\n── HARD TEST CASES (v1 expected to fail) ──")
    v1_hard = test_parser("v1 (regex) — Hard Tests", v1, HARD_TESTS)
    v2_hard = test_parser("v2 (spaCy) — Hard Tests", v2, HARD_TESTS)

    # Summary
    print(f"\n{'═' * 70}")
    print(f"  SUMMARY")
    print(f"{'═' * 70}")
    print(f"  v1 original: {v1_orig}/{len(ORIGINAL_TESTS)}   hard: {v1_hard}/{len(HARD_TESTS)}")
    print(f"  v2 original: {v2_orig}/{len(ORIGINAL_TESTS)}   hard: {v2_hard}/{len(HARD_TESTS)}")
    print(f"{'═' * 70}\n")
