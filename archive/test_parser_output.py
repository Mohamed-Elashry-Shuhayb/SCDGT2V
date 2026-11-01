from semantic_parser import SemanticParser

import sys

def test_sentence(parser, sentence, file=sys.stdout):
    print(f"\n{'='*60}", file=file)
    print(f"INPUT: \"{sentence}\"", file=file)
    print(f"{'='*60}", file=file)
    
    temporal_chain = parser.parse(sentence)
    frames = temporal_chain.frames
    
    if not frames:
        print("  [!] No CD frames extracted.", file=file)
        return

    print(f"Detected {len(frames)} CD frames (Causal Chain):", file=file)
    for i, frame in enumerate(frames):
        instr_tag = "[INSTRUMENT]" if frame.is_instrumental else "[MAIN RESULT]"
        print(f"\n  Step {i} {instr_tag}", file=file)
        print(f"  ├─ Primitive : {frame.primitive}", file=file)
        print(f"  ├─ Action    : {frame.raw_predicate}", file=file)
        print(f"  ├─ Actor     : {frame.actor or '—'}", file=file)
        print(f"  ├─ Object    : {frame.object or '—'}", file=file)
        print(f"  ├─ Recipient : {frame.recipient or '—'}", file=file)
        if frame.body_part:
            print(f"  ├─ Body Part : {frame.body_part}", file=file)
        if frame.location:
            print(f"  ├─ Location  : {frame.location}", file=file)
        if frame.motive:
            print(f"  └─ Motive    : {frame.motive}", file=file)
        else:
            print(f"  └─ Confidence: {frame.confidence:2.0%}", file=file)

parser = SemanticParser()

with open("parser_results.txt", "w", encoding="utf-8") as f:
    # Test Case 1: Complex Instrumental Action
    test_sentence(parser, "John hit Mary by throwing a stick at her.", file=f)

    # Test Case 2: Ballistic Action (Simple)
    test_sentence(parser, "John kicks the ball into the goal.", file=f)

    # Test Case 3: Transfer with Motive
    test_sentence(parser, "Alice gives Bob the book because he needs to study.", file=f)

    # Test Case 4: Locomotion
    test_sentence(parser, "David runs quickly to the park.", file=f)

print("Results written to parser_results.txt")
