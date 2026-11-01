from semantic_parser import SemanticParser

parser = SemanticParser()
sentence = "John hit Mary by throwing a stick at her."
print(f"Testing sentence: {sentence}")

sent_clean, instr_verb, instr_lemma, instr_obj = parser._extract_instrumental(sentence)
print(f"instr_verb:  '{instr_verb}'")
print(f"instr_lemma: '{instr_lemma}'")
print(f"instr_obj:   '{instr_obj}'")
print(f"sent_clean:  '{sent_clean}'")

frames = parser._parse_sentence(sentence, 0)
print(f"\nExtracted {len(frames)} frames:")
for i, f in enumerate(frames):
    print(f"  Frame {i}: {f.primitive} (raw: {f.raw_predicate}, instr: {f.is_instrumental})")
