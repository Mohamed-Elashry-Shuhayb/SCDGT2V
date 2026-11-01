"""
generate_100_pairs.py
======================
Generates 100 pairs of (Base Prompt, SCDG Enriched Prompt) for evaluation.
Uses the 100 sentences in test_sentences.py.
"""

import os
import json
import time
from main import SCDGPipeline
from diffusion_adapter import DiffusionAdapter
from test_sentences import TEST_SUITE_100

def main():
    print("Initializing SCDG Pipeline with LLM enrichment...")
    pipeline = SCDGPipeline(use_llm=True)
    adapter = DiffusionAdapter(latent_h=32, latent_w=32, model_dim=768)

    pairs = []
    total = len(TEST_SUITE_100)

    print(f"Generating {total} prompt pairs (this may take a few minutes as it queries Ollama)...")

    for i, entry in enumerate(TEST_SUITE_100):
        tid, level, category, raw_prompt = entry[0], entry[1], entry[2], entry[3]
        t0 = time.time()
        
        try:
            # Run the SCDG pipeline
            res = pipeline.run(raw_prompt)
            bundle = adapter.prepare(res)
            # Retrieve the unified structured prompt from the first frame
            scdg_prompt = bundle.frames[0].structured_prompt
        except Exception as e:
            print(f"Error processing {tid}: {e}")
            scdg_prompt = raw_prompt

        elapsed = time.time() - t0
        print(f"[{i+1}/{total}] {tid} ({level}) | Elapsed: {elapsed:.2f}s")

        pairs.append({
            "id": tid,
            "level": level,
            "category": category,
            "base_prompt": raw_prompt,
            "scdg_prompt": scdg_prompt
        })

    # Save to JSON
    json_path = "scdg_vs_base_100_pairs.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(pairs, f, indent=2)
    print(f"Saved JSON to {json_path}")

    # Save to Markdown table
    md_path = "scdg_vs_base_100_pairs.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# SCDG vs Base Prompt: 100 Evaluation Pairs\n\n")
        f.write("This file contains 100 pairs of sentences focusing on verb conceptualization and complexity levels.\n")
        f.write("Categorized from L1 (Simple) to L5 (Complex).\n\n")

        current_level = None
        for p in pairs:
            if p["level"] != current_level:
                current_level = p["level"]
                f.write(f"\n## {current_level}\n\n")
                f.write("| ID | Category | Base Prompt | SCDG Enriched Prompt |\n")
                f.write("|---|---|---|---|\n")
            
            # Escape pipes in prompts for markdown formatting
            base_esc = p["base_prompt"].replace("|", "\\|")
            scdg_esc = p["scdg_prompt"].replace("|", "\\|")
            f.write(f"| {p['id']} | {p['category']} | {base_esc} | {scdg_esc} |\n")

    print(f"Saved Markdown to {md_path}")

if __name__ == "__main__":
    main()
