import os
import sys
import torch
import time
from PIL import Image
import numpy as np
import imageio

# project imports
from llm_parser import LLMParser
from real_video_generation import load_model, generate_video

def main():
    if len(sys.argv) < 2:
        print("\nUsage: python compare_llm_prompts.py \"Your sentence here\"")
        print("Example: python compare_llm_prompts.py \"John hit Mary by throwing a stick at her\"\n")
        return

    input_text = sys.argv[1]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"\n[1/4] Initializing LLM Parser (llama3.2) and T2V Model (ModelScope)...")
    parser = LLMParser()
    pipe = load_model(device)

    # --- Path A: Traditional ---
    print(f"\n[2/4] PATH A: Processing Traditional Prompt...")
    trad_out = "output_videos/comparison_traditional.mp4"
    generate_video(pipe, input_text, trad_out, cfg_scale=7.5, device=device)

    # --- Path B: Cinematic CD ---
    print(f"\n[3/4] PATH B: Synthesizing Cinematic Prompt with LLM...")
    chain = parser.parse(input_text)
    if not chain.frames:
        print("Error: LLM failed to parse input.")
        return
    
    # We take the first frame's rich prompt
    rich_prompt = chain.frames[0].raw_predicate
    scdg_cfg = 7.0 # Primitive-optimized CFG
    
    print(f"      LLM Hallucinated Prompt: {rich_prompt[:150]}...")
    
    cd_out = "output_videos/comparison_cinematic_cd.mp4"
    print(f"\n[4/4] PATH B: Generating Video with Cinematic Prompt...")
    generate_video(pipe, rich_prompt, cd_out, cfg_scale=scdg_cfg, device=device)

    print("\n" + "="*60)
    print("  COMPARISON COMPLETE")
    print("="*60)
    print(f"  Traditional Path : {trad_out}")
    print(f"  Cinematic CD Path: {cd_out}")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
