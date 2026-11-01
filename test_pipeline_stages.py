import json
import sys
from semantic_parser_v2 import SemanticParserV2
from conceptual_graph import TemporalCGChain
from conditioning_converter import ConditioningConverter

def run_stages(sentence):
    print(f"\n{'='*80}")
    print(f"FULL PIPELINE TEST: \"{sentence}\"")
    print(f"{'='*80}")
    
    # --- STAGE 1: Semantic Parsing ---
    print("\n[STAGE 1] Semantic Parsing...")
    parser = SemanticParserV2()
    temporal_chain = parser.parse(sentence)
    print(f"  - Extracted {len(temporal_chain.frames)} CD primitives.")
    
    # --- STAGE 2: Conceptual Graph ---
    print("\n[STAGE 2] Conceptual Graph Construction...")
    cg_chain = TemporalCGChain(temporal_chain)
    stats = cg_chain.get_statistics()
    print(f"  - Unified Nodes: {stats['total_nodes']}")
    print(f"  - Unified Edges: {stats['total_edges']}")
    print(f"  - Entities: {', '.join(temporal_chain.entities.keys())}")
    
    # --- STAGE 3: Conditioning Conversion ---
    print("\n[STAGE 3] Conditioning Conversion...")
    converter = ConditioningConverter()
    video_script = converter.convert(cg_chain)
    print(f"  - Created Video Script: \"{video_script.title}\"")
    print(f"  - Total Duration: {video_script.total_duration_s:.1f}s")
    
    # --- OUTPUT DISPLAY ---
    print("\n[RESULTS] Frame-by-Frame Breakdown:")
    for i, frame in enumerate(video_script.frames):
        type_str = "INSTRUMENT" if temporal_chain.frames[i].is_instrumental else "MAIN"
        print(f"\n  Frame {i} ({type_str} - {frame.primitive}):")
        print(f"    ├─ Prompt: \"{frame.structured_prompt}\"")
        print(f"    ├─ Camera: {frame.visual_properties.get('camera')}")
        print(f"    ├─ Motion: {frame.visual_properties.get('motion_type')}")
        print(f"    └─ Layout: {len(frame.layout)} entities tracked")
        for ent in frame.layout:
            print(f"       • {ent.entity_label:8} as {ent.role:10} @ {ent.depth:10} bbox: [{ent.x}, {ent.y}, {ent.w}, {ent.h}]")

    # Save to JSON
    output_data = {
        "sentence": sentence,
        "stages": {
            "stage1": [f.primitive for f in temporal_chain.frames],
            "stage2": cg_chain.to_dict(),
            "stage3": {
                "title": video_script.title,
                "frames": [
                    {
                        "idx": f.event_index,
                        "prompt": f.structured_prompt,
                        "layout": [vars(l) for l in f.layout]
                    }
                    for f in video_script.frames
                ]
            }
        }
    }
    with open("pipeline_trace.json", "w") as f:
        json.dump(output_data, f, indent=2)
    print(f"\n[DONE] Full trace saved to pipeline_trace.json")

if __name__ == "__main__":
    test_sent = "John hit Mary by throwing a stick at her."
    run_stages(test_sent)
