"""
EXP 2 — Tier D: Identity Persistence (long-horizon alignment)
==============================================================

New test cases for the long-horizon identity-consistency gap identified against
the survey ("Bridging Text and Video Generation: A Survey", arXiv:2510.04999):
does an entity keep its identity/attributes as motion, occlusion, distractor
entities, or scene/camera changes accumulate — not just at a single instant
(Tiers A/B/C already cover role-binding, ordering, instrumental causality).

Same schema as `exp2_local_ab_ltx.TEST_CASES` (text/tier/category/baseline/
scdg_enriched) so it plugs into the existing generation + scoring pipeline.
The SCDG variant's manipulation for this tier is specifically identity
anchoring: naming a stable visual attribute (clothing/color/feature) and
re-asserting it after the stress point (occlusion, distractor, cut).

Sub-tiers (`category`):
  D1 extended-action     — same entity across 3+ sequential actions
  D2 occlusion-reentry    — entity exits/is occluded, then reappears
  D3 distractor-binding   — 2+ similar entities, attributes must not swap
  D4 scene-change         — camera cut/pan/pull-back, subject must persist

Scope decision (confirmed): native max-length generation only (no clip
chaining), run on 4 models spanning the architecture story from
EXP2_ARCH_ANALYSIS.md — LTX-2, CogVideoX-5B, Wan2.2-A14B, HunyuanVideo.
"""

TIER_D_CASES = {
    "D01": {
        "text": "An old man walks to a bench, sits down, opens his newspaper, and begins reading.",
        "tier": "D",
        "category": "extended-action",
        "baseline": "Old man walks to bench, sits, opens newspaper, reads",
        "scdg_enriched": "An elderly man in a grey wool coat and flat cap walks with a slow, steady gait to a park bench, lowers himself onto the same bench, unfolds a newspaper, and begins reading — the same grey coat and flat cap visible throughout each action [park setting, soft afternoon light, continuous long take]",
    },
    "D02": {
        "text": "A young woman jogs down a path, stretches at a fountain, then ties her shoelace before continuing.",
        "tier": "D",
        "category": "extended-action",
        "baseline": "Young woman jogs down path, stretches at fountain, ties shoelace, continues",
        "scdg_enriched": "A young woman in a bright red running jacket and dark ponytail jogs steadily down a park path, stops at a fountain to stretch her arms, then kneels to retie her shoelace — the same red jacket and ponytail identifiable in each of the three actions — before resuming her jog [outdoor park, daylight, continuous tracking shot]",
    },
    "D03": {
        "text": "A man in a blue jacket walks behind a parked bus and emerges on the other side still carrying his briefcase.",
        "tier": "D",
        "category": "occlusion-reentry",
        "baseline": "Man in blue jacket walks behind bus, emerges other side with briefcase",
        "scdg_enriched": "A man wearing a distinct blue jacket and carrying a brown leather briefcase walks behind a parked bus, disappearing fully from view, then emerges from the other side of the bus moments later — still wearing the same blue jacket and still holding the same brown briefcase [street scene, midday lighting]",
    },
    "D04": {
        "text": "A dog runs behind a large tree and comes back out on the same side chasing a ball.",
        "tier": "D",
        "category": "occlusion-reentry",
        "baseline": "Dog runs behind tree, comes back out chasing ball",
        "scdg_enriched": "A brown-and-white spotted dog dashes behind a large tree trunk, briefly out of sight, then reappears from behind the same tree moments later — still the same brown-and-white spotted dog — now chasing a red ball [park, bright daylight]",
    },
    "D05": {
        "text": "Two men, one in a red shirt and one in a green shirt, run in opposite directions around a track and pass each other twice.",
        "tier": "D",
        "category": "distractor-binding",
        "baseline": "Man in red shirt and man in green shirt run opposite directions, pass each other twice",
        "scdg_enriched": "A man in a red shirt runs clockwise around a track while a man in a green shirt runs counter-clockwise; they pass each other near the starting line, continue in their original directions, and pass each other again on the far side — the red-shirted man remains running clockwise and the green-shirted man remains running counter-clockwise throughout, without swapping paths or colors [running track, stadium lighting]",
    },
    "D06": {
        "text": "A woman in a yellow dress hands a cup to a woman in a white dress, then both women walk to separate tables and sit down.",
        "tier": "D",
        "category": "distractor-binding",
        "baseline": "Woman in yellow dress hands cup to woman in white dress, both walk to separate tables and sit",
        "scdg_enriched": "A woman wearing a yellow dress hands a ceramic cup to a woman wearing a white dress; the yellow-dressed woman then walks to a table on the left and sits, while the white-dressed woman, now holding the cup, walks to a table on the right and sits — each woman keeping her original dress color and identity distinct throughout [cafe interior, warm lighting]",
    },
    "D07": {
        "text": "The camera pans from a wide shot of a chef cooking at the stove to a close-up of his hands, then pulls back to show him plating the dish.",
        "tier": "D",
        "category": "scene-change",
        "baseline": "Camera pans from wide shot of chef cooking to close-up of hands, pulls back to chef plating dish",
        "scdg_enriched": "A chef in a white apron with a dark beard stirs a pan at the stove in a wide establishing shot; the camera pushes into a close-up of his hands stirring the pan, then pulls back out to a wider shot revealing the same chef, same white apron and dark beard, now plating the finished dish [kitchen, camera movement: push-in then pull-back, warm lighting]",
    },
    "D08": {
        "text": "A cyclist rides past the camera on a street, the shot cuts to a rooftop view of the city, then cuts back to the same cyclist arriving at a red light.",
        "tier": "D",
        "category": "scene-change",
        "baseline": "Cyclist rides past camera on street, shot cuts to rooftop city view, cuts back to same cyclist arriving at red light",
        "scdg_enriched": "A cyclist in an orange helmet and black jacket pedals past the camera along a city street; the shot cuts away to a skyline view from a rooftop, then cuts back down to street level where the same cyclist, still in the orange helmet and black jacket, arrives and stops at a red light [urban setting, hard cut transitions]",
    },
}


# Identity-specific curated checks for exp2_mllm_scorer.py (Step 3 — not yet
# wired in). Each case has at least one check that explicitly interrogates
# whether appearance/identity survived the stress point (occlusion, distractor,
# cut), distinct from the role-binding checks used for Tiers A/B/C.
TIER_D_CURATED_CHECKS = {
    "D01": [
        "An elderly man walks to a bench and sits down.",
        "The same elderly man opens a newspaper and begins reading.",
        "The man's appearance (clothing, cap) stays the same from walking to sitting to reading.",
    ],
    "D02": [
        "A young woman jogs along a path.",
        "The same woman stops to stretch at a fountain.",
        "The same woman kneels to tie her shoelace before continuing to jog.",
        "The woman's appearance (jacket color, hair) stays the same across all three actions.",
    ],
    "D03": [
        "A man in a blue jacket walks behind a bus and is no longer visible.",
        "The same man, still in a blue jacket and still carrying a briefcase, emerges from the other side of the bus.",
        "The man's identity/appearance did not change after being hidden behind the bus.",
    ],
    "D04": [
        "A dog runs behind a tree and disappears from view.",
        "The same dog reappears from behind the tree.",
        "The dog's appearance (color/pattern) is the same before and after being hidden.",
    ],
    "D05": [
        "A man in a red shirt and a man in a green shirt are both visible running.",
        "The man in red and the man in green pass each other while running in opposite directions.",
        "They pass each other a second time later in the video.",
        "The red-shirted man and green-shirted man do not swap shirt colors or directions.",
    ],
    "D06": [
        "A woman in a yellow dress hands a cup to a woman in a white dress.",
        "The woman in yellow and the woman in white walk to separate tables and sit down.",
        "The white-dressed woman is the one now holding the cup, not the yellow-dressed woman.",
    ],
    "D07": [
        "A chef is shown cooking at a stove in a wide shot.",
        "The camera moves to show a close-up of the chef's hands.",
        "The camera pulls back to show the same chef plating the dish.",
        "The chef's appearance (apron, beard) is the same across the wide shot, close-up, and final shot.",
    ],
    "D08": [
        "A cyclist rides past the camera on a city street.",
        "The video cuts to a rooftop or skyline view of the city.",
        "The video cuts back to the same cyclist, now arriving at a red light.",
        "The cyclist's appearance (helmet, jacket color) is the same before and after the cutaway.",
    ],
}


if __name__ == "__main__":
    print(f"Tier D cases: {len(TIER_D_CASES)}")
    for cid, c in TIER_D_CASES.items():
        print(f"\n[{cid}] ({c['category']})")
        print(f"  baseline: {c['baseline']}")
        print(f"  scdg:     {c['scdg_enriched']}")
        print(f"  checks:   {len(TIER_D_CURATED_CHECKS[cid])}")
