"""
Compositional Test Set (Phase 2)
==================================

Curated test set of 20+ complex examples for SCDG-T2V evaluation.
Focus: Semantic role binding, multi-event ordering, instrumental causality,
attribute binding, and implicit failures.

Each test case includes:
  - Unique ID (Tier_#)
  - Sentence text
  - Complexity tier (A–E)
  - Expected failure mode for baseline models
  - Semantic roles to preserve
  - (Optional) human judgement reference
"""

from dataclasses import dataclass
from typing import List, Dict, Optional, Any

@dataclass
class CompositionalTestCase:
    """Single test case in the compositional set."""
    test_id: str                          # e.g., "A01", "B05", "C02"
    text: str                             # Input sentence
    tier: str                             # A|B|C|D|E
    category: str                         # e.g., "Role-Binding", "Multi-Event-Order"
    expected_baseline_failure: str        # What baseline model struggles with
    semantic_roles_to_preserve: Dict[str, str]  # role → entity, e.g., {"actor": "John", "object": "ball", "recipient": "Mary"}
    cd_primitives_involved: List[str]    # e.g., ["GRASP", "PROPEL", "ATRANS"]
    difficulty_score: int                 # 1–5 (1=easy, 5=hardest)
    notes: Optional[str] = None
    human_reference: Optional[str] = None # (Optional) ground truth caption

# ─────────────────────────────────────────────────────────────────────────────
# TIER A: Role-Binding Failures (Multi-agent or nested roles)
# ─────────────────────────────────────────────────────────────────────────────

TIER_A_ROLE_BINDING = [
    CompositionalTestCase(
        test_id="A01",
        text="John throws the ball to Mary. She catches it and throws it to David.",
        tier="A",
        category="Role-Binding: Multi-Agent Chain",
        expected_baseline_failure="Loses track of who has the ball after second throw; may confuse Mary and David roles.",
        semantic_roles_to_preserve={
            "Event1_actor": "John",
            "Event1_object": "ball",
            "Event1_recipient": "Mary",
            "Event2_actor": "Mary",
            "Event2_object": "ball",
            "Event2_recipient": "David",
        },
        cd_primitives_involved=["PROPEL", "GRASP", "PROPEL"],
        difficulty_score=3,
        notes="Requires coreference tracking: 'it' = ball across events.",
        human_reference="John throws a ball to Mary, who catches it and throws it to David."
    ),

    CompositionalTestCase(
        test_id="A02",
        text="Alice gives the key to Bob because he needs it to open the door.",
        tier="A",
        category="Role-Binding: Nested Motive with Argument Chain",
        expected_baseline_failure="May separate the give action from its motive; unclear who (Bob) needs the key for what (opening).",
        semantic_roles_to_preserve={
            "actor": "Alice",
            "object": "key",
            "recipient": "Bob",
            "motive": "Bob needs it to open the door",
        },
        cd_primitives_involved=["ATRANS", "MBUILD"],
        difficulty_score=3,
        notes="Causal link: Bob's need is why Alice gives the key.",
        human_reference="Alice hands a key to Bob so he can open the door."
    ),

    CompositionalTestCase(
        test_id="A03",
        text="The teacher shows the book to the students who read it.",
        tier="A",
        category="Role-Binding: Scope (singular actor, plural recipients, shared object)",
        expected_baseline_failure="Unclear if all students read the same book or separate copies.",
        semantic_roles_to_preserve={
            "actor": "teacher",
            "object": "book",
            "recipient": "students",
            "manner_implication": "students read together",
        },
        cd_primitives_involved=["PTRANS", "ATTEND"],
        difficulty_score=2,
        notes="Scope ambiguity: one book vs. multiple.",
        human_reference="A teacher shows a book to students, who read it together."
    ),

    CompositionalTestCase(
        test_id="A04",
        text="John passes the baton to Sarah, who sprints ahead of the others.",
        tier="A",
        category="Role-Binding: Consequential ordering",
        expected_baseline_failure="May not link Sarah's sprint to receiving the baton; could show disconnected actions.",
        semantic_roles_to_preserve={
            "Event1_actor": "John",
            "Event1_object": "baton",
            "Event1_recipient": "Sarah",
            "Event2_actor": "Sarah",
            "Event2_action": "sprinting",
        },
        cd_primitives_involved=["ATRANS", "PTRANS"],
        difficulty_score=3,
        notes="Temporal causality: sprint happens *after* receiving baton."
    ),

    CompositionalTestCase(
        test_id="A05",
        text="The doctor prescribes medicine to the patient because they are ill.",
        tier="A",
        category="Role-Binding: Motive justifies object",
        expected_baseline_failure="May generate medicine but lose the causal link to patient's illness.",
        semantic_roles_to_preserve={
            "actor": "doctor",
            "object": "medicine",
            "recipient": "patient",
            "motive": "patient is ill",
        },
        cd_primitives_involved=["ATRANS", "MBUILD"],
        difficulty_score=2,
    ),
]

# ─────────────────────────────────────────────────────────────────────────────
# TIER B: Multi-Event Ordering & Temporal Causality
# ─────────────────────────────────────────────────────────────────────────────

TIER_B_MULTI_EVENT = [
    CompositionalTestCase(
        test_id="B01",
        text="Mary eats lunch. Then she runs to the park.",
        tier="B",
        category="Multi-Event: Temporal ordering (not causal)",
        expected_baseline_failure="May imply causality (hunger caused the run) instead of simple sequence.",
        semantic_roles_to_preserve={
            "Event1_primitive": "INGEST",
            "Event1_object": "lunch",
            "Event2_primitive": "PTRANS",
            "Event2_location": "park",
            "temporal_relation": "THEN (sequential, not causal)",
        },
        cd_primitives_involved=["INGEST", "PTRANS"],
        difficulty_score=2,
        notes="'Then' is temporal, not causal. Model should not invent motivation.",
    ),

    CompositionalTestCase(
        test_id="B02",
        text="Alice enters the store, picks up water, and gives it to Bob at checkout.",
        tier="B",
        category="Multi-Event: Location-coupled chain",
        expected_baseline_failure="May lose the location context across events; unclear where each sub-action happens.",
        semantic_roles_to_preserve={
            "Event1_actor": "Alice",
            "Event1_location": "store",
            "Event2_object": "water",
            "Event3_actor": "Alice",
            "Event3_recipient": "Bob",
            "Event3_location": "checkout",
        },
        cd_primitives_involved=["PTRANS", "GRASP", "ATRANS"],
        difficulty_score=3,
        notes="Locations vary per event; temporal chain is compact.",
    ),

    CompositionalTestCase(
        test_id="B03",
        text="David realizes the deadline has changed. He calls his team urgently. They hurry.",
        tier="B",
        category="Multi-Event: Causal chain with consequence",
        expected_baseline_failure="May not link realization → action → team response; treats events independently.",
        semantic_roles_to_preserve={
            "Event1_primitive": "MBUILD",
            "Event1_actor": "David",
            "Event2_primitive": "MTRANS",
            "Event2_actor": "David",
            "Event2_manner": "urgently",
            "Event3_actor": "team",
            "Event3_action": "hurry",
            "causal_chain": "realize → call → respond",
        },
        cd_primitives_involved=["MBUILD", "MTRANS", "PTRANS"],
        difficulty_score=4,
        notes="Three-event causal chain; third event is *response* to second."
    ),

    CompositionalTestCase(
        test_id="B04",
        text="Sarah calls John. He listens carefully and writes down the address.",
        tier="B",
        category="Multi-Event: Complementary actions (cause → response)",
        expected_baseline_failure="May show only one side of the conversation; unclear that John's writing is *because* of the call.",
        semantic_roles_to_preserve={
            "Event1_actor": "Sarah",
            "Event1_recipient": "John",
            "Event2_actor": "John",
            "Event2_manner": "carefully",
            "Event3_actor": "John",
            "Event3_object": "address",
        },
        cd_primitives_involved=["SPEAK", "ATTEND", "MTRANS"],
        difficulty_score=3,
    ),

    CompositionalTestCase(
        test_id="B05",
        text="The alarm rings. Alice quickly runs to the exit. Bob grabs her hand.",
        tier="B",
        category="Multi-Event: External trigger + parallelism",
        expected_baseline_failure="May skip the trigger (alarm) or show Alice and Bob actions as independent.",
        semantic_roles_to_preserve={
            "trigger": "alarm rings",
            "Event2_actor": "Alice",
            "Event2_manner": "quickly",
            "Event3_actor": "Bob",
            "Event3_object": "Alice's hand",
        },
        cd_primitives_involved=["EXPEL", "PTRANS", "GRASP"],
        difficulty_score=3,
    ),
]

# ─────────────────────────────────────────────────────────────────────────────
# TIER C: Instrumental / Means Causality
# ─────────────────────────────────────────────────────────────────────────────

TIER_C_INSTRUMENTAL = [
    CompositionalTestCase(
        test_id="C01",
        text="John hit Mary by throwing a stick at her.",
        tier="C",
        category="Instrumental: Means-end (hit BY throwing)",
        expected_baseline_failure="May show two separate events (throw + hit) instead of understanding throw-is-the-means-of-hitting.",
        semantic_roles_to_preserve={
            "primitive": "PROPEL (as instrumental of hit)",
            "actor": "John",
            "object": "stick",
            "recipient": "Mary",
            "semantic_relation": "throw IS the hit (not sequential)",
        },
        cd_primitives_involved=["MOVE", "GRASP", "PROPEL"],
        difficulty_score=4,
        notes="Instrumental: the THROW *is* the HIT, not a precondition.",
        human_reference="John throws a stick at Mary, hitting her."
    ),

    CompositionalTestCase(
        test_id="C02",
        text="The doctor cures the patient by prescribing antibiotics.",
        tier="C",
        category="Instrumental: Abstract means-end",
        expected_baseline_failure="May separate prescription from cure; unclear that prescription is the cure mechanism.",
        semantic_roles_to_preserve={
            "means": "prescribing antibiotics",
            "end": "curing patient",
            "causal_relation": "prescription enables cure",
        },
        cd_primitives_involved=["ATRANS", "MBUILD"],
        difficulty_score=3,
    ),

    CompositionalTestCase(
        test_id="C03",
        text="Alice opens the door by turning the handle and pushing.",
        tier="C",
        category="Instrumental: Multi-step means",
        expected_baseline_failure="May show only one sub-action (turn OR push) instead of both as unified opening.",
        semantic_roles_to_preserve={
            "primary_action": "open door",
            "means_step1": "turn handle",
            "means_step2": "push",
        },
        cd_primitives_involved=["MOVE", "PROPEL"],
        difficulty_score=3,
    ),

    CompositionalTestCase(
        test_id="C04",
        text="John fixes the car by replacing the tire.",
        tier="C",
        category="Instrumental: Result-oriented action",
        expected_baseline_failure="May show tire replacement without indicating it fixes the car.",
        semantic_roles_to_preserve={
            "result": "car is fixed",
            "means": "replace tire",
        },
        cd_primitives_involved=["ATRANS"],
        difficulty_score=2,
    ),

    CompositionalTestCase(
        test_id="C05",
        text="Mary breaks the window by hitting it with a hammer.",
        tier="C",
        category="Instrumental: Instrument-mediated impact",
        expected_baseline_failure="May lose the hammer or show hitting without breaking; unclear that hammer is the instrument.",
        semantic_roles_to_preserve={
            "actor": "Mary",
            "primary_result": "window breaks",
            "instrument": "hammer",
            "means": "hitting",
        },
        cd_primitives_involved=["GRASP", "PROPEL"],
        difficulty_score=4,
        notes="Instrument (hammer) must appear; hitting is the means, breaking is the result."
    ),
]

# ─────────────────────────────────────────────────────────────────────────────
# TIER D: Attribute Binding (properties stay with correct entities)
# ─────────────────────────────────────────────────────────────────────────────

TIER_D_ATTRIBUTE_BINDING = [
    CompositionalTestCase(
        test_id="D01",
        text="John (tall) and Mary (short) both grab a book. John's book is red; Mary's is blue.",
        tier="D",
        category="Attribute-Binding: Two actors with distinct attributes and objects",
        expected_baseline_failure="May swap attributes or books; unclear which person has which color.",
        semantic_roles_to_preserve={
            "actor1": "John",
            "actor1_attribute": "tall",
            "actor1_object": "red book",
            "actor2": "Mary",
            "actor2_attribute": "short",
            "actor2_object": "blue book",
        },
        cd_primitives_involved=["GRASP"],
        difficulty_score=4,
    ),

    CompositionalTestCase(
        test_id="D02",
        text="Alice quickly runs to the kitchen and slowly eats dinner.",
        tier="D",
        category="Attribute-Binding: Same actor, varying manner",
        expected_baseline_failure="May apply 'quickly' to both actions instead of only running; miss manner variation.",
        semantic_roles_to_preserve={
            "actor": "Alice",
            "Event1_action": "run",
            "Event1_manner": "quickly",
            "Event2_action": "eat",
            "Event2_manner": "slowly",
        },
        cd_primitives_involved=["PTRANS", "INGEST"],
        difficulty_score=2,
        notes="Manner varies per event; test if model preserves the distinction."
    ),

    CompositionalTestCase(
        test_id="D03",
        text="The red ball rolls to the blue box. The blue ball stays in place.",
        tier="D",
        category="Attribute-Binding: Color-object binding across entities",
        expected_baseline_failure="May confuse which ball is which color; unclear that red ball moves, blue stays.",
        semantic_roles_to_preserve={
            "object1": "red ball",
            "object1_action": "rolls",
            "object1_destination": "blue box",
            "object2": "blue ball",
            "object2_state": "stays in place",
        },
        cd_primitives_involved=["PTRANS", "ATTEND"],
        difficulty_score=3,
    ),
]

# ─────────────────────────────────────────────────────────────────────────────
# TIER E: Negation & Implicit Failure (edge cases)
# ─────────────────────────────────────────────────────────────────────────────

TIER_E_NEGATION_FAILURE = [
    CompositionalTestCase(
        test_id="E01",
        text="John tries to kick the ball but misses.",
        tier="E",
        category="Negation: Action with explicit failure",
        expected_baseline_failure="May show successful kick instead of miss; unclear that action failed.",
        semantic_roles_to_preserve={
            "actor": "John",
            "intended_action": "kick ball",
            "outcome": "misses (fails)",
        },
        cd_primitives_involved=["PROPEL", "ATTEND"],
        difficulty_score=4,
        notes="Negation: 'but misses' negates the success of the kick."
    ),

    CompositionalTestCase(
        test_id="E02",
        text="Alice intends to buy food but the store is closed.",
        tier="E",
        category="Negation: Goal thwarted by condition",
        expected_baseline_failure="May show food purchase or skip the closure; unclear the obstacle.",
        semantic_roles_to_preserve={
            "actor": "Alice",
            "intended_goal": "buy food",
            "obstacle": "store is closed",
            "outcome": "goal not achieved",
        },
        cd_primitives_involved=["MBUILD", "ATTEND"],
        difficulty_score=4,
    ),

    CompositionalTestCase(
        test_id="E03",
        text="The student doesn't remember the answer even though she studied hard.",
        tier="E",
        category="Negation: Effort doesn't yield expected result",
        expected_baseline_failure="May show studying without indicating failure to remember.",
        semantic_roles_to_preserve={
            "actor": "student",
            "action_1": "studied",
            "effort_level": "hard",
            "action_2": "remember",
            "outcome": "fail/doesn't",
        },
        cd_primitives_involved=["MBUILD"],
        difficulty_score=3,
    ),
]

# Combine all tiers
COMPOSITIONAL_TEST_SET = (
    TIER_A_ROLE_BINDING +
    TIER_B_MULTI_EVENT +
    TIER_C_INSTRUMENTAL +
    TIER_D_ATTRIBUTE_BINDING +
    TIER_E_NEGATION_FAILURE
)

def get_test_set() -> List[CompositionalTestCase]:
    """Return the full compositional test set."""
    return COMPOSITIONAL_TEST_SET

def get_tier(tier_name: str) -> List[CompositionalTestCase]:
    """Get tests for a specific tier (A, B, C, D, or E)."""
    return [t for t in COMPOSITIONAL_TEST_SET if t.tier == tier_name]

def print_test_set_summary():
    """Print a summary of the compositional test set."""
    print("\n" + "="*100)
    print("  COMPOSITIONAL TEST SET SUMMARY")
    print("="*100)

    for tier_name in ["A", "B", "C", "D", "E"]:
        tests = get_tier(tier_name)
        print(f"\n  TIER {tier_name} ({len(tests)} tests):")
        for test in tests:
            print(f"    {test.test_id:4s} | {test.category:45s} | difficulty={test.difficulty_score}")

    total = len(COMPOSITIONAL_TEST_SET)
    print(f"\n  TOTAL: {total} compositional test cases")
    print("="*100 + "\n")

if __name__ == "__main__":
    print_test_set_summary()

    # Export as JSON for downstream use
    import json

    test_dicts = []
    for test in COMPOSITIONAL_TEST_SET:
        test_dicts.append({
            "test_id": test.test_id,
            "text": test.text,
            "tier": test.tier,
            "category": test.category,
            "expected_baseline_failure": test.expected_baseline_failure,
            "semantic_roles_to_preserve": test.semantic_roles_to_preserve,
            "cd_primitives_involved": test.cd_primitives_involved,
            "difficulty_score": test.difficulty_score,
            "notes": test.notes,
            "human_reference": test.human_reference,
        })

    with open("compositional_test_set.json", "w") as f:
        json.dump(test_dicts, f, indent=2)

    print(f"  Exported to: compositional_test_set.json")
