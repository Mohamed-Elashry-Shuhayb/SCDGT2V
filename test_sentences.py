"""
test_sentences.py
==================
100 test sentences across 5 complexity levels for SCDG-T2V evaluation.

Complexity Levels:
  Level 1 — SIMPLE:      Single verb, 2-3 roles (actor + object/location)
  Level 2 — MODERATE:    Single verb, 4+ roles (manner, motive, location)
  Level 3 — MULTI_VERB:  Two verbs in one sentence (coordinating conjunction)
  Level 4 — MULTI_EVENT: 2-3 sequential sentences forming a narrative
  Level 5 — COMPLEX:     Nested clauses, instrumentals, causal chains, 3+ events

Each entry is a tuple:
  (test_id, complexity_level, category, prompt, baseline_caption, scdg_caption)

The baseline_caption is a generic low-detail caption (simulating a weak model).
The scdg_caption is a role-preserving caption (simulating SCDG-conditioned output).
"""

# Complexity level constants
LEVEL_SIMPLE     = "L1_SIMPLE"
LEVEL_MODERATE   = "L2_MODERATE"
LEVEL_MULTI_VERB = "L3_MULTI_VERB"
LEVEL_MULTI_EVENT= "L4_MULTI_EVENT"
LEVEL_COMPLEX    = "L5_COMPLEX"

ALL_LEVELS = [
    LEVEL_SIMPLE, LEVEL_MODERATE, LEVEL_MULTI_VERB,
    LEVEL_MULTI_EVENT, LEVEL_COMPLEX,
]


# ═══════════════════════════════════════════════════════════════
#  LEVEL 1 — SIMPLE (20 sentences)
#  Single verb, 2-3 semantic roles
# ═══════════════════════════════════════════════════════════════

LEVEL_1_TESTS = [
    ("S01", LEVEL_SIMPLE, "ATRANS",
     "John gives Mary a book.",
     "A man and a woman.", "John gives a book to Mary."),

    ("S02", LEVEL_SIMPLE, "PTRANS",
     "Alice runs to the park.",
     "A woman running.", "Alice runs to the park."),

    ("S03", LEVEL_SIMPLE, "GRASP",
     "Bob grabs the key.",
     "A person reaching.", "Bob grabs a key."),

    ("S04", LEVEL_SIMPLE, "ATTEND",
     "Mary watches the game.",
     "A person watching.", "Mary watches the game."),

    ("S05", LEVEL_SIMPLE, "SPEAK",
     "David shouts loudly.",
     "A man talking.", "David shouts loudly."),

    ("S06", LEVEL_SIMPLE, "INGEST",
     "Alice eats an apple.",
     "Someone eating.", "Alice eats an apple."),

    ("S07", LEVEL_SIMPLE, "PROPEL",
     "John kicks the ball.",
     "A sports scene.", "John kicks the ball."),

    ("S08", LEVEL_SIMPLE, "MOVE",
     "Mary waves her hand.",
     "A person gesturing.", "Mary waves her hand."),

    ("S09", LEVEL_SIMPLE, "MBUILD",
     "The student thinks.",
     "A person sitting.", "The student thinks."),

    ("S10", LEVEL_SIMPLE, "MTRANS",
     "David tells Sarah the news.",
     "Two people talking.", "David tells Sarah the news."),

    ("S11", LEVEL_SIMPLE, "EXPEL",
     "The child cries.",
     "A child.", "The child cries."),

    ("S12", LEVEL_SIMPLE, "PTRANS",
     "Bob walks to the store.",
     "A person walking.", "Bob walks to the store."),

    ("S13", LEVEL_SIMPLE, "GRASP",
     "Alice holds the cup.",
     "A woman with a cup.", "Alice holds a cup."),

    ("S14", LEVEL_SIMPLE, "ATTEND",
     "John sees the car.",
     "A person looking.", "John sees the car."),

    ("S15", LEVEL_SIMPLE, "INGEST",
     "Mary drinks water.",
     "Someone drinking.", "Mary drinks water."),

    ("S16", LEVEL_SIMPLE, "PROPEL",
     "Bob throws the ball.",
     "A sports scene.", "Bob throws the ball."),

    ("S17", LEVEL_SIMPLE, "ATRANS",
     "Sarah sends a letter.",
     "A person at a desk.", "Sarah sends a letter."),

    ("S18", LEVEL_SIMPLE, "SPEAK",
     "Alice whispers.",
     "A person talking.", "Alice whispers."),

    ("S19", LEVEL_SIMPLE, "MOVE",
     "John nods his head.",
     "A person.", "John nods his head."),

    ("S20", LEVEL_SIMPLE, "PTRANS",
     "The dog runs.",
     "An animal.", "The dog runs."),
]


# ═══════════════════════════════════════════════════════════════
#  LEVEL 2 — MODERATE (20 sentences)
#  Single verb, 4+ roles (manner, motive, location filled)
# ═══════════════════════════════════════════════════════════════

LEVEL_2_TESTS = [
    ("M01", LEVEL_MODERATE, "ATRANS",
     "John gives Mary a book in the kitchen.",
     "A man and woman in a kitchen.", "John gives a book to Mary in the kitchen."),

    ("M02", LEVEL_MODERATE, "PTRANS",
     "Alice runs quickly to the park because she is late.",
     "A woman running outdoors.", "Alice runs quickly to the park because she is late."),

    ("M03", LEVEL_MODERATE, "MTRANS",
     "David tells Sarah about the meeting urgently.",
     "Two people talking.", "David tells Sarah about the meeting urgently."),

    ("M04", LEVEL_MODERATE, "MBUILD",
     "The student thinks carefully about the problem.",
     "A person sitting and thinking.", "The student thinks carefully about the problem."),

    ("M05", LEVEL_MODERATE, "INGEST",
     "Alice eats the food slowly at the table.",
     "Someone eating at a table.", "Alice eats food slowly at the table."),

    ("M06", LEVEL_MODERATE, "ATTEND",
     "Mary watches the game carefully in the stadium.",
     "A person at a sports event.", "Mary watches the game carefully in the stadium."),

    ("M07", LEVEL_MODERATE, "SPEAK",
     "David whispers to Mary about the secret in the library.",
     "Two people in a library.", "David whispers to Mary about the secret in the library."),

    ("M08", LEVEL_MODERATE, "PROPEL",
     "John kicks the ball toward the goal at the stadium.",
     "A sports scene.", "John kicks the ball toward the goal at the stadium."),

    ("M09", LEVEL_MODERATE, "GRASP",
     "Bob grabs the key quickly from the bag.",
     "A person reaching for something.", "Bob grabs the key quickly from the bag."),

    ("M10", LEVEL_MODERATE, "ATRANS",
     "Sarah sends the letter to John because he needs it for work.",
     "A person mailing something.", "Sarah sends the letter to John because he needs it."),

    ("M11", LEVEL_MODERATE, "PTRANS",
     "Mary walks slowly to the garden in the morning.",
     "A woman in a garden.", "Mary walks slowly to the garden in the morning."),

    ("M12", LEVEL_MODERATE, "MOVE",
     "Alice waves her hand happily at David in the park.",
     "A person waving.", "Alice waves her hand happily at David in the park."),

    ("M13", LEVEL_MODERATE, "INGEST",
     "Bob drinks coffee carefully at the cafe.",
     "A person drinking coffee.", "Bob drinks coffee carefully at the cafe."),

    ("M14", LEVEL_MODERATE, "ATTEND",
     "John listens carefully to the music in the room.",
     "A person listening.", "John listens carefully to the music in the room."),

    ("M15", LEVEL_MODERATE, "SPEAK",
     "Sarah calls loudly to Bob across the street.",
     "Two people outdoors.", "Sarah calls loudly to Bob across the street."),

    ("M16", LEVEL_MODERATE, "MBUILD",
     "The doctor decides quickly about the treatment in the hospital.",
     "A medical scene.", "The doctor decides quickly about the treatment in the hospital."),

    ("M17", LEVEL_MODERATE, "GRASP",
     "Mary catches the ball carefully at the field.",
     "A sports scene.", "Mary catches the ball carefully at the field."),

    ("M18", LEVEL_MODERATE, "PROPEL",
     "David pushes the box firmly into the room.",
     "A person pushing.", "David pushes the box firmly into the room."),

    ("M19", LEVEL_MODERATE, "EXPEL",
     "The child cries loudly in the room.",
     "A child in a room.", "The child cries loudly in the room."),

    ("M20", LEVEL_MODERATE, "ATRANS",
     "John urgently delivers the document to Sarah in the office.",
     "A person in an office.", "John urgently delivers the document to Sarah in the office."),
]


# ═══════════════════════════════════════════════════════════════
#  LEVEL 3 — MULTI-VERB (20 sentences)
#  Two or more verbs in one sentence (coordinating conjunction)
# ═══════════════════════════════════════════════════════════════

LEVEL_3_TESTS = [
    ("V01", LEVEL_MULTI_VERB, "GRASP+PROPEL",
     "John grabs the ball and throws it to Mary.",
     "People playing.", "John grabs the ball and throws it to Mary."),

    ("V02", LEVEL_MULTI_VERB, "PTRANS+ATRANS",
     "Alice runs to the store and buys water.",
     "A woman shopping.", "Alice runs to the store and buys water."),

    ("V03", LEVEL_MULTI_VERB, "GRASP+ATRANS",
     "Bob picks up the key and gives it to Sarah.",
     "Two people exchanging.", "Bob picks up the key and gives it to Sarah."),

    ("V04", LEVEL_MULTI_VERB, "ATTEND+SPEAK",
     "Mary watches the movie and talks about it.",
     "A person at a cinema.", "Mary watches the movie and talks about it."),

    ("V05", LEVEL_MULTI_VERB, "PTRANS+INGEST",
     "David walks to the kitchen and eats lunch.",
     "A person eating.", "David walks to the kitchen and eats lunch."),

    ("V06", LEVEL_MULTI_VERB, "SPEAK+MTRANS",
     "Sarah calls John and tells him the news.",
     "A person on the phone.", "Sarah calls John and tells him the news."),

    ("V07", LEVEL_MULTI_VERB, "GRASP+PTRANS",
     "Alice grabs her bag and runs to the bus.",
     "A woman rushing.", "Alice grabs her bag and runs to the bus."),

    ("V08", LEVEL_MULTI_VERB, "PROPEL+ATTEND",
     "John kicks the ball and watches it fly.",
     "A sports scene.", "John kicks the ball and watches it fly."),

    ("V09", LEVEL_MULTI_VERB, "INGEST+SPEAK",
     "Bob eats dinner and talks to Mary.",
     "People at dinner.", "Bob eats dinner and talks to Mary."),

    ("V10", LEVEL_MULTI_VERB, "PTRANS+GRASP",
     "Mary walks to the desk and grabs the phone.",
     "A person at a desk.", "Mary walks to the desk and grabs the phone."),

    ("V11", LEVEL_MULTI_VERB, "MOVE+ATTEND",
     "David raises his hand and looks at the board.",
     "A classroom scene.", "David raises his hand and looks at the board."),

    ("V12", LEVEL_MULTI_VERB, "GRASP+INGEST",
     "Alice picks up the cup and drinks coffee.",
     "A person drinking.", "Alice picks up the cup and drinks coffee."),

    ("V13", LEVEL_MULTI_VERB, "PROPEL+PTRANS",
     "John pushes the cart and walks to the exit.",
     "A person with a cart.", "John pushes the cart and walks to the exit."),

    ("V14", LEVEL_MULTI_VERB, "ATRANS+SPEAK",
     "Sarah gives Bob a gift and says happy birthday.",
     "A birthday scene.", "Sarah gives Bob a gift and says happy birthday."),

    ("V15", LEVEL_MULTI_VERB, "ATTEND+MBUILD",
     "Mary reads the book and thinks about the story.",
     "A person reading.", "Mary reads the book and thinks about the story."),

    ("V16", LEVEL_MULTI_VERB, "PTRANS+ATTEND",
     "Bob drives to the beach and watches the sunset.",
     "A scenic view.", "Bob drives to the beach and watches the sunset."),

    ("V17", LEVEL_MULTI_VERB, "GRASP+ATRANS",
     "David grabs the letter and hands it to Alice.",
     "People exchanging items.", "David grabs the letter and hands it to Alice."),

    ("V18", LEVEL_MULTI_VERB, "SPEAK+MOVE",
     "Sarah shouts at John and waves her arms.",
     "An argument.", "Sarah shouts at John and waves her arms."),

    ("V19", LEVEL_MULTI_VERB, "PTRANS+SPEAK",
     "Alice walks into the room and calls for help.",
     "A person entering a room.", "Alice walks into the room and calls for help."),

    ("V20", LEVEL_MULTI_VERB, "INGEST+PTRANS",
     "Bob drinks water and runs to the finish line.",
     "A runner.", "Bob drinks water and runs to the finish line."),
]


# ═══════════════════════════════════════════════════════════════
#  LEVEL 4 — MULTI-EVENT (20 sentences)
#  2-3 sequential sentences forming a narrative
# ═══════════════════════════════════════════════════════════════

LEVEL_4_TESTS = [
    ("E01", LEVEL_MULTI_EVENT, "ATRANS+ATTEND",
     "John gives Mary a book. Then she reads it quietly.",
     "People with books.", "John gives Mary a book. She reads it quietly."),

    ("E02", LEVEL_MULTI_EVENT, "PTRANS+ATRANS",
     "Alice runs to the store. She buys water and gives it to Bob.",
     "People shopping.", "Alice runs to the store and buys water for Bob."),

    ("E03", LEVEL_MULTI_EVENT, "SPEAK+MBUILD",
     "David tells Sarah about the problem. She thinks about it carefully.",
     "Two people talking.", "David tells Sarah about the problem. She thinks about it."),

    ("E04", LEVEL_MULTI_EVENT, "GRASP+PTRANS",
     "Bob grabs his bag. He walks quickly to the bus stop.",
     "A person rushing.", "Bob grabs his bag and walks to the bus stop."),

    ("E05", LEVEL_MULTI_EVENT, "PROPEL+ATTEND",
     "John kicks the ball toward the goal. Mary watches it go in.",
     "A soccer scene.", "John kicks the ball. Mary watches it score."),

    ("E06", LEVEL_MULTI_EVENT, "INGEST+SPEAK",
     "Alice eats dinner at the table. Later she calls her mother.",
     "A domestic scene.", "Alice eats dinner. She calls her mother."),

    ("E07", LEVEL_MULTI_EVENT, "PTRANS+GRASP+ATRANS",
     "David walks to the office. He picks up the document. Then he gives it to Sarah.",
     "An office scene.", "David walks to the office, picks up the document, and gives it to Sarah."),

    ("E08", LEVEL_MULTI_EVENT, "ATTEND+SPEAK",
     "Mary watches the news on TV. Then she tells Bob about it.",
     "People in a living room.", "Mary watches the news. She tells Bob about it."),

    ("E09", LEVEL_MULTI_EVENT, "MBUILD+SPEAK",
     "The teacher thinks about the lesson. She explains it to the students.",
     "A classroom.", "The teacher thinks about the lesson and explains it."),

    ("E10", LEVEL_MULTI_EVENT, "GRASP+PROPEL",
     "John picks up the stone. He throws it into the river.",
     "A river scene.", "John picks up a stone and throws it into the river."),

    ("E11", LEVEL_MULTI_EVENT, "PTRANS+INGEST",
     "Sarah walks to the restaurant. She orders food and eats slowly.",
     "A restaurant.", "Sarah walks to the restaurant and eats slowly."),

    ("E12", LEVEL_MULTI_EVENT, "ATRANS+ATTEND",
     "Bob sends Alice a photo. She looks at it and smiles.",
     "A messaging scene.", "Bob sends Alice a photo. She looks at it."),

    ("E13", LEVEL_MULTI_EVENT, "MOVE+SPEAK",
     "David raises his hand in class. He asks the teacher a question.",
     "A classroom.", "David raises his hand and asks the teacher a question."),

    ("E14", LEVEL_MULTI_EVENT, "GRASP+PTRANS",
     "Alice catches the ball at the game. She runs to celebrate.",
     "A sports celebration.", "Alice catches the ball and runs to celebrate."),

    ("E15", LEVEL_MULTI_EVENT, "SPEAK+PTRANS",
     "Mary yells to Bob from the window. He runs to the house.",
     "A residential scene.", "Mary yells to Bob. He runs to the house."),

    ("E16", LEVEL_MULTI_EVENT, "INGEST+MBUILD",
     "The student drinks coffee. Then he thinks about the exam.",
     "A study scene.", "The student drinks coffee and thinks about the exam."),

    ("E17", LEVEL_MULTI_EVENT, "PTRANS+ATRANS",
     "John drives to the bank. He deposits money.",
     "A banking scene.", "John drives to the bank and deposits money."),

    ("E18", LEVEL_MULTI_EVENT, "ATTEND+GRASP",
     "Sarah watches the bird in the garden. She reaches out to touch it.",
     "A garden scene.", "Sarah watches the bird and reaches out to touch it."),

    ("E19", LEVEL_MULTI_EVENT, "PROPEL+ATTEND",
     "Bob pushes the door open. He sees a surprise party inside.",
     "A surprise party.", "Bob pushes the door open and sees a surprise party."),

    ("E20", LEVEL_MULTI_EVENT, "SPEAK+ATRANS",
     "David asks Sarah for help. She gives him a pen.",
     "Two people in a room.", "David asks Sarah for help. She gives him a pen."),
]


# ═══════════════════════════════════════════════════════════════
#  LEVEL 5 — COMPLEX (20 sentences)
#  Nested clauses, instrumentals, causal chains, 3+ events
# ═══════════════════════════════════════════════════════════════

LEVEL_5_TESTS = [
    ("C01", LEVEL_COMPLEX, "INSTRUMENTAL",
     "John hit Mary by throwing a stick at her.",
     "An altercation.", "John throws a stick that hits Mary."),

    ("C02", LEVEL_COMPLEX, "MULTI_CHAIN",
     "John gives Mary a book. Then she reads it quietly. Later David tells John the results.",
     "People in a room with books.", "John gives Mary a book. She reads it. David tells John the results."),

    ("C03", LEVEL_COMPLEX, "CAUSAL",
     "Alice runs to the store because she needs food. Then she buys water and gives it to Bob.",
     "People shopping.", "Alice runs to the store for food. She buys water for Bob."),

    ("C04", LEVEL_COMPLEX, "NESTED_MOTIVE",
     "John urgently sends Mary the important document in the office because she needs it for the meeting.",
     "An office scene.", "John urgently sends Mary the document because she needs it for the meeting."),

    ("C05", LEVEL_COMPLEX, "MULTI_CHAIN",
     "David watches the game on TV. He jumps up and shouts when his team scores. Then he calls Sarah to celebrate.",
     "A celebration.", "David watches the game. He jumps and shouts. He calls Sarah."),

    ("C06", LEVEL_COMPLEX, "INSTRUMENTAL",
     "Bob opens the door by pushing the handle down.",
     "A person at a door.", "Bob pushes the handle to open the door."),

    ("C07", LEVEL_COMPLEX, "CAUSAL_CHAIN",
     "Mary sees the fire in the kitchen. She grabs the extinguisher and puts it out. Then she calls the fire department.",
     "A kitchen emergency.", "Mary sees fire. She grabs the extinguisher. She calls the fire department."),

    ("C08", LEVEL_COMPLEX, "NESTED_CLAUSES",
     "The teacher who thinks carefully about the lesson explains it to the students who listen eagerly.",
     "A classroom.", "The teacher explains the lesson. Students listen eagerly."),

    ("C09", LEVEL_COMPLEX, "MULTI_MOTIVE",
     "John gives Sarah the key because she needs to unlock the office so she can retrieve the files.",
     "An office scene.", "John gives Sarah the key to unlock the office for the files."),

    ("C10", LEVEL_COMPLEX, "CAUSAL_CHAIN",
     "Alice hears the alarm. She runs to the exit quickly. Bob grabs her hand and they escape together.",
     "An emergency evacuation.", "Alice hears the alarm. She runs to the exit. Bob grabs her hand."),

    ("C11", LEVEL_COMPLEX, "INSTRUMENTAL",
     "David cuts the paper by using scissors carefully.",
     "A crafting scene.", "David uses scissors to cut the paper carefully."),

    ("C12", LEVEL_COMPLEX, "MULTI_CHAIN",
     "Sarah picks up the phone and calls John. He listens carefully and writes down the address. Then he drives to the location.",
     "A phone conversation.", "Sarah calls John. He writes the address. He drives to the location."),

    ("C13", LEVEL_COMPLEX, "NESTED_TEMPORAL",
     "While Mary reads the book in the library, David quietly walks in and whispers to her about the meeting.",
     "A library scene.", "Mary reads in the library. David walks in and whispers about the meeting."),

    ("C14", LEVEL_COMPLEX, "CAUSAL",
     "Because the alarm rings, John grabs his bag and runs out of the house to the car.",
     "A person rushing.", "The alarm rings. John grabs his bag and runs to the car."),

    ("C15", LEVEL_COMPLEX, "MULTI_AGENT",
     "John throws the ball to Mary. She catches it and kicks it to David. He picks it up and runs home.",
     "Children playing.", "John throws to Mary. She catches and kicks to David. He picks up and runs."),

    ("C16", LEVEL_COMPLEX, "NESTED_MOTIVE",
     "The doctor examines the patient carefully because she suspects an infection so that she can prescribe the right medication.",
     "A medical examination.", "The doctor examines the patient to prescribe the right medication."),

    ("C17", LEVEL_COMPLEX, "MULTI_CHAIN",
     "Bob walks into the cafe. He orders coffee and sits down. A woman walks over and introduces herself.",
     "A cafe scene.", "Bob enters the cafe and orders coffee. A woman introduces herself."),

    ("C18", LEVEL_COMPLEX, "INSTRUMENTAL",
     "Mary breaks the window by hitting it with a hammer to escape the fire.",
     "An emergency.", "Mary hits the window with a hammer to escape the fire."),

    ("C19", LEVEL_COMPLEX, "CAUSAL_CHAIN",
     "John reads the email. He realizes the deadline has changed. He calls his team urgently and tells them to hurry.",
     "An office crisis.", "John reads the email. He realizes the deadline changed. He calls his team."),

    ("C20", LEVEL_COMPLEX, "MULTI_AGENT",
     "Alice cooks dinner in the kitchen while Bob sets the table. Then they eat together and talk about their day.",
     "A domestic evening.", "Alice cooks. Bob sets the table. They eat and talk together."),
]


# ═══════════════════════════════════════════════════════════════
#  COMBINED TEST SUITE — 100 sentences
# ═══════════════════════════════════════════════════════════════

TEST_SUITE_100 = (
    LEVEL_1_TESTS +
    LEVEL_2_TESTS +
    LEVEL_3_TESTS +
    LEVEL_4_TESTS +
    LEVEL_5_TESTS
)

# Lookup tables
TESTS_BY_LEVEL = {
    LEVEL_SIMPLE:      LEVEL_1_TESTS,
    LEVEL_MODERATE:    LEVEL_2_TESTS,
    LEVEL_MULTI_VERB:  LEVEL_3_TESTS,
    LEVEL_MULTI_EVENT: LEVEL_4_TESTS,
    LEVEL_COMPLEX:     LEVEL_5_TESTS,
}

TESTS_BY_ID = {t[0]: t for t in TEST_SUITE_100}


def get_tests(level=None, ids=None, n=None):
    """
    Retrieve test cases with optional filtering.

    Args:
        level: filter by complexity level (e.g. LEVEL_SIMPLE)
        ids:   list of specific test IDs
        n:     max number of tests to return

    Returns:
        list of test tuples
    """
    if ids:
        tests = [TESTS_BY_ID[i] for i in ids if i in TESTS_BY_ID]
    elif level:
        tests = TESTS_BY_LEVEL.get(level, [])
    else:
        tests = list(TEST_SUITE_100)

    if n is not None:
        tests = tests[:n]
    return tests


def print_summary():
    """Print a summary of the test suite."""
    print(f"\n{'='*60}")
    print(f"  SCDG-T2V Test Suite — 100 Sentences")
    print(f"{'='*60}")
    for level_name, tests in TESTS_BY_LEVEL.items():
        print(f"\n  {level_name}: {len(tests)} sentences")
        for t in tests[:3]:
            print(f"    [{t[0]}] {t[3][:65]}{'...' if len(t[3])>65 else ''}")
        if len(tests) > 3:
            print(f"    ... and {len(tests)-3} more")
    print(f"\n  Total: {len(TEST_SUITE_100)} sentences\n")


if __name__ == "__main__":
    print_summary()
