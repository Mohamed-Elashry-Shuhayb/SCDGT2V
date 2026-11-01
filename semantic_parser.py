"""
SCDG-T2V: Semantic Parser Module
=================================
Stage 1 — Deep Semantic Parsing using:
  - Rule-based SRL (ARG0/ARG1/ARG2/ARGM-CAU/ARGM-TMP/ARGM-MNR/ARGM-LOC)
  - Full 11-primitive CD (Conceptual Dependency) primitive detection
  - Temporal connective parsing for multi-event narratives
  - No external model downloads required — pure stdlib + regex NLP
"""

import re
import json
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field


# ─────────────────────────────────────────────
# CD Primitive Taxonomy (Schank 1975, all 11)
# ─────────────────────────────────────────────

CD_PRIMITIVES = {
    "ATRANS": {
        "description": "Transfer of abstract relationship (possession, ownership)",
        "verbs": [
            "give", "gives", "gave", "given",
            "send", "sends", "sent",
            "transfer", "transfers", "transferred",
            "donate", "donates", "donated",
            "lend", "lends", "lent",
            "offer", "offers", "offered",
            "hand", "hands", "handed",
            "deliver", "delivers", "delivered",
            "provide", "provides", "provided",
            "grant", "grants", "granted",
            "sell", "sells", "sold",
            "buy", "buys", "bought",
        ],
    },
    "PTRANS": {
        "description": "Physical transfer / locomotion of an object or person",
        "verbs": [
            "go", "goes", "went",
            "run", "runs", "ran",
            "walk", "walks", "walked",
            "move", "moves", "moved",
            "travel", "travels", "traveled",
            "fly", "flies", "flew",
            "drive", "drives", "drove",
            "carry", "carries", "carried",
            "bring", "brings", "brought",
            "take", "takes", "took",
            "arrive", "arrives", "arrived",
            "leave", "leaves", "left",
            "enter", "enters", "entered",
            "exit", "exits", "exited",
            "jump", "jumps", "jumped",
            "climb", "climbs", "climbed",
            "swim", "swims", "swam",
            "fall", "falls", "fell",
            "drop", "drops", "dropped",
        ],
    },
    "MTRANS": {
        "description": "Transfer of mental information between actors",
        "verbs": [
            "tell", "tells", "told",
            "say", "says", "said",
            "inform", "informs", "informed",
            "explain", "explains", "explained",
            "describe", "describes", "described",
            "communicate", "communicates", "communicated",
            "report", "reports", "reported",
            "announce", "announces", "announced",
            "show", "shows", "showed",
            "teach", "teaches", "taught",
            "warn", "warns", "warned",
            "advise", "advises", "advised",
            "notify", "notifies", "notified",
        ],
    },
    "MBUILD": {
        "description": "Mental construction / cognitive act",
        "verbs": [
            "think", "thinks", "thought",
            "decide", "decides", "decided",
            "imagine", "imagines", "imagined",
            "plan", "plans", "planned",
            "believe", "believes", "believed",
            "consider", "considers", "considered",
            "remember", "remembers", "remembered",
            "forget", "forgets", "forgot",
            "understand", "understands", "understood",
            "know", "knows", "knew",
            "realize", "realizes", "realized",
            "conclude", "concludes", "concluded",
            "dream", "dreams", "dreamed",
        ],
    },
    "PROPEL": {
        "description": "Application of physical force to an object",
        "verbs": [
            "push", "pushes", "pushed",
            "pull", "pulls", "pulled",
            "throw", "throws", "threw",
            "kick", "kicks", "kicked",
            "hit", "hits",
            "strike", "strikes", "struck",
            "punch", "punches", "punched",
            "shoot", "shoots", "shot",
            "launch", "launches", "launched",
            "press", "presses", "pressed",
            "drag", "drags", "dragged",
            "lift", "lifts", "lifted",
        ],
    },
    "MOVE": {
        "description": "Movement of a body part by an actor",
        "verbs": [
            "raise", "raises", "raised",
            "lower", "lowers", "lowered",
            "turn", "turns", "turned",
            "wave", "waves", "waved",
            "nod", "nods", "nodded",
            "shake", "shakes", "shook",
            "bend", "bends", "bent",
            "reach", "reaches", "reached",
            "point", "points", "pointed",
            "gesture", "gestures", "gestured",
            "rotate", "rotates", "rotated",
        ],
    },
    "INGEST": {
        "description": "Taking in a substance (eating, drinking, absorbing)",
        "verbs": [
            "eat", "eats", "ate",
            "drink", "drinks", "drank",
            "consume", "consumes", "consumed",
            "swallow", "swallows", "swallowed",
            "absorb", "absorbs", "absorbed",
            "inhale", "inhales", "inhaled",
            "taste", "tastes", "tasted",
            "chew", "chews", "chewed",
            "sip", "sips", "sipped",
            "bite", "bites", "bit",
        ],
    },
    "EXPEL": {
        "description": "Expelling a substance from the body",
        "verbs": [
            "cry", "cries", "cried",
            "exhale", "exhales", "exhaled",
            "breathe", "breathes", "breathed",
            "spit", "spits",
            "vomit", "vomits", "vomited",
            "bleed", "bleeds", "bled",
            "sweat", "sweats", "sweated",
            "sneeze", "sneezes", "sneezed",
            "cough", "coughs", "coughed",
        ],
    },
    "GRASP": {
        "description": "Physical grasping / manipulation of an object",
        "verbs": [
            "hold", "holds", "held",
            "grab", "grabs", "grabbed",
            "grasp", "grasps", "grasped",
            "clutch", "clutches", "clutched",
            "grip", "grips", "gripped",
            "catch", "catches", "caught",
            "pick", "picks", "picked",
            "seize", "seizes", "seized",
            "touch", "touches", "touched",
            "handle", "handles", "handled",
        ],
    },
    "ATTEND": {
        "description": "Application of a sense organ to a stimulus",
        "verbs": [
            "see", "sees", "saw",
            "look", "looks", "looked",
            "watch", "watches", "watched",
            "hear", "hears", "heard",
            "listen", "listens", "listened",
            "observe", "observes", "observed",
            "notice", "notices", "noticed",
            "feel", "feels", "felt",
            "sense", "senses", "sensed",
            "smell", "smells", "smelled",
            "perceive", "perceives", "perceived",
            "read", "reads",
        ],
    },
    "SPEAK": {
        "description": "Production of sound / vocal utterance",
        "verbs": [
            "speak", "speaks", "spoke",
            "talk", "talks", "talked",
            "shout", "shouts", "shouted",
            "whisper", "whispers", "whispered",
            "call", "calls", "called",
            "yell", "yells", "yelled",
            "ask", "asks", "asked",
            "answer", "answers", "answered",
            "reply", "replies", "replied",
            "sing", "sings", "sang",
            "scream", "screams", "screamed",
            "mumble", "mumbles", "mumbled",
        ],
    },
}

# Build a flat verb → primitive lookup
VERB_TO_PRIMITIVE: Dict[str, str] = {}
for prim, data in CD_PRIMITIVES.items():
    for verb in data["verbs"]:
        VERB_TO_PRIMITIVE[verb.lower()] = prim

# Priority ordering for disambiguation (more specific → higher priority)
PRIMITIVE_PRIORITY = [
    "ATRANS", "MTRANS", "MBUILD", "INGEST", "EXPEL",
    "GRASP", "ATTEND", "SPEAK", "PROPEL", "MOVE", "PTRANS"
]

# Temporal connectives for multi-event parsing
TEMPORAL_CONNECTIVES = [
    "then", "after", "afterwards", "subsequently", "next",
    "before", "first", "finally", "later", "meanwhile",
    "when", "while", "as soon as", "until", "once",
    "and then", "following that", "prior to",
]

# Causal connectives for ARGM-CAU extraction
CAUSAL_CONNECTIVES = [
    "because", "since", "as", "due to", "owing to",
    "so that", "in order to", "therefore", "thus",
    "consequently", "for", "to", "so",
]

# Manner connectives for ARGM-MNR
MANNER_CONNECTIVES = [
    "quickly", "slowly", "carefully", "urgently", "quietly",
    "loudly", "gently", "firmly", "rapidly", "eagerly",
    "reluctantly", "happily", "sadly", "angrily", "nervously",
]

# Location prepositions for ARGM-LOC
LOCATION_PREPS = [
    "in", "at", "on", "near", "beside", "next to", "inside",
    "outside", "above", "below", "under", "over", "across",
    "through", "along", "around", "behind", "between", "among",
]


# ─────────────────────────────────────────────────────────────────────────────
# Verb Decomposition Table
# ─────────────────────────────────────────────────────────────────────────────
# Many surface verbs are not atomic — they express a *causal chain* of CD
# primitives.  Each entry maps a verb lemma to an ordered list of sub-actions.
#
# Each sub-action dict has:
#   primitive     — the CD primitive for this step
#   body_part     — which body part is moved (MOVE primitives only; "" otherwise)
#   instrumental  — True if this step is the *means* by which the next step occurs
#   role_note     — human-readable description of what this step represents
#
# The order of entries is the causal order: step[0] causes step[1] causes …
# ─────────────────────────────────────────────────────────────────────────────

VERB_DECOMPOSITIONS: dict = {
    # ── Throw ───────────────────────────────────────────────────────────────
    # "John throws the stick":
    #   John MOVE arm  →  John PROPEL stick  →  stick PTRANS toward target
    "throw": [
        {"primitive": "MOVE",   "body_part": "arm",  "instrumental": True,
         "role_note": "actor moves arm to initiate throw"},
        {"primitive": "PROPEL", "body_part": "",     "instrumental": True,
         "role_note": "actor applies force to object"},
        {"primitive": "PTRANS", "body_part": "",     "instrumental": False,
         "role_note": "object transfers location toward target"},
    ],
    # ── Kick ────────────────────────────────────────────────────────────────
    # "John kicks the ball":
    #   John MOVE foot  →  John PROPEL ball  →  ball PTRANS toward target
    "kick": [
        {"primitive": "MOVE",   "body_part": "foot", "instrumental": True,
         "role_note": "actor moves foot toward object"},
        {"primitive": "PROPEL", "body_part": "",     "instrumental": True,
         "role_note": "actor applies force to object via foot"},
        {"primitive": "PTRANS", "body_part": "",     "instrumental": False,
         "role_note": "object transfers location"},
    ],
    # ── Hit ─────────────────────────────────────────────────────────────────
    # "John hits Mary":
    #   John MOVE arm/hand  →  John PROPEL (fist/object) into recipient
    "hit": [
        {"primitive": "MOVE",   "body_part": "arm",  "instrumental": True,
         "role_note": "actor moves arm toward target"},
        {"primitive": "PROPEL", "body_part": "",     "instrumental": False,
         "role_note": "force is applied to recipient via body part or object"},
    ],
    # ── Strike / punch ──────────────────────────────────────────────────────
    "strike": [
        {"primitive": "MOVE",   "body_part": "arm",  "instrumental": True,
         "role_note": "actor moves arm toward target"},
        {"primitive": "PROPEL", "body_part": "",     "instrumental": False,
         "role_note": "force applied to recipient"},
    ],
    "punch": [
        {"primitive": "MOVE",   "body_part": "fist", "instrumental": True,
         "role_note": "actor moves fist toward target"},
        {"primitive": "PROPEL", "body_part": "",     "instrumental": False,
         "role_note": "force applied to recipient via fist"},
    ],
    # ── Push ────────────────────────────────────────────────────────────────
    # "John pushes the box":
    #   John MOVE hands  →  John PROPEL box  →  box PTRANS away
    "push": [
        {"primitive": "MOVE",   "body_part": "hands", "instrumental": True,
         "role_note": "actor extends hands toward object"},
        {"primitive": "PROPEL", "body_part": "",      "instrumental": True,
         "role_note": "actor applies forward force to object"},
        {"primitive": "PTRANS", "body_part": "",      "instrumental": False,
         "role_note": "object moves away from actor"},
    ],
    # ── Pull ────────────────────────────────────────────────────────────────
    # "John pulls the rope":
    #   John GRASP rope  →  John MOVE arms  →  rope PTRANS toward actor
    "pull": [
        {"primitive": "GRASP",  "body_part": "",      "instrumental": True,
         "role_note": "actor grasps object"},
        {"primitive": "MOVE",   "body_part": "arms",  "instrumental": True,
         "role_note": "actor moves arms to exert pull"},
        {"primitive": "PTRANS", "body_part": "",      "instrumental": False,
         "role_note": "object transfers location toward actor"},
    ],
    # ── Grab / pick up ──────────────────────────────────────────────────────
    # "John grabs the key":
    #   John MOVE hand  →  John GRASP key
    "grab": [
        {"primitive": "MOVE",  "body_part": "hand", "instrumental": True,
         "role_note": "actor extends hand toward object"},
        {"primitive": "GRASP", "body_part": "",     "instrumental": False,
         "role_note": "actor grasps and secures object"},
    ],
    "pick": [
        {"primitive": "MOVE",  "body_part": "hand", "instrumental": True,
         "role_note": "actor reaches hand toward object"},
        {"primitive": "GRASP", "body_part": "",     "instrumental": False,
         "role_note": "actor grasps object and lifts"},
    ],
    # ── Tell ────────────────────────────────────────────────────────────────
    # "David tells Alice about the meeting":
    #   David SPEAK  →  Alice MTRANS (information received)
    "tell": [
        {"primitive": "SPEAK",  "body_part": "", "instrumental": True,
         "role_note": "actor produces utterance"},
        {"primitive": "MTRANS", "body_part": "", "instrumental": False,
         "role_note": "information transfers to recipient's consciousness"},
    ],
    "say": [
        {"primitive": "SPEAK",  "body_part": "", "instrumental": True,
         "role_note": "actor produces utterance"},
        {"primitive": "MTRANS", "body_part": "", "instrumental": False,
         "role_note": "information transfers to recipient"},
    ],
    "whisper": [
        {"primitive": "SPEAK",  "body_part": "", "instrumental": True,
         "role_note": "actor produces low-volume utterance"},
        {"primitive": "MTRANS", "body_part": "", "instrumental": False,
         "role_note": "information transfers privately to recipient"},
    ],
    "shout": [
        {"primitive": "SPEAK",  "body_part": "", "instrumental": True,
         "role_note": "actor produces high-volume utterance"},
        {"primitive": "MTRANS", "body_part": "", "instrumental": False,
         "role_note": "information transfers forcefully to recipient"},
    ],
    # ── See / look / watch ───────────────────────────────────────────────────
    # "Mary watches the game":
    #   Mary ATTEND eyes to game  →  information MTRANS to consciousness
    "see": [
        {"primitive": "ATTEND", "body_part": "eyes", "instrumental": True,
         "role_note": "actor focuses eyes on stimulus"},
        {"primitive": "MTRANS", "body_part": "",     "instrumental": False,
         "role_note": "visual information transfers to actor's consciousness"},
    ],
    "watch": [
        {"primitive": "ATTEND", "body_part": "eyes", "instrumental": True,
         "role_note": "actor directs sustained visual attention to stimulus"},
        {"primitive": "MTRANS", "body_part": "",     "instrumental": False,
         "role_note": "visual information transfers to actor's consciousness"},
    ],
    "look": [
        {"primitive": "ATTEND", "body_part": "eyes", "instrumental": True,
         "role_note": "actor directs eyes toward stimulus"},
        {"primitive": "MTRANS", "body_part": "",     "instrumental": False,
         "role_note": "visual information received"},
    ],
    # ── Listen / hear ────────────────────────────────────────────────────────
    "listen": [
        {"primitive": "ATTEND", "body_part": "ear", "instrumental": True,
         "role_note": "actor focuses ear on auditory stimulus"},
        {"primitive": "MTRANS", "body_part": "",    "instrumental": False,
         "role_note": "auditory information transfers to actor's consciousness"},
    ],
    "hear": [
        {"primitive": "ATTEND", "body_part": "ear", "instrumental": True,
         "role_note": "actor's ear receives stimulus"},
        {"primitive": "MTRANS", "body_part": "",    "instrumental": False,
         "role_note": "auditory information transfers to consciousness"},
    ],
    # ── Give / send ──────────────────────────────────────────────────────────
    # "John gives Mary a book":
    #   John GRASP book  →  John ATRANS (ownership to Mary)  →  book PTRANS to Mary
    "give": [
        {"primitive": "GRASP",  "body_part": "hand", "instrumental": True,
         "role_note": "actor grasps object to be transferred"},
        {"primitive": "ATRANS", "body_part": "",     "instrumental": True,
         "role_note": "ownership/possession transfers from actor to recipient"},
        {"primitive": "PTRANS", "body_part": "",     "instrumental": False,
         "role_note": "object physically moves from actor to recipient"},
    ],
    "send": [
        {"primitive": "ATRANS", "body_part": "",     "instrumental": True,
         "role_note": "control/possession of object transfers to recipient"},
        {"primitive": "PTRANS", "body_part": "",     "instrumental": False,
         "role_note": "object physically moves toward recipient location"},
    ],
    # ── Eat / drink ──────────────────────────────────────────────────────────
    # "Alice eats the food":
    #   Alice GRASP food  →  Alice MOVE jaw  →  Alice INGEST food
    "eat": [
        {"primitive": "GRASP",  "body_part": "hand", "instrumental": True,
         "role_note": "actor grasps food item"},
        {"primitive": "MOVE",   "body_part": "jaw",  "instrumental": True,
         "role_note": "actor moves jaw (chewing motion)"},
        {"primitive": "INGEST", "body_part": "",     "instrumental": False,
         "role_note": "food is taken into the body"},
    ],
    "drink": [
        {"primitive": "GRASP",  "body_part": "hand", "instrumental": True,
         "role_note": "actor grasps container"},
        {"primitive": "INGEST", "body_part": "",     "instrumental": False,
         "role_note": "liquid is taken into the body"},
    ],
    # ── Run / walk (locomotion with intent) ──────────────────────────────────
    # "Alice runs to the park":
    #   Alice MOVE legs  →  Alice PTRANS to destination
    "run": [
        {"primitive": "MOVE",   "body_part": "legs", "instrumental": True,
         "role_note": "actor moves legs rapidly"},
        {"primitive": "PTRANS", "body_part": "",     "instrumental": False,
         "role_note": "actor's location transfers to destination"},
    ],
    "walk": [
        {"primitive": "MOVE",   "body_part": "legs", "instrumental": True,
         "role_note": "actor moves legs in walking motion"},
        {"primitive": "PTRANS", "body_part": "",     "instrumental": False,
         "role_note": "actor's location transfers to destination"},
    ],
    # ── Wave ─────────────────────────────────────────────────────────────────
    # "Mary waves her hand":
    #   Mary MOVE hand (back and forth)  →  recipient ATTEND motion  →  MTRANS (greeting)
    "wave": [
        {"primitive": "MOVE",   "body_part": "hand", "instrumental": True,
         "role_note": "actor moves hand in waving gesture"},
        {"primitive": "ATTEND", "body_part": "eyes", "instrumental": True,
         "role_note": "recipient's attention is drawn to the gesture"},
        {"primitive": "MTRANS", "body_part": "",     "instrumental": False,
         "role_note": "social signal (greeting) transfers to recipient"},
    ],
}

# Normalise all keys to base form (the parser lemmatises before lookup)
# so inflected forms are handled automatically.  Add explicit inflections
# for irregular verbs that the simple lemmatiser may miss.
_DECOMP_ALIASES = {
    "threw":   "throw",  "thrown":  "throw",
    "kicked":  "kick",   "kicks":   "kick",
    "hit":     "hit",    "hits":    "hit",    "hitting": "hit",
    "struck":  "strike", "strikes": "strike",
    "punched": "punch",  "punches": "punch",
    "pushed":  "push",   "pushes":  "push",
    "pulled":  "pull",   "pulls":   "pull",
    "grabbed": "grab",   "grabs":   "grab",
    "picked":  "pick",   "picks":   "pick",
    "told":    "tell",   "tells":   "tell",
    "said":    "say",    "says":    "say",
    "whispered":"whisper","whispers":"whisper",
    "shouted": "shout",  "shouts":  "shout",
    "saw":     "see",    "seen":    "see",    "sees": "see",
    "watched": "watch",  "watches": "watch",
    "looked":  "look",   "looks":   "look",
    "listened":"listen", "listens": "listen",
    "heard":   "hear",   "hears":   "hear",
    "gave":    "give",   "gives":   "give",   "given": "give",
    "sent":    "send",   "sends":   "send",
    "ate":     "eat",    "eats":    "eat",    "eaten": "eat",
    "drank":   "drink",  "drinks":  "drink",  "drunk": "drink",
    "ran":     "run",    "runs":    "run",
    "walked":  "walk",   "walks":   "walk",
    "waved":   "wave",   "waves":   "wave",
}
for _alias, _base in _DECOMP_ALIASES.items():
    if _alias not in VERB_DECOMPOSITIONS and _base in VERB_DECOMPOSITIONS:
        VERB_DECOMPOSITIONS[_alias] = VERB_DECOMPOSITIONS[_base]


@dataclass
class SRLFrame:
    """Semantic Role Labeling frame for a single predicate."""
    predicate: str
    predicate_lemma: str
    arg0: str = ""          # Proto-Agent (who acts)
    arg1: str = ""          # Proto-Patient (what is acted upon)
    arg2: str = ""          # Beneficiary / Instrument / Endpoint
    argm_cau: str = ""      # Cause / Motive
    argm_tmp: str = ""      # Temporal modifier
    argm_mnr: str = ""      # Manner
    argm_loc: str = ""      # Location
    argm_dir: str = ""      # Direction
    sentence_index: int = 0


@dataclass
class CDFrame:
    """
    Conceptual Dependency frame for one primitive action.

    A single surface verb often decomposes into a causal chain of primitives
    (e.g., "throw" → GRASP → PROPEL → PTRANS).  The causal_chain_index and
    instrumental fields track each frame's position and role within that chain.
    """
    primitive: str
    actor: str = ""
    object: str = ""
    recipient: str = ""
    motive: str = ""
    manner: str = ""
    location: str = ""
    temporal: str = ""
    direction: str = ""
    event_index: int = 0
    confidence: float = 1.0
    raw_predicate: str = ""
    # ── Causal decomposition fields ───────────────────────────────────────
    body_part: str = ""          # For MOVE primitives: which body part moves
    causal_chain_index: int = 0  # Position within the causal chain (0 = first)
    is_instrumental: bool = False  # True if this primitive is means to the next one


@dataclass
class TemporalChain:
    """Ordered sequence of CD frames representing a multi-event narrative."""
    frames: List[CDFrame] = field(default_factory=list)
    connectives: List[str] = field(default_factory=list)   # between frames
    entities: Dict[str, str] = field(default_factory=dict) # entity → type map


class SimpleTokenizer:
    """Lightweight tokenizer with POS-tag approximation using rule-based heuristics."""

    # Common English stopwords
    STOPWORDS = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "need", "dare", "ought",
        "of", "in", "to", "for", "with", "on", "at", "by", "from", "up",
        "about", "into", "through", "during", "it", "its", "itself",
        "this", "that", "these", "those", "i", "me", "my", "myself", "we",
        "our", "you", "your", "he", "him", "his", "she", "her", "they", "them",
        "what", "which", "who", "whom", "how", "very", "just", "also",
    }

    # Common English person names (extended)
    PERSON_NAMES = {
        "john", "mary", "bob", "alice", "david", "sarah", "michael", "emily",
        "james", "emma", "william", "olivia", "noah", "ava", "liam", "sophia",
        "mason", "isabella", "jacob", "mia", "jack", "abigail", "daniel",
        "peter", "anna", "paul", "lisa", "mark", "kate", "tom", "jane",
        "robert", "linda", "richard", "barbara", "charles", "helen", "george",
    }

    def tokenize(self, text: str) -> List[str]:
        return re.findall(r"\b\w+\b|[,;:\.!?]", text.lower())

    def lemmatize(self, word: str) -> str:
        """Rule-based lemmatization for English verbs."""
        w = word.lower()
        # -ing forms
        if w.endswith("ing") and len(w) > 5:
            stem = w[:-3]
            if len(stem) > 1 and stem[-1] == stem[-2] and len(stem) > 3:
                stem = stem[:-1]
            if stem + "e" in VERB_TO_PRIMITIVE:
                return stem + "e"
            if stem in VERB_TO_PRIMITIVE:
                return stem
        # -ed forms
        if w.endswith("ed") and len(w) > 4:
            stem = w[:-2]
            if stem in VERB_TO_PRIMITIVE:
                return stem
            if stem.endswith("i"):
                stem2 = stem[:-1] + "y"
                if stem2 in VERB_TO_PRIMITIVE:
                    return stem2
            stem3 = w[:-1]
            if stem3 in VERB_TO_PRIMITIVE:
                return stem3
        # -s / -es forms
        if w.endswith("ies") and len(w) > 4:
            return w[:-3] + "y"
        if w.endswith("es") and len(w) > 3:
            stem = w[:-2]
            if stem in VERB_TO_PRIMITIVE:
                return stem
        if w.endswith("s") and len(w) > 3:
            return w[:-1]
        return w

    def is_likely_person(self, word: str) -> bool:
        """Heuristic: capitalized word or known name."""
        return word.lower() in self.PERSON_NAMES or (
            word[0].isupper() and word.lower() not in self.STOPWORDS
        )

    def is_likely_place(self, phrase: str) -> bool:
        """Heuristic: preceded by location preposition."""
        for prep in LOCATION_PREPS:
            if phrase.lower().startswith(prep + " "):
                return True
        return False


class SemanticParser:
    """
    Full semantic parsing pipeline:
      1. Sentence segmentation
      2. Verb detection + CD primitive mapping
      3. Rule-based SRL argument extraction
      4. CDFrame construction
      5. Temporal chain assembly
    """

    def __init__(self):
        self.tokenizer = SimpleTokenizer()

    # ── Public API ────────────────────────────────────────────────

    def parse(self, text: str) -> TemporalChain:
        """
        Parse full text into a TemporalChain of CDFrames.

        Each sentence may produce ONE frame (simple verb) or a CAUSAL CHAIN
        of frames (decomposable verb).  Multi-verb sentences (e.g. "John
        grabs the ball and throws it") are split into clauses so that each
        verb produces its own frame chain.

        All frames are flattened into a single ordered list; the
        causal_chain_index field distinguishes frames that come from the
        same surface verb.
        """
        sentences, connectives = self._split_sentences(text)
        frames = []
        all_entities: Dict[str, str] = {}
        event_idx = 0

        for sent in sentences:
            # Split multi-verb clauses within a single sentence
            clauses = self._split_clauses(sent)
            for clause in clauses:
                clause_frames = self._parse_sentence(clause, event_idx)
                for frame in clause_frames:
                    frames.append(frame)
                    for role_val, etype in [
                        (frame.actor,     "Person"),
                        (frame.recipient, "Person"),
                        (frame.object,    "Object"),
                        (frame.location,  "Place"),
                    ]:
                        if role_val and role_val not in all_entities:
                            all_entities[role_val] = etype
                if clause_frames:
                    event_idx += len(clause_frames)

        return TemporalChain(
            frames=frames,
            connectives=connectives,
            entities=all_entities,
        )

    def parse_sentence(self, sentence: str, idx: int = 0) -> Optional[CDFrame]:
        """
        Parse a single sentence.
        Returns the FIRST (or only) CDFrame — used by SRPS evaluation which
        expects a single frame.  Use _parse_sentence() directly for the full
        causal chain.
        """
        frames = self._parse_sentence(sentence, idx)
        return frames[0] if frames else None

    # ── Private helpers ────────────────────────────────────────────

    def _split_sentences(self, text: str) -> Tuple[List[str], List[str]]:
        """Split text at sentence boundaries and temporal connectives."""
        # First split on sentence-ending punctuation
        raw_sents = re.split(r"(?<=[.!?])\s+", text.strip())

        sentences = []
        connectives_found = []

        for sent in raw_sents:
            # Further split on strong temporal connectives
            parts, conns = self._split_on_connectives(sent)
            sentences.extend(parts)
            connectives_found.extend(conns)

        return [s.strip() for s in sentences if s.strip()], connectives_found

    def _split_on_connectives(self, sentence: str) -> Tuple[List[str], List[str]]:
        """Split a sentence on temporal connectives, preserving them."""
        parts = [sentence]
        connectives_found = []

        for conn in sorted(TEMPORAL_CONNECTIVES, key=len, reverse=True):
            pattern = re.compile(
                r"\b" + re.escape(conn) + r"\b", re.IGNORECASE
            )
            new_parts = []
            for part in parts:
                splits = pattern.split(part)
                if len(splits) > 1:
                    for i, sp in enumerate(splits):
                        if sp.strip():
                            new_parts.append(sp.strip())
                        if i < len(splits) - 1:
                            connectives_found.append(conn)
                else:
                    new_parts.append(part)
            parts = new_parts

        return parts, connectives_found

    def _split_clauses(self, sentence: str) -> List[str]:
        """
        Split a single sentence into clauses at coordinating conjunctions
        ('and', 'but', 'or') when there are multiple verbs.

        Only splits if each resulting clause contains at least one known verb.
        This handles sentences like:
          - "John grabs the ball and throws it to Mary."
          - "Alice runs to the park and buys water."
          - "She picks up the key, unlocks the door, and enters the room."

        Returns the original sentence as a single-element list if it cannot
        be meaningfully split.
        """
        sentence = sentence.strip()
        if not sentence:
            return []

        # Count known verbs in the full sentence
        verbs_in_full = self._count_known_verbs(sentence)
        if verbs_in_full <= 1:
            return [sentence]

        # Try splitting on ', and ', ' and ', ', or ', ' or ', ', but ', ' but '
        # Also handle comma-separated verb clauses
        split_patterns = [
            r',\s*and\s+',       # ", and"
            r'\s+and\s+',        # " and "
            r',\s*but\s+',       # ", but"
            r'\s+but\s+',        # " but "
            r',\s*or\s+',        # ", or"
            r'\s+or\s+',         # " or "
        ]

        for pattern in split_patterns:
            parts = re.split(pattern, sentence, flags=re.IGNORECASE)
            if len(parts) <= 1:
                continue

            # Propagate subject to clauses that lack one
            enriched = self._propagate_subject(parts)
            # Verify each clause has at least one verb
            if all(self._count_known_verbs(c) >= 1 for c in enriched):
                return enriched

        # Fallback: try comma-splitting for lists of actions
        if ',' in sentence:
            parts = [p.strip() for p in sentence.split(',') if p.strip()]
            if len(parts) >= 2:
                enriched = self._propagate_subject(parts)
                if all(self._count_known_verbs(c) >= 1 for c in enriched):
                    return enriched

        return [sentence]

    def _count_known_verbs(self, text: str) -> int:
        """Count how many known CD-primitive verbs appear in the text."""
        count = 0
        for word in text.split():
            clean = re.sub(r'[^a-zA-Z]', '', word).lower()
            if not clean:
                continue
            if clean in VERB_TO_PRIMITIVE:
                count += 1
            else:
                lemma = self.tokenizer.lemmatize(clean)
                if lemma in VERB_TO_PRIMITIVE:
                    count += 1
        return count

    def _propagate_subject(self, clauses: List[str]) -> List[str]:
        """
        If a clause starts with a verb (no subject), prepend the subject
        from the first clause.  E.g.:
          ["John grabs the ball", "throws it"] → ["John grabs the ball", "John throws it"]
        """
        if not clauses:
            return clauses

        # Extract subject from the first clause
        first = clauses[0].strip()
        subject = ""
        for word in first.split():
            clean = re.sub(r'[^a-zA-Z]', '', word).lower()
            if clean in VERB_TO_PRIMITIVE or self.tokenizer.lemmatize(clean) in VERB_TO_PRIMITIVE:
                break
            subject += word + " "
        subject = subject.strip()

        if not subject:
            return clauses

        result = [clauses[0]]
        for clause in clauses[1:]:
            clause = clause.strip()
            if not clause:
                continue
            # Check if clause starts with a verb (no subject)
            first_word = clause.split()[0] if clause.split() else ""
            clean_first = re.sub(r'[^a-zA-Z]', '', first_word).lower()
            has_subject = False
            if clean_first:
                if clean_first not in VERB_TO_PRIMITIVE and self.tokenizer.lemmatize(clean_first) not in VERB_TO_PRIMITIVE:
                    has_subject = True
            if not has_subject:
                clause = f"{subject} {clause}"
            result.append(clause)
        return result

    def _parse_sentence(self, sentence: str, idx: int) -> List[CDFrame]:
        """
        Core single-sentence parser.

        Returns a LIST of CDFrames:
          - Exactly one frame  for simple verbs  (e.g. "think", "eat" as atomic)
          - A causal chain     for decomposable verbs (e.g. "throw" → 3 frames)

        All frames in the chain share the same actor/object/recipient/motive/
        location extracted from the sentence.  Each frame carries its own
        primitive, body_part, causal_chain_index, and is_instrumental flag.
        """
        sentence = sentence.strip()
        if not sentence:
            return []

        # 1. Find main verb + base lemma
        verb, lemma, primitive = self._detect_verb_and_primitive(sentence)
        if not verb:
            return []

        # 2. Extract instrumental clause (e.g., "by throwing a stick")
        # Removing it from the sentence so main SRL doesn't get confused
        sent_clean, instr_verb, instr_lemma, instr_obj = self._extract_instrumental(sentence)
        
        # 3. Extract SRL roles for the MAIN action
        srl = self._extract_srl_roles(sent_clean, verb)
        confidence = self._compute_confidence(srl)

        # 4. Build the Causal Chain
        final_frames = []
        
        # 4a. If there is an instrument, build its chain first
        if instr_lemma:
            instr_decomp = VERB_DECOMPOSITIONS.get(instr_lemma)
            if instr_decomp:
                for chain_i, step in enumerate(instr_decomp):
                    frame = CDFrame(
                        primitive         = step["primitive"],
                        actor             = srl.arg0,
                        object            = instr_obj or srl.arg1, # Instrument acts on the stick
                        recipient         = srl.arg2,
                        motive            = srl.argm_cau,
                        manner            = srl.argm_mnr,
                        location          = srl.argm_loc,
                        temporal          = srl.argm_tmp,
                        direction         = srl.argm_dir,
                        event_index       = idx + len(final_frames),
                        confidence        = confidence,
                        raw_predicate     = instr_verb,
                        body_part         = step.get("body_part", ""),
                        causal_chain_index= chain_i,
                        is_instrumental   = True, # Instrument chain is instrumental to main
                    )
                    final_frames.append(frame)

        # 4b. Filter main verb decomposition
        main_decomp = VERB_DECOMPOSITIONS.get(lemma)
        if not main_decomp:
            clean = re.sub(r"[^a-zA-Z]", "", verb).lower()
            main_decomp = VERB_DECOMPOSITIONS.get(clean)

        # 4c. Process Main Verb
        if main_decomp:
            for chain_i, step in enumerate(main_decomp):
                frame = CDFrame(
                    primitive         = step["primitive"],
                    actor             = srl.arg0,
                    object            = srl.arg1,
                    recipient         = srl.arg2,
                    motive            = srl.argm_cau,
                    manner            = srl.argm_mnr,
                    location          = srl.argm_loc,
                    temporal          = srl.argm_tmp,
                    direction         = srl.argm_dir,
                    event_index       = idx + len(final_frames),
                    confidence        = confidence,
                    raw_predicate     = verb,
                    body_part         = step.get("body_part", ""),
                    causal_chain_index= chain_i,
                    is_instrumental   = step.get("instrumental", False),
                )
                final_frames.append(frame)
        else:
            # Fallback for non-decomposable main verb
            frame = CDFrame(
                primitive         = primitive,
                actor             = srl.arg0,
                object            = srl.arg1,
                recipient         = srl.arg2,
                motive            = srl.argm_cau,
                manner            = srl.argm_mnr,
                location          = srl.argm_loc,
                temporal          = srl.argm_tmp,
                direction         = srl.argm_dir,
                event_index       = idx + len(final_frames),
                confidence        = confidence,
                raw_predicate     = verb,
            )
            final_frames.append(frame)

        return final_frames

    def _detect_verb_and_primitive(
        self, sentence: str
    ) -> Tuple[str, str, str]:
        """
        Find the main verb in the sentence and map it to a CD primitive.
        Returns (surface_verb, lemma, primitive) or ('', '', 'UNKNOWN').
        """
        words = sentence.split()
        best_verb, best_lemma, best_primitive = "", "", "UNKNOWN"
        best_priority = len(PRIMITIVE_PRIORITY) + 1

        for word in words:
            clean = re.sub(r"[^a-zA-Z]", "", word).lower()
            if not clean:
                continue
            # Direct lookup
            if clean in VERB_TO_PRIMITIVE:
                prim = VERB_TO_PRIMITIVE[clean]
                priority = PRIMITIVE_PRIORITY.index(prim) if prim in PRIMITIVE_PRIORITY else 99
                if priority < best_priority:
                    best_priority = priority
                    best_verb, best_lemma, best_primitive = word, clean, prim
                continue
            # Lemmatize and try again
            lemma = self.tokenizer.lemmatize(clean)
            if lemma in VERB_TO_PRIMITIVE:
                prim = VERB_TO_PRIMITIVE[lemma]
                priority = PRIMITIVE_PRIORITY.index(prim) if prim in PRIMITIVE_PRIORITY else 99
                if priority < best_priority:
                    best_priority = priority
                    best_verb, best_lemma, best_primitive = word, lemma, prim

        return best_verb, best_lemma, best_primitive

    def _extract_srl_roles(self, sentence: str, main_verb: str) -> SRLFrame:
        """
        Rule-based SRL extraction using syntactic patterns and heuristics.
        Pattern: [ARG0] VERB [ARG2] ARG1 [manner] [location] [cause]
        """
        srl = SRLFrame(predicate=main_verb, predicate_lemma=main_verb)

        # Clean sentence
        sent = sentence.strip().rstrip(".")

        # Find verb position
        verb_pattern = re.compile(
            r"\b" + re.escape(re.sub(r"[^a-zA-Z]", "", main_verb)) + r"\b",
            re.IGNORECASE,
        )
        verb_match = verb_pattern.search(sent)
        if not verb_match:
            return srl

        verb_start = verb_match.start()
        verb_end = verb_match.end()
        pre_verb = sent[:verb_start].strip()
        post_verb = sent[verb_end:].strip()

        # ── ARG0: Subject (pre-verb noun phrase) ─────────────────
        srl.arg0 = self._extract_noun_phrase(pre_verb, role="subject")

        # ── Extract post-verb content ─────────────────────────────
        # Remove causal clause first
        post_clean, srl.argm_cau = self._extract_causal(post_verb)

        # Remove temporal
        post_clean, srl.argm_tmp = self._extract_temporal(post_clean)

        # Remove location
        post_clean, srl.argm_loc = self._extract_location(post_clean)

        # Remove manner adverbs
        post_clean, srl.argm_mnr = self._extract_manner(post_clean)

        # ── ARG2 + ARG1: "to/for PERSON OBJECT" pattern ──────────
        # Pattern: VERB [RECIPIENT] OBJECT
        # e.g., "gives Mary a book" → ARG2=Mary, ARG1=a book
        # Pattern: VERB to/for RECIPIENT OBJECT
        to_for = re.match(
            r"^(to|for)\s+([A-Z][a-z]+|\w+)\s+(.*)", post_clean, re.IGNORECASE
        )
        indirect_direct = re.match(
            r"^([A-Z][a-z]+)\s+(a\s+\w+|an\s+\w+|the\s+\w+|\w+)(.*)$",
            post_clean,
        )

        if to_for:
            srl.arg2 = to_for.group(2).strip()
            srl.arg1 = to_for.group(3).strip()
        elif indirect_direct and self.tokenizer.is_likely_person(
            indirect_direct.group(1)
        ):
            srl.arg2 = indirect_direct.group(1).strip()
            srl.arg1 = (
                indirect_direct.group(2).strip()
                + " "
                + indirect_direct.group(3).strip()
            ).strip()
        else:
            # No recipient — full post_clean is ARG1
            srl.arg1 = post_clean.strip()

        # ── Direction (ARGM-DIR) ──────────────────────────────────
        dir_match = re.search(
            r"\b(toward|towards|away from|into|onto|off|out of|up|down)\b(.{0,30})",
            sent,
            re.IGNORECASE,
        )
        if dir_match:
            srl.argm_dir = dir_match.group(0).strip()

        # Clean up all fields
        srl.arg0 = self._clean_phrase(srl.arg0)
        srl.arg1 = self._clean_phrase(srl.arg1)
        srl.arg2 = self._clean_phrase(srl.arg2)
        srl.argm_cau = self._clean_phrase(srl.argm_cau)
        srl.argm_tmp = self._clean_phrase(srl.argm_tmp)
        srl.argm_loc = self._clean_phrase(srl.argm_loc)
        srl.argm_mnr = self._clean_phrase(srl.argm_mnr)

        return srl

    def _extract_instrumental(self, sentence: str) -> Tuple[str, str, str, str]:
        """
        Extract instrumental 'by [verb]ing [object]' clauses.
        Returns (cleaned_sentence, instr_verb, instr_lemma, instr_obj).
        """
        # Pattern: "by [verb]ing [object]"
        # e.g., "by throwing a stick"
        match = re.search(r"\bby\s+(\w+ing)\b", sentence, re.IGNORECASE)
        if not match:
            return sentence, "", "", ""

        instr_verb = match.group(1)
        # Try to extract the object following the 'by verb-ing'
        obj_match = re.search(
            re.escape(instr_verb) + r"\s+(a\s+\w+|an\s+\w+|the\s+\w+|\w+)",
            sentence,
            re.IGNORECASE,
        )
        instr_obj = obj_match.group(1) if obj_match else ""

        # Remove the 'by ...' part from sentence to avoid duplicate SRL
        cleaned = re.sub(r"\bby\s+.*", "", sentence, flags=re.IGNORECASE).strip()
        
        # Lemmatize instrument verb
        instr_lemma = self.tokenizer.lemmatize(instr_verb)
        
        return cleaned, instr_verb, instr_lemma, instr_obj

    def _extract_noun_phrase(self, text: str, role: str = "generic") -> str:
        """Extract the last noun phrase from text (pre-verb subject)."""
        text = text.strip()
        if not text:
            return ""
        # Take last word group (handles "The tall man" → "The tall man")
        # Remove trailing punctuation
        text = re.sub(r"[,;:]$", "", text).strip()
        return text if text else ""

    def _extract_causal(self, text: str) -> Tuple[str, str]:
        """Extract causal clause and return (remaining, cause)."""
        for conn in sorted(CAUSAL_CONNECTIVES, key=len, reverse=True):
            pattern = re.compile(
                r"\s*\b" + re.escape(conn) + r"\b\s*(.+)$", re.IGNORECASE
            )
            m = pattern.search(text)
            if m:
                cause = m.group(1).strip()
                remaining = text[: m.start()].strip()
                return remaining, cause
        return text, ""

    def _extract_temporal(self, text: str) -> Tuple[str, str]:
        """Extract temporal modifier and return (remaining, temporal)."""
        patterns = [
            r"\b(yesterday|today|tomorrow|now|soon|later|recently|always|never|"
            r"often|sometimes|at \w+|in the \w+|on \w+day|at \d+(?:am|pm)?|"
            r"in the morning|in the evening|at night)\b",
        ]
        for pat in patterns:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                temporal = m.group(0).strip()
                remaining = (text[: m.start()] + text[m.end() :]).strip()
                return remaining, temporal
        return text, ""

    def _extract_location(self, text: str) -> Tuple[str, str]:
        """Extract location phrase and return (remaining, location)."""
        # Match: "in/at/on the X" or "in/at X"
        loc_pattern = re.compile(
            r"\b(in|at|on|near|beside|inside|outside|across|behind|above|below|"
            r"under|over|along|around|between|among)\s+(?:the\s+)?(\w+(?:\s+\w+){0,3})",
            re.IGNORECASE,
        )
        m = loc_pattern.search(text)
        if m:
            location = m.group(0).strip()
            remaining = (text[: m.start()] + text[m.end() :]).strip()
            return remaining, location
        return text, ""

    def _extract_manner(self, text: str) -> Tuple[str, str]:
        """Extract manner adverb and return (remaining, manner)."""
        for adv in MANNER_CONNECTIVES:
            pattern = re.compile(r"\b" + re.escape(adv) + r"\b", re.IGNORECASE)
            m = pattern.search(text)
            if m:
                remaining = (text[: m.start()] + text[m.end() :]).strip()
                return remaining, adv
        return text, ""

    def _clean_phrase(self, phrase: str) -> str:
        """Remove leading articles, strip punctuation, normalize spaces."""
        if not phrase:
            return ""
        phrase = re.sub(r"\s+", " ", phrase).strip()
        phrase = re.sub(r"^(a |an |the )", "", phrase, flags=re.IGNORECASE)
        phrase = phrase.strip(".,;:!? ")
        return phrase

    def _compute_confidence(self, srl: SRLFrame) -> float:
        """Heuristic confidence score based on how many roles were filled."""
        filled = sum(
            1
            for role in [srl.arg0, srl.arg1, srl.arg2, srl.argm_cau]
            if role
        )
        return min(1.0, 0.4 + filled * 0.15)
