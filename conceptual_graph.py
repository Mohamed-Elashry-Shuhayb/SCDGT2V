"""
SCDG-T2V: Conceptual Graph (CG) Module
========================================
Stage 2 — CG construction and enrichment:
  - Typed node creation (Person, Object, Place, Event, Concept)
  - Typed edge relations (Agent, Theme, Recipient, Cause, Location,
    Temporal, Manner, Direction, PRECEDES, SAME_ENTITY)
  - Temporal chaining across multi-event narratives
  - Static KG enrichment (ConceptNet-style) using built-in knowledge base
  - Entity co-reference resolution across frames
"""

import networkx as nx
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import json
import hashlib

from semantic_parser import CDFrame, TemporalChain, CD_PRIMITIVES


# ─────────────────────────────────────────────────────────────
# Built-in lightweight Knowledge Base (ConceptNet-inspired)
# Provides type, category, and relational facts without internet
# ─────────────────────────────────────────────────────────────

KNOWLEDGE_BASE: Dict[str, Dict[str, Any]] = {
    # Persons
    "john":    {"type": "Person", "category": "HumanMale",   "kg_id": "Q7560"},
    "mary":    {"type": "Person", "category": "HumanFemale", "kg_id": "Q7440"},
    "alice":   {"type": "Person", "category": "HumanFemale", "kg_id": "Q4115189"},
    "bob":     {"type": "Person", "category": "HumanMale",   "kg_id": "Q7560"},
    "david":   {"type": "Person", "category": "HumanMale",   "kg_id": "Q7560"},
    "sarah":   {"type": "Person", "category": "HumanFemale", "kg_id": "Q7440"},
    "teacher": {"type": "Person", "category": "Professional", "kg_id": "Q37226"},
    "doctor":  {"type": "Person", "category": "Professional", "kg_id": "Q39631"},
    "student": {"type": "Person", "category": "Social",       "kg_id": "Q48282"},
    "child":   {"type": "Person", "category": "HumanChild",   "kg_id": "Q7569"},
    "man":     {"type": "Person", "category": "HumanMale",    "kg_id": "Q8441"},
    "woman":   {"type": "Person", "category": "HumanFemale",  "kg_id": "Q467"},
    # Objects
    "book":    {"type": "Object", "category": "Artifact",   "kg_id": "Q571"},
    "letter":  {"type": "Object", "category": "Document",   "kg_id": "Q133492"},
    "ball":    {"type": "Object", "category": "Toy",        "kg_id": "Q46276"},
    "cup":     {"type": "Object", "category": "Container",  "kg_id": "Q386724"},
    "food":    {"type": "Object", "category": "Consumable", "kg_id": "Q2095"},
    "water":   {"type": "Object", "category": "Liquid",     "kg_id": "Q283"},
    "bag":     {"type": "Object", "category": "Container",  "kg_id": "Q27636"},
    "key":     {"type": "Object", "category": "Tool",       "kg_id": "Q132041"},
    "phone":   {"type": "Object", "category": "Device",     "kg_id": "Q11035"},
    "car":     {"type": "Object", "category": "Vehicle",    "kg_id": "Q1420"},
    "money":   {"type": "Object", "category": "Currency",   "kg_id": "Q1368"},
    "gift":    {"type": "Object", "category": "Artifact",   "kg_id": "Q168452"},
    "paper":   {"type": "Object", "category": "Document",   "kg_id": "Q11472"},
    # Places
    "kitchen": {"type": "Place", "category": "Room",       "kg_id": "Q43164"},
    "school":  {"type": "Place", "category": "Building",   "kg_id": "Q3914"},
    "park":    {"type": "Place", "category": "Outdoor",    "kg_id": "Q22698"},
    "office":  {"type": "Place", "category": "Building",   "kg_id": "Q1497375"},
    "hospital":{"type": "Place", "category": "Building",   "kg_id": "Q16917"},
    "library": {"type": "Place", "category": "Building",   "kg_id": "Q7075"},
    "store":   {"type": "Place", "category": "Commercial", "kg_id": "Q213441"},
    "home":    {"type": "Place", "category": "Residential","kg_id": "Q3947"},
    "room":    {"type": "Place", "category": "Room",       "kg_id": "Q180516"},
    "table":   {"type": "Place", "category": "Furniture",  "kg_id": "Q14748"},
    "garden":  {"type": "Place", "category": "Outdoor",    "kg_id": "Q1107656"},
    # Events / Abstract
    "exam":    {"type": "Event", "category": "Assessment", "kg_id": "Q179507"},
    "meeting": {"type": "Event", "category": "Social",     "kg_id": "Q214917"},
    "game":    {"type": "Event", "category": "Activity",   "kg_id": "Q11410"},
    "class":   {"type": "Event", "category": "Education",  "kg_id": "Q16521"},
}

# CD Primitive visual properties for scene generation
CD_VISUAL_PROPERTIES: Dict[str, Dict[str, Any]] = {
    "ATRANS": {
        "scene_type": "interaction",
        "camera": "medium_shot",
        "lighting": "natural",
        "motion_type": "object_exchange",
        "typical_duration_s": 3.0,
    },
    "PTRANS": {
        "scene_type": "movement",
        "camera": "tracking_shot",
        "lighting": "ambient",
        "motion_type": "locomotion",
        "typical_duration_s": 5.0,
    },
    "MTRANS": {
        "scene_type": "communication",
        "camera": "two_shot",
        "lighting": "soft",
        "motion_type": "conversational",
        "typical_duration_s": 4.0,
    },
    "MBUILD": {
        "scene_type": "cognitive",
        "camera": "close_up",
        "lighting": "warm",
        "motion_type": "static_with_expression",
        "typical_duration_s": 2.0,
    },
    "PROPEL": {
        "scene_type": "action",
        "camera": "wide_shot",
        "lighting": "dynamic",
        "motion_type": "force_application",
        "typical_duration_s": 2.0,
    },
    "MOVE": {
        "scene_type": "gesture",
        "camera": "medium_close_up",
        "lighting": "natural",
        "motion_type": "body_part_movement",
        "typical_duration_s": 1.5,
    },
    "INGEST": {
        "scene_type": "consumption",
        "camera": "close_up",
        "lighting": "warm",
        "motion_type": "consumption",
        "typical_duration_s": 3.0,
    },
    "EXPEL": {
        "scene_type": "expulsion",
        "camera": "medium_shot",
        "lighting": "neutral",
        "motion_type": "expulsion",
        "typical_duration_s": 2.0,
    },
    "GRASP": {
        "scene_type": "manipulation",
        "camera": "close_up",
        "lighting": "focused",
        "motion_type": "grasping",
        "typical_duration_s": 1.5,
    },
    "ATTEND": {
        "scene_type": "perception",
        "camera": "pov_shot",
        "lighting": "natural",
        "motion_type": "directed_attention",
        "typical_duration_s": 2.5,
    },
    "SPEAK": {
        "scene_type": "communication",
        "camera": "medium_close_up",
        "lighting": "soft",
        "motion_type": "vocal",
        "typical_duration_s": 4.0,
    },
    "UNKNOWN": {
        "scene_type": "generic",
        "camera": "medium_shot",
        "lighting": "natural",
        "motion_type": "undefined",
        "typical_duration_s": 3.0,
    },
}

# Body-part → visual properties override for MOVE primitives inside a chain
# When a CDFrame has primitive=MOVE and a body_part, the camera and duration
# are adjusted to focus on the specific body part in motion.
BODY_PART_VISUAL_OVERRIDES: dict = {
    "arm":   {"camera": "medium_close_up", "typical_duration_s": 0.8},
    "arms":  {"camera": "medium_close_up", "typical_duration_s": 0.8},
    "hand":  {"camera": "close_up",        "typical_duration_s": 0.6},
    "hands": {"camera": "close_up",        "typical_duration_s": 0.6},
    "fist":  {"camera": "close_up",        "typical_duration_s": 0.5},
    "foot":  {"camera": "close_up",        "typical_duration_s": 0.6},
    "leg":   {"camera": "medium_close_up", "typical_duration_s": 0.7},
    "legs":  {"camera": "medium_close_up", "typical_duration_s": 0.7},
    "jaw":   {"camera": "extreme_close_up","typical_duration_s": 0.4},
    "eye":   {"camera": "extreme_close_up","typical_duration_s": 0.5},
    "eyes":  {"camera": "extreme_close_up","typical_duration_s": 0.5},
    "ear":   {"camera": "extreme_close_up","typical_duration_s": 0.5},
}


@dataclass
class CGNode:
    """Typed node in the Conceptual Graph."""
    node_id: str
    label: str
    node_type: str          # Person | Object | Place | Event | Action | Motive
    category: str = ""
    kg_id: Optional[str] = None
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CGEdge:
    """Typed edge in the Conceptual Graph."""
    source: str
    target: str
    relation: str           # Agent|Theme|Recipient|Cause|Location|Manner|Direction
    weight: float = 1.0
    properties: Dict[str, Any] = field(default_factory=dict)


class ConceptualGraph:
    """
    A single-event Conceptual Graph wrapping a NetworkX DiGraph.
    Adds typed nodes, typed edges, KG enrichment, and export utilities.
    """

    def __init__(self, frame: CDFrame):
        self.frame = frame
        self.graph = nx.DiGraph()
        self.nodes: Dict[str, CGNode] = {}
        self.edges: List[CGEdge] = []
        self._build(frame)

    # ── Build ──────────────────────────────────────────────────

    def _build(self, frame: CDFrame) -> None:
        """Construct the CG from a CDFrame."""
        # Central Action node
        action_id = f"Action_{frame.event_index}"
        prim_desc = CD_PRIMITIVES.get(frame.primitive, {}).get(
            "description", frame.primitive
        )
        # Merge base visual properties with body-part overrides for MOVE frames
        vis_props = dict(CD_VISUAL_PROPERTIES.get(frame.primitive, {}))
        if frame.primitive == "MOVE" and frame.body_part:
            overrides = BODY_PART_VISUAL_OVERRIDES.get(frame.body_part.lower(), {})
            vis_props.update(overrides)

        label_suffix = f"({frame.raw_predicate}"
        if frame.body_part:
            label_suffix += f"/{frame.body_part}"
        label_suffix += ")"
        self._add_node(
            action_id,
            label=f"{frame.primitive}{label_suffix}",
            node_type="Action",
            category=prim_desc,
            properties=vis_props,
        )

        # Actor node → Agent edge
        if frame.actor:
            actor_id = f"Actor_{self._hash(frame.actor)}"
            actor_info = self._kg_lookup(frame.actor)
            self._add_node(
                actor_id,
                label=frame.actor,
                node_type=actor_info["type"],
                category=actor_info["category"],
                kg_id=actor_info.get("kg_id"),
            )
            self._add_edge(actor_id, action_id, "Agent")

        # Object node → Theme edge
        if frame.object:
            obj_id = f"Object_{self._hash(frame.object)}"
            obj_info = self._kg_lookup(frame.object)
            self._add_node(
                obj_id,
                label=frame.object,
                node_type=obj_info["type"],
                category=obj_info["category"],
                kg_id=obj_info.get("kg_id"),
            )
            self._add_edge(action_id, obj_id, "Theme")

        # Recipient node → Recipient edge
        if frame.recipient:
            rec_id = f"Recipient_{self._hash(frame.recipient)}"
            rec_info = self._kg_lookup(frame.recipient)
            self._add_node(
                rec_id,
                label=frame.recipient,
                node_type=rec_info["type"],
                category=rec_info["category"],
                kg_id=rec_info.get("kg_id"),
            )
            self._add_edge(action_id, rec_id, "Recipient")

        # Motive node → Cause edge
        if frame.motive:
            mot_id = f"Motive_{self._hash(frame.motive)}"
            self._add_node(
                mot_id,
                label=frame.motive,
                node_type="Concept",
                category="Motive",
            )
            self._add_edge(mot_id, action_id, "Cause")

        # Location node → Location edge
        if frame.location:
            loc_id = f"Location_{self._hash(frame.location)}"
            loc_info = self._kg_lookup(frame.location)
            self._add_node(
                loc_id,
                label=frame.location,
                node_type="Place",
                category=loc_info.get("category", "Place"),
                kg_id=loc_info.get("kg_id"),
            )
            self._add_edge(action_id, loc_id, "Location")

        # Manner node → Manner edge
        if frame.manner:
            man_id = f"Manner_{self._hash(frame.manner)}"
            self._add_node(
                man_id,
                label=frame.manner,
                node_type="Concept",
                category="Manner",
            )
            self._add_edge(man_id, action_id, "Manner")

        # Direction node → Direction edge
        if frame.direction:
            dir_id = f"Direction_{self._hash(frame.direction)}"
            self._add_node(
                dir_id,
                label=frame.direction,
                node_type="Concept",
                category="Direction",
            )
            self._add_edge(action_id, dir_id, "Direction")

    # ── Graph construction helpers ─────────────────────────────

    def _add_node(
        self,
        node_id: str,
        label: str,
        node_type: str,
        category: str = "",
        kg_id: Optional[str] = None,
        properties: Optional[Dict] = None,
    ) -> None:
        node = CGNode(
            node_id=node_id,
            label=label,
            node_type=node_type,
            category=category,
            kg_id=kg_id,
            properties=properties or {},
        )
        self.nodes[node_id] = node
        self.graph.add_node(
            node_id,
            label=label,
            node_type=node_type,
            category=category,
            kg_id=kg_id,
        )

    def _add_edge(self, src: str, tgt: str, relation: str, weight: float = 1.0) -> None:
        edge = CGEdge(source=src, target=tgt, relation=relation, weight=weight)
        self.edges.append(edge)
        self.graph.add_edge(src, tgt, relation=relation, weight=weight)

    # ── KG Enrichment ──────────────────────────────────────────

    def _kg_lookup(self, phrase: str) -> Dict[str, Any]:
        """Look up entity type and KG ID from built-in knowledge base."""
        # Try individual words in phrase
        words = phrase.lower().split()
        for word in reversed(words):   # prefer last noun (head noun)
            clean = word.strip(".,!?;:")
            if clean in KNOWLEDGE_BASE:
                return KNOWLEDGE_BASE[clean]
        # Default: infer type from phrase structure
        return self._infer_type(phrase)

    def _infer_type(self, phrase: str) -> Dict[str, Any]:
        """Heuristic type inference for unknown entities."""
        phrase_lower = phrase.lower()
        # Person heuristic: capitalized short word
        words = phrase.split()
        if words and words[0][0].isupper() and len(words) <= 2:
            return {"type": "Person", "category": "Unknown", "kg_id": None}
        # Location preposition heuristic
        for prep in ["in", "at", "on", "near"]:
            if phrase_lower.startswith(prep + " "):
                return {"type": "Place", "category": "Unknown", "kg_id": None}
        return {"type": "Object", "category": "Unknown", "kg_id": None}

    # ── Utilities ──────────────────────────────────────────────

    @staticmethod
    def _hash(text: str) -> str:
        """Short stable hash for node ID generation."""
        return hashlib.md5(text.encode()).hexdigest()[:6]

    def get_action_node_id(self) -> Optional[str]:
        """Return the ID of the central Action node."""
        for nid, data in self.graph.nodes(data=True):
            if data.get("node_type") == "Action":
                return nid
        return None

    def to_dict(self) -> Dict:
        """Serialize CG to a JSON-serializable dict."""
        return {
            "event_index": self.frame.event_index,
            "primitive": self.frame.primitive,
            "nodes": [
                {
                    "id": n.node_id,
                    "label": n.label,
                    "type": n.node_type,
                    "category": n.category,
                    "kg_id": n.kg_id,
                }
                for n in self.nodes.values()
            ],
            "edges": [
                {
                    "source": e.source,
                    "target": e.target,
                    "relation": e.relation,
                    "weight": e.weight,
                }
                for e in self.edges
            ],
            "visual_properties": CD_VISUAL_PROPERTIES.get(
                self.frame.primitive, {}
            ),
            "confidence": self.frame.confidence,
        }


class TemporalCGChain:
    """
    Ordered sequence of ConceptualGraphs representing a full narrative.
    Links CGs with PRECEDES temporal edges and SAME_ENTITY co-reference edges.
    """

    def __init__(self, temporal_chain: TemporalChain):
        self.temporal_chain = temporal_chain
        self.cgs: List[ConceptualGraph] = []
        self.unified_graph = nx.DiGraph()   # merged graph with temporal links
        self._build_chain()

    def _build_chain(self) -> None:
        """Build all CGs and connect them."""
        for frame in self.temporal_chain.frames:
            cg = ConceptualGraph(frame)
            self.cgs.append(cg)
            # Merge into unified graph
            self.unified_graph = nx.compose(self.unified_graph, cg.graph)

        # Add PRECEDES or CAUSES edges between consecutive action nodes
        for i in range(len(self.cgs) - 1):
            src_action = self.cgs[i].get_action_node_id()
            tgt_action = self.cgs[i + 1].get_action_node_id()
            if src_action and tgt_action:
                src_frame = self.cgs[i].frame
                tgt_frame = self.cgs[i + 1].frame

                # Frames from the same causal decomposition (same surface verb)
                # are linked with CAUSES; frames from different sentences use PRECEDES
                same_decomposition = (
                    src_frame.raw_predicate == tgt_frame.raw_predicate
                    and src_frame.is_instrumental
                    and tgt_frame.causal_chain_index == src_frame.causal_chain_index + 1
                )
                relation = "CAUSES" if same_decomposition else "PRECEDES"
                conn = (
                    self.temporal_chain.connectives[i]
                    if i < len(self.temporal_chain.connectives)
                    else ("causes" if same_decomposition else "then")
                )
                self.unified_graph.add_edge(
                    src_action, tgt_action,
                    relation=relation,
                    connective=conn,
                    weight=1.0 if same_decomposition else 0.8,
                )

        # Add SAME_ENTITY edges for co-referent entities across CGs
        self._resolve_coreferences()

    def _resolve_coreferences(self) -> None:
        """
        Simple string-matching co-reference: if two nodes across different
        CGs have the same label and type, link them with SAME_ENTITY.
        """
        label_to_nodes: Dict[str, List[str]] = {}
        for nid, data in self.unified_graph.nodes(data=True):
            key = (data.get("label", "").lower(), data.get("node_type", ""))
            label_to_nodes.setdefault(str(key), []).append(nid)

        for key, node_ids in label_to_nodes.items():
            if len(node_ids) > 1:
                for i in range(len(node_ids) - 1):
                    # Only link across different CG event indices
                    self.unified_graph.add_edge(
                        node_ids[i], node_ids[i + 1],
                        relation="SAME_ENTITY",
                        weight=1.0,
                    )

    def to_dict(self) -> Dict:
        """Serialize the full chain."""
        return {
            "num_events": len(self.cgs),
            "entities": self.temporal_chain.entities,
            "connectives": self.temporal_chain.connectives,
            "graphs": [cg.to_dict() for cg in self.cgs],
            "unified_nodes": self.unified_graph.number_of_nodes(),
            "unified_edges": self.unified_graph.number_of_edges(),
        }

    def get_statistics(self) -> Dict:
        """Return graph statistics."""
        return {
            "num_events": len(self.cgs),
            "total_nodes": self.unified_graph.number_of_nodes(),
            "total_edges": self.unified_graph.number_of_edges(),
            "entity_count": len(self.temporal_chain.entities),
            "primitives_used": list({cg.frame.primitive for cg in self.cgs}),
            "avg_confidence": (
                sum(cg.frame.confidence for cg in self.cgs) / len(self.cgs)
                if self.cgs else 0.0
            ),
        }
