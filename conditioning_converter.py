"""
SCDG-T2V: Conditioning Signal Converter
=========================================
Stage 3 — Convert CG chain → conditioning signals:
  - Hierarchical structured prompts (richer than raw input)
  - Layout specifications (bounding box estimates per entity role)
  - Entity embedding vectors (TF-IDF + one-hot role encoding)
  - Frame-level video script with scene descriptions
  - Visual context specifications for each event
  - SRPS (Semantic Role Preservation Score) computation
"""

import math
import json
import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

from conceptual_graph import TemporalCGChain, ConceptualGraph, CD_VISUAL_PROPERTIES
from semantic_parser import CDFrame, TemporalChain, CD_PRIMITIVES


# ─────────────────────────────────────────────────────────────
# Layout Templates per Role
# Defines normalized [x, y, w, h] bounding boxes (0–1 space)
# Origin: top-left corner
# ─────────────────────────────────────────────────────────────

ROLE_LAYOUT_TEMPLATES = {
    "Actor":     {"x": 0.15, "y": 0.20, "w": 0.25, "h": 0.60, "depth": "foreground"},
    "Recipient": {"x": 0.60, "y": 0.20, "w": 0.25, "h": 0.60, "depth": "foreground"},
    "Object":    {"x": 0.37, "y": 0.45, "w": 0.26, "h": 0.35, "depth": "midground"},
    "Location":  {"x": 0.00, "y": 0.00, "w": 1.00, "h": 1.00, "depth": "background"},
    "Motive":    {"x": 0.80, "y": 0.05, "w": 0.18, "h": 0.15, "depth": "overlay"},
    "Action":    {"x": 0.30, "y": 0.30, "w": 0.40, "h": 0.40, "depth": "midground"},
}

# Role weights for SRPS computation
ROLE_WEIGHTS = {
    "actor": 0.35,
    "object": 0.25,
    "recipient": 0.20,
    "motive": 0.10,
    "location": 0.05,
    "manner": 0.05,
}


@dataclass
class LayoutSpec:
    """Bounding box layout specification for one entity in a scene."""
    entity_label: str
    entity_type: str
    role: str
    x: float
    y: float
    w: float
    h: float
    depth: str
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FrameConditioningSignal:
    """All conditioning signals for a single video frame / event."""
    event_index: int
    primitive: str
    structured_prompt: str
    simplified_prompt: str          # Direct natural language summary
    layout: List[LayoutSpec]
    entity_embeddings: Dict[str, np.ndarray]
    visual_properties: Dict[str, Any]
    duration_s: float
    confidence: float


@dataclass
class VideoScript:
    """Complete video script derived from CG chain."""
    title: str
    total_duration_s: float
    frames: List[FrameConditioningSignal]
    entity_map: Dict[str, str]      # label → type
    temporal_connectives: List[str]
    srps_metadata: Dict[str, Any]


class ConditioningConverter:
    """
    Converts a TemporalCGChain into conditioning signals consumable
    by a cross-attention-based diffusion backbone.
    """

    def __init__(self):
        self._vocab: Dict[str, int] = {}
        self._idf: Dict[str, float] = {}
        try:
            self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        except Exception as e:
            print(f"Warning: Could not load SentenceTransformer: {e}")
            self.embedder = None

    # ── Public API ─────────────────────────────────────────────

    def convert(
        self,
        chain: TemporalCGChain,
        enrichments: Optional[List[Dict[str, Any]]] = None,
        unified_enrichment: Optional[Dict[str, Any]] = None
    ) -> VideoScript:
        """Full conversion pipeline."""
        frame_signals = []
        for i, cg in enumerate(chain.cgs):
            enrichment = enrichments[i] if enrichments and i < len(enrichments) else None
            signal = self._convert_single_event(cg, enrichment)
            frame_signals.append(signal)

        if frame_signals:
            # Determine the primary (non-instrumental) action frame
            primary_idx = 0
            for idx, cg in enumerate(chain.cgs):
                is_instr = getattr(cg.frame, "is_instrumental", False)
                if not is_instr:
                    primary_idx = idx
                    break
            else:
                # Fallback to the last frame in the chain
                primary_idx = len(frame_signals) - 1

            # If unified_enrichment is provided, use it for the first frame's structured prompt
            if unified_enrichment and unified_enrichment.get("scene_description"):
                unified_desc = unified_enrichment["scene_description"].strip()
                cam = unified_enrichment.get("camera", {})
                camera = cam.get("type", "medium_shot").replace("_", " ")
                light = unified_enrichment.get("lighting", {})
                lighting = light.get("key", "natural").replace("_", " ")
                
                unified_prompt = f"{unified_desc.rstrip('.')} [{camera}, {lighting} lighting]"
                frame_signals[0].structured_prompt = unified_prompt
                
                # Update visual properties on the first frame
                frame_signals[0].visual_properties["camera"] = cam.get("type", "medium_shot")
                frame_signals[0].visual_properties["camera_movement"] = cam.get("movement", "")
                frame_signals[0].visual_properties["lighting"] = light.get("key", "natural")
            else:
                # If LLM is not used, use the primary frame's prompt for the first frame
                frame_signals[0].structured_prompt = frame_signals[primary_idx].structured_prompt

            # Overwrite layout, entity embeddings, primitive, and visual properties of the first frame with the primary frame's
            frame_signals[0].layout = frame_signals[primary_idx].layout
            frame_signals[0].entity_embeddings = frame_signals[primary_idx].entity_embeddings
            frame_signals[0].primitive = frame_signals[primary_idx].primitive
            frame_signals[0].visual_properties = frame_signals[primary_idx].visual_properties.copy()

        total_duration = sum(s.duration_s for s in frame_signals)
        title = self._generate_title(chain)

        return VideoScript(
            title=title,
            total_duration_s=total_duration,
            frames=frame_signals,
            entity_map=chain.temporal_chain.entities,
            temporal_connectives=chain.temporal_chain.connectives,
            srps_metadata=self._build_srps_metadata(chain),
        )

    def compute_srps(
        self,
        original_frame: CDFrame,
        generated_caption: str,
        parser=None,
    ) -> Dict[str, float]:
        """
        Semantic Role Preservation Score.
        Compares roles in original CDFrame vs. a generated caption's roles.
        Uses cosine similarity on simple bag-of-char embeddings.
        """
        if parser is None:
            from semantic_parser import SemanticParser
            parser = SemanticParser()

        gen_frame = parser.parse_sentence(generated_caption, 0)
        if gen_frame is None:
            return {role: 0.0 for role in ROLE_WEIGHTS}

        role_scores = {}
        for role in ROLE_WEIGHTS:
            orig_val = getattr(original_frame, role, "") or ""
            gen_val  = getattr(gen_frame, role, "")  or ""
            if not orig_val and not gen_val:
                role_scores[role] = 1.0   # both empty → preserved
            elif not orig_val or not gen_val:
                role_scores[role] = 0.0
            else:
                role_scores[role] = self._text_similarity(orig_val, gen_val)

        # Weighted SRPS
        srps = sum(
            ROLE_WEIGHTS[r] * role_scores[r] for r in ROLE_WEIGHTS
        )
        role_scores["SRPS"] = srps
        return role_scores

    # ── Private helpers ─────────────────────────────────────────

    def _convert_single_event(self, cg: ConceptualGraph, enrichment: Optional[Dict[str, Any]] = None) -> FrameConditioningSignal:
        frame = cg.frame
        vis = CD_VISUAL_PROPERTIES.get(frame.primitive, {}).copy()
        
        # Override visual properties with LLM enrichment if available
        if enrichment:
            if enrichment.get("camera"):
                vis["camera"] = enrichment["camera"].get("type", vis.get("camera", "medium_shot"))
                vis["camera_movement"] = enrichment["camera"].get("movement", "")
            if enrichment.get("lighting"):
                vis["lighting"] = enrichment["lighting"].get("key", vis.get("lighting", "natural"))

        structured_prompt = self._build_structured_prompt(frame, enrichment)
        simplified_prompt = self._build_simplified_prompt(frame)
        layout = self._build_layout(cg)
        embeddings = self._build_entity_embeddings(frame)

        return FrameConditioningSignal(
            event_index=frame.event_index,
            primitive=frame.primitive,
            structured_prompt=structured_prompt,
            simplified_prompt=simplified_prompt,
            layout=layout,
            entity_embeddings=embeddings,
            visual_properties=vis,
            duration_s=vis.get("typical_duration_s", 3.0),
            confidence=frame.confidence,
        )

    def _build_structured_prompt(self, frame: CDFrame, enrichment: Optional[Dict[str, Any]] = None) -> str:
        """
        Build a semantically enriched, grammatically correct prompt
        from the CD frame. Uses the raw predicate for natural phrasing
        and appends visual style hints. Uses LLM enrichment if available.
        """
        if enrichment and enrichment.get("scene_description"):
            prompt = enrichment["scene_description"].strip()
            cam = enrichment.get("camera", {})
            camera = cam.get("type", "medium_shot").replace("_", " ")
            light = enrichment.get("lighting", {})
            lighting = light.get("key", "natural").replace("_", " ")
        else:
            prompt = self._build_simplified_prompt(frame)
            vis = CD_VISUAL_PROPERTIES.get(frame.primitive, {})
            camera = vis.get("camera", "medium_shot").replace("_", " ")
            lighting = vis.get("lighting", "natural")

        # Add visual style hints
        prompt = f"{prompt.rstrip('.')} [{camera}, {lighting} lighting]"
        return prompt

    def _build_simplified_prompt(self, frame: CDFrame) -> str:
        """
        Natural language summary suitable for direct model input.
        Constructs a grammatically correct sentence from semantic roles.
        """
        parts = []

        # Subject
        if frame.actor:
            parts.append(frame.actor)

        # Verb
        if frame.raw_predicate:
            parts.append(frame.raw_predicate)
        elif frame.primitive:
            # Fallback: use a readable verb for the primitive
            prim_verbs = {
                "ATRANS": "transfers", "PTRANS": "moves to",
                "MTRANS": "communicates", "MBUILD": "thinks about",
                "PROPEL": "pushes", "MOVE": "moves",
                "INGEST": "consumes", "EXPEL": "expels",
                "GRASP": "grasps", "ATTEND": "observes",
                "SPEAK": "speaks",
            }
            parts.append(prim_verbs.get(frame.primitive, "acts on"))

        # Direct object
        if frame.object:
            parts.append(frame.object)

        # Recipient / indirect object
        if frame.recipient:
            parts.append(f"to {frame.recipient}")

        # Manner
        if frame.manner:
            parts.append(frame.manner)

        # Location
        if frame.location:
            # Location already contains its preposition (e.g. "in the kitchen")
            parts.append(frame.location)

        # Motive
        if frame.motive:
            parts.append(f"because {frame.motive}")

        sentence = " ".join(parts).strip()
        # Capitalize first letter
        if sentence:
            sentence = sentence[0].upper() + sentence[1:]
        # End with period
        if sentence and not sentence.endswith("."):
            sentence += "."
        return sentence

    def _build_layout(self, cg: ConceptualGraph) -> List[LayoutSpec]:
        """Assign bounding box layout dynamically based on action physics."""
        frame = cg.frame
        n_actors = sum(1 for n, d in cg.graph.nodes(data=True) if d.get("node_type") == "Person")

        # Dynamic layout mapping based on primitive and context
        layout_dict = {}

        if frame.primitive == "PTRANS":
            # Trajectory: Actor -> Object(mid-flight) -> Recipient
            layout_dict["Actor"] = {"x": 0.05, "y": 0.20, "w": 0.25, "h": 0.65, "depth": "foreground"}
            layout_dict["Object"] = {"x": 0.40, "y": 0.30, "w": 0.15, "h": 0.15, "depth": "midground"}
            layout_dict["Recipient"] = {"x": 0.70, "y": 0.20, "w": 0.25, "h": 0.65, "depth": "foreground"}
        elif frame.primitive in ("PROPEL", "ATRANS"):
            if n_actors >= 2:
                # Two-shot transfer
                layout_dict["Actor"] = {"x": 0.10, "y": 0.15, "w": 0.30, "h": 0.70, "depth": "foreground"}
                layout_dict["Object"] = {"x": 0.35, "y": 0.40, "w": 0.20, "h": 0.30, "depth": "midground"}
                layout_dict["Recipient"] = {"x": 0.60, "y": 0.15, "w": 0.30, "h": 0.70, "depth": "foreground"}
            else:
                layout_dict["Actor"] = {"x": 0.20, "y": 0.20, "w": 0.30, "h": 0.70, "depth": "foreground"}
                layout_dict["Object"] = {"x": 0.55, "y": 0.40, "w": 0.20, "h": 0.30, "depth": "midground"}
        elif frame.primitive in ("SPEAK", "MTRANS"):
            if n_actors >= 2:
                # Face-to-face dialogue
                layout_dict["Actor"] = {"x": 0.05, "y": 0.10, "w": 0.40, "h": 0.80, "depth": "foreground"}
                layout_dict["Recipient"] = {"x": 0.55, "y": 0.10, "w": 0.40, "h": 0.80, "depth": "foreground"}
            else:
                layout_dict["Actor"] = {"x": 0.30, "y": 0.10, "w": 0.40, "h": 0.80, "depth": "foreground"}
        elif frame.primitive in ("GRASP", "INGEST"):
            # Close up on actor and object
            layout_dict["Actor"] = {"x": 0.15, "y": 0.10, "w": 0.70, "h": 0.80, "depth": "foreground"}
            layout_dict["Object"] = {"x": 0.40, "y": 0.50, "w": 0.20, "h": 0.30, "depth": "foreground"}

        # Static defaults for other roles
        layout_dict["Location"] = {"x": 0.00, "y": 0.00, "w": 1.00, "h": 1.00, "depth": "background"}
        layout_dict["Action"] = {"x": 0.30, "y": 0.30, "w": 0.40, "h": 0.40, "depth": "midground"}
        layout_dict["Motive"] = {"x": 0.80, "y": 0.05, "w": 0.18, "h": 0.15, "depth": "overlay"}

        layout = []
        for node_id, data in cg.graph.nodes(data=True):
            node_type = data.get("node_type", "")
            label = data.get("label", "")

            # Determine role from edges
            role = self._infer_role_from_edges(cg, node_id)
            if not role:
                continue

            template = layout_dict.get(role, ROLE_LAYOUT_TEMPLATES.get(role, ROLE_LAYOUT_TEMPLATES["Object"]))
            layout.append(LayoutSpec(
                entity_label=label,
                entity_type=node_type,
                role=role,
                x=template["x"],
                y=template["y"],
                w=template["w"],
                h=template["h"],
                depth=template["depth"],
                properties={"node_id": node_id},
            ))
        return layout

    def _infer_role_from_edges(
        self, cg: ConceptualGraph, node_id: str
    ) -> Optional[str]:
        """Determine a node's visual role from its edge relations."""
        # Check outgoing edges (node → action)
        for _, tgt, data in cg.graph.out_edges(node_id, data=True):
            rel = data.get("relation", "")
            if rel == "Agent":
                return "Actor"
            if rel == "Cause":
                return "Motive"
            if rel == "Manner":
                return "Manner"

        # Check incoming edges (action → node)
        for src, _, data in cg.graph.in_edges(node_id, data=True):
            rel = data.get("relation", "")
            if rel == "Theme":
                return "Object"
            if rel == "Recipient":
                return "Recipient"
            if rel == "Location":
                return "Location"

        node_type = cg.graph.nodes[node_id].get("node_type", "")
        if node_type == "Action":
            return "Action"
        return None

    def _build_entity_embeddings(
        self, frame: CDFrame
    ) -> Dict[str, np.ndarray]:
        """
        Build semantic entity embeddings using:
        - SentenceTransformer semantic features (dim=384)
        - One-hot role encoding (dim=6)
        - CD Primitive encoding (dim=11)
        Combined into a 401-dim vector per entity.
        """
        roles = {
            "actor":     frame.actor,
            "object":    frame.object,
            "recipient": frame.recipient,
            "motive":    frame.motive,
            "location":  frame.location,
            "manner":    frame.manner,
        }
        role_names = list(roles.keys())
        embeddings = {}

        for i, (role_name, text) in enumerate(roles.items()):
            if not text:
                continue
            
            # Semantic features (dim=384)
            if self.embedder:
                # Contextualize the entity with its role
                prompt = f"{text} as the {role_name} in {frame.raw_predicate or frame.primitive}"
                semantic_vec = self.embedder.encode(prompt)
            else:
                semantic_vec = np.zeros(384)
                
            # One-hot role encoding (dim=6)
            role_vec = np.zeros(6)
            role_vec[i] = 1.0
            
            # Primitive encoding (dim=11)
            prim_vec = self._primitive_vector(frame.primitive)
            
            # Combine: 384 + 6 + 11 = 401 dims
            combined = np.concatenate([semantic_vec, role_vec, prim_vec])
            embeddings[f"{role_name}:{text}"] = combined

        return embeddings

    def _primitive_vector(self, primitive: str) -> np.ndarray:
        """One-hot encoding of CD primitive."""
        prim_list = list(CD_PRIMITIVES.keys())
        vec = np.zeros(len(prim_list))
        if primitive in prim_list:
            vec[prim_list.index(primitive)] = 1.0
        return vec

    def _text_similarity(self, a: str, b: str) -> float:
        """Cosine similarity between semantic vectors of two strings."""
        if not a and not b: return 1.0
        if not a or not b: return 0.0
        
        if self.embedder:
            va = self.embedder.encode(a).reshape(1, -1)
            vb = self.embedder.encode(b).reshape(1, -1)
        else:
            va = np.zeros((1, 384))
            vb = np.zeros((1, 384))
            
        sim = cosine_similarity(va, vb)[0][0]
        return float(np.clip(sim, 0.0, 1.0))

    def _generate_title(self, chain: TemporalCGChain) -> str:
        """Generate a descriptive title for the video."""
        if not chain.cgs:
            return "Generated Video"
        first = chain.cgs[0].frame
        parts = [p for p in [first.actor, first.raw_predicate, first.object] if p]
        title = " ".join(parts).title()
        if len(chain.cgs) > 1:
            title += f" (and {len(chain.cgs) - 1} more event{'s' if len(chain.cgs) > 2 else ''})"
        return title

    def _build_srps_metadata(self, chain: TemporalCGChain) -> Dict[str, Any]:
        """Build metadata needed for SRPS evaluation at inference time."""
        return {
            "reference_roles": [
                {
                    "event_index": cg.frame.event_index,
                    "primitive": cg.frame.primitive,
                    "actor": cg.frame.actor,
                    "object": cg.frame.object,
                    "recipient": cg.frame.recipient,
                    "motive": cg.frame.motive,
                    "location": cg.frame.location,
                    "manner": cg.frame.manner,
                    "role_weights": ROLE_WEIGHTS,
                }
                for cg in chain.cgs
            ]
        }
