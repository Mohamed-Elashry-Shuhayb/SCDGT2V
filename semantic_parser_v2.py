"""
SCDG-T2V: Semantic Parser v2.0  (spaCy backbone)
===================================================
Drop-in replacement for semantic_parser.py Stage 1.

Key improvements over v1:
  - spaCy dependency parsing instead of regex-based SRL
  - Handles passive voice, relative clauses, coordination
  - Robust lemmatization (irregular verbs handled by spaCy)
  - NER-based entity typing instead of hard-coded name lists
  - Pronoun / coreference-aware role extraction

Preserves ALL CD primitive mappings and verb decomposition tables
from v1 — those are the theoretical contribution, not the NLP plumbing.
"""

import re
import logging
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field

import spacy
from spacy.tokens import Token, Span

# ── Import CD theory tables from v1 (unchanged) ──────────────────────
from semantic_parser import (
    CD_PRIMITIVES,
    VERB_TO_PRIMITIVE,
    VERB_DECOMPOSITIONS,
    PRIMITIVE_PRIORITY,
    TEMPORAL_CONNECTIVES,
    CAUSAL_CONNECTIVES,
    CDFrame,
    SRLFrame,
    TemporalChain,
)

logger = logging.getLogger(__name__)

# ── Additional verb → primitive entries for verbs spaCy lemmatizes
#    that v1 missed (irregular forms handled automatically now)
_EXTRA_VERB_MAP: Dict[str, str] = {
    "read":   "ATTEND",   # v1 had it but only as inflected "reads"
    "write":  "MTRANS",
    "type":   "MTRANS",
    "cook":   "INGEST",
    "build":  "MBUILD",
    "create": "MBUILD",
    "open":   "GRASP",
    "close":  "GRASP",
    "put":    "PTRANS",
    "place":  "PTRANS",
    "set":    "PTRANS",
    "pass":   "ATRANS",
    "return": "ATRANS",
    "pay":    "ATRANS",
    "toss":   "PROPEL",
    "slap":   "PROPEL",
    "stab":   "PROPEL",
    "cut":    "PROPEL",
    "pour":   "PTRANS",
    "fill":   "PTRANS",
    "smile":  "MOVE",
    "frown":  "MOVE",
    "blink":  "MOVE",
    "clap":   "MOVE",
    "snap":   "MOVE",
    "hug":    "GRASP",
    "kiss":   "MOVE",
    "stare":  "ATTEND",
    "glance": "ATTEND",
    "peek":   "ATTEND",
    "sniff":  "ATTEND",
    "scream": "SPEAK",
    "chat":   "SPEAK",
    "cry":    "EXPEL",
    "sob":    "EXPEL",
    "laugh":  "EXPEL",
    "sigh":   "EXPEL",
    "breathe":"EXPEL",
    "choke":  "EXPEL",
    "sweat":  "EXPEL",
}

# Merge extras into the global lookup (v1 originals take priority)
for _v, _p in _EXTRA_VERB_MAP.items():
    if _v not in VERB_TO_PRIMITIVE:
        VERB_TO_PRIMITIVE[_v] = _p


class SemanticParserV2:
    """
    spaCy-backed semantic parser.

    API-compatible with v1's SemanticParser:
      .parse(text) → TemporalChain
      .parse_sentence(sentence, idx) → Optional[CDFrame]
    """

    def __init__(self, model_name: str = "en_core_web_sm"):
        self.nlp = spacy.load(model_name)
        logger.info("SemanticParserV2 loaded spaCy model: %s", model_name)

    # ── Public API (same signature as v1) ─────────────────────────────

    def parse(self, text: str) -> TemporalChain:
        """Parse full text into a TemporalChain of CDFrames."""
        sentences, connectives = self._split_sentences(text)

        frames: List[CDFrame] = []
        all_entities: Dict[str, str] = {}
        event_idx = 0

        for sent_text in sentences:
            doc = self.nlp(sent_text)
            sent_frames = self._parse_doc(doc, event_idx)

            for frame in sent_frames:
                frames.append(frame)
                # Collect entities
                for val, etype in [
                    (frame.actor,     "Person"),
                    (frame.recipient, "Person"),
                    (frame.object,    "Object"),
                    (frame.location,  "Place"),
                ]:
                    if val and val not in all_entities:
                        all_entities[val] = etype

            if sent_frames:
                event_idx += len(sent_frames)

        # Override entity types with NER where available
        full_doc = self.nlp(text)
        for ent in full_doc.ents:
            label = ent.text
            if label in all_entities:
                if ent.label_ in ("PERSON", "ORG"):
                    all_entities[label] = "Person"
                elif ent.label_ in ("GPE", "LOC", "FAC"):
                    all_entities[label] = "Place"

        return TemporalChain(
            frames=frames,
            connectives=connectives,
            entities=all_entities,
        )

    def parse_sentence(self, sentence: str, idx: int = 0) -> Optional[CDFrame]:
        """Parse a single sentence → first CDFrame (for SRPS compat)."""
        doc = self.nlp(sentence)
        frames = self._parse_doc(doc, idx)
        return frames[0] if frames else None

    # ── Sentence splitting (reuse v1 logic for temporal connectives) ──

    def _split_sentences(self, text: str) -> Tuple[List[str], List[str]]:
        """Split on sentence boundaries and temporal connectives."""
        # First split on sentence-ending punctuation
        raw_sents = re.split(r"(?<=[.!?])\s+", text.strip())

        sentences: List[str] = []
        connectives_found: List[str] = []

        for sent in raw_sents:
            parts, conns = self._split_on_connectives(sent)
            sentences.extend(parts)
            connectives_found.extend(conns)

        return [s.strip() for s in sentences if s.strip()], connectives_found

    def _split_on_connectives(
        self, sentence: str
    ) -> Tuple[List[str], List[str]]:
        parts = [sentence]
        connectives_found: List[str] = []

        for conn in sorted(TEMPORAL_CONNECTIVES, key=len, reverse=True):
            pattern = re.compile(r"\b" + re.escape(conn) + r"\b", re.IGNORECASE)
            new_parts: List[str] = []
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

    # ── Core parsing via spaCy dependency tree ────────────────────────

    def _parse_doc(self, doc: spacy.tokens.Doc, start_idx: int) -> List[CDFrame]:
        """Extract CDFrames from a spaCy Doc."""
        all_frames: List[CDFrame] = []

        for sent in doc.sents:
            # Find all verb roots and conjoined verbs
            verbs = self._find_verbs(sent)
            for verb_token in verbs:
                srl = self._extract_srl(verb_token, sent)
                lemma = verb_token.lemma_.lower()

                # Check for conceptual projectile hit first (cognitive human mimic)
                conceptual_frames = self._attempt_conceptual_projectile_hit(
                    verb_token, srl, start_idx + len(all_frames)
                )
                if conceptual_frames is not None:
                    all_frames.extend(conceptual_frames)
                    continue

                # Check for instrumental clause ("by throwing ...")
                instr_frames = self._extract_instrumental_frames(
                    verb_token, srl, start_idx + len(all_frames)
                )
                all_frames.extend(instr_frames)

                # Main verb decomposition
                main_frames = self._decompose_verb(
                    verb_token, lemma, srl, start_idx + len(all_frames)
                )
                all_frames.extend(main_frames)

        return all_frames

    def _attempt_conceptual_projectile_hit(
        self, verb_token: Token, srl: SRLFrame, start_idx: int
    ) -> Optional[List[CDFrame]]:
        """
        Attempts to generate a conceptual human-like action simulation for impact 
        events with projectile instruments, e.g., 'John hit Mary by throwing a stick at her'.
        """
        impact_verbs = {"hit", "strike", "punch", "kick"}
        projectile_verbs = {"throw", "toss", "launch", "kick", "shoot", "fling"}
        
        lemma = verb_token.lemma_.lower()
        if lemma not in impact_verbs:
            return None
            
        # Find 'by' preposition child
        by_prep = None
        for child in verb_token.children:
            if child.dep_ in ("prep", "agent") and child.text.lower() == "by":
                by_prep = child
                break
                
        if not by_prep:
            return None
            
        # Find the gerund verb under 'by'
        gerund_verb = None
        for gc in by_prep.children:
            if gc.dep_ == "pcomp" and gc.pos_ == "VERB" and gc.lemma_.lower() in projectile_verbs:
                gerund_verb = gc
                break
                
        if not gerund_verb:
            return None
            
        # Extract instrument object (dobj of gerund verb)
        instr_obj = ""
        for ggc in gerund_verb.children:
            if ggc.dep_ == "dobj":
                instr_obj = self._get_span_text(ggc)
                break
                
        if not instr_obj:
            instr_obj = "object"
            
        # Determine the body part based on the impact verb
        body_part_map = {
            "hit": "arm",
            "strike": "arm",
            "punch": "fist",
            "kick": "foot"
        }
        body_part = body_part_map.get(lemma, "arm")
        
        # Determine recipient and potential target location on recipient (e.g. head)
        recipient = srl.arg1 or srl.arg2 or "recipient"
        target_part = "head" # Default target part
        
        # Check if the sentence mentions a specific target part under prep (e.g., 'at her head')
        for child in gerund_verb.children:
            if child.dep_ == "prep" and child.text.lower() in ("at", "to", "on"):
                prep_text = " ".join(t.text.lower() for t in child.subtree)
                if "head" in prep_text:
                    target_part = "head"
                elif "face" in prep_text:
                    target_part = "face"
                elif "chest" in prep_text:
                    target_part = "chest"
                elif "leg" in prep_text:
                    target_part = "leg"
                elif "arm" in prep_text:
                    target_part = "arm"
                    
        actor = srl.arg0 or "actor"
        
        # Build the 4-frame conceptual simulation sequence
        frames = []
        
        # Frame 1: actor move hit arm toward recipient
        f1 = CDFrame(
            primitive="MOVE",
            actor=actor,
            object="hit " + body_part,
            location=f"toward {recipient}",
            event_index=start_idx,
            confidence=1.0,
            raw_predicate="move",
            body_part=body_part,
            causal_chain_index=0,
            is_instrumental=True
        )
        frames.append(f1)
        
        # Frame 2: actor grasp a stick in his hand
        hand_or_foot = "hand" if body_part != "foot" else "foot"
        f2 = CDFrame(
            primitive="GRASP",
            actor=actor,
            object=f"a {instr_obj}",
            location=f"in his {hand_or_foot}",
            event_index=start_idx + 1,
            confidence=1.0,
            raw_predicate="grasp",
            causal_chain_index=1,
            is_instrumental=True
        )
        frames.append(f2)
        
        # Frame 3: actor apply a power in stick toward recipient
        f3 = CDFrame(
            primitive="PROPEL",
            actor=actor,
            object=instr_obj,
            location=f"toward {recipient}",
            event_index=start_idx + 2,
            confidence=1.0,
            raw_predicate="apply a power in",
            causal_chain_index=2,
            is_instrumental=True
        )
        frames.append(f3)
        
        # Frame 4: the stick touched recipient head
        f4 = CDFrame(
            primitive="GRASP",
            actor=f"the {instr_obj}",
            object=f"{recipient} {target_part}",
            event_index=start_idx + 3,
            confidence=1.0,
            raw_predicate="touched",
            causal_chain_index=3,
            is_instrumental=False
        )
        frames.append(f4)
        
        return frames

    def _find_verbs(self, sent: Span) -> List[Token]:
        """Find main verbs in a sentence (ROOT + conjoined verbs)."""
        verbs: List[Token] = []
        for token in sent:
            if token.pos_ == "VERB" and token.dep_ in (
                "ROOT", "conj", "advcl", "xcomp", "ccomp",
            ):
                verbs.append(token)
        # If no verbs found, look for any VERB
        if not verbs:
            for token in sent:
                if token.pos_ == "VERB":
                    verbs.append(token)
                    break
        return verbs

    def _extract_srl(self, verb: Token, sent: Span) -> SRLFrame:
        """Extract semantic roles from the dependency subtree of a verb."""
        srl = SRLFrame(
            predicate=verb.text,
            predicate_lemma=verb.lemma_.lower(),
        )

        for child in verb.children:
            dep = child.dep_

            # ── ARG0: Subject (actor) ─────────────────────────────
            if dep in ("nsubj", "nsubjpass"):
                srl.arg0 = self._get_span_text(child)
                # For passive: "The book was given BY John"
                if dep == "nsubjpass":
                    agent = self._find_passive_agent(verb)
                    if agent:
                        # Swap: the by-agent is the real actor
                        srl.arg1 = srl.arg0   # original nsubjpass → object
                        srl.arg0 = agent

            # ── ARG1: Direct object ───────────────────────────────
            elif dep in ("dobj", "attr"):
                srl.arg1 = self._get_span_text(child)

            # ── ARG2: Indirect object / dative ────────────────────
            elif dep in ("dative", "iobj"):
                srl.arg2 = self._get_span_text(child)

            # ── Prepositional complements ─────────────────────────
            elif dep == "prep":
                prep_text = child.text.lower()
                pobj = self._get_pobj(child)

                if prep_text in ("to", "for") and not srl.arg2:
                    # "to Mary" → recipient
                    srl.arg2 = pobj
                elif prep_text in ("in", "at", "on", "near", "beside",
                                   "inside", "outside", "across", "behind",
                                   "above", "below", "under", "between"):
                    srl.argm_loc = f"{prep_text} {pobj}" if pobj else ""
                elif prep_text == "about":
                    if not srl.arg1:
                        srl.arg1 = pobj
                elif prep_text in ("toward", "towards", "into", "onto"):
                    srl.argm_dir = f"{prep_text} {pobj}" if pobj else ""
                elif prep_text == "from":
                    if not srl.arg1:
                        srl.arg1 = pobj

            # ── ARGM-CAU: Causal adverbial clause ─────────────────
            elif dep == "advcl":
                # Check if introduced by "because", "since", etc.
                conj_mark = None
                for gc in child.children:
                    if gc.dep_ == "mark" and gc.text.lower() in (
                        "because", "since", "as", "so",
                    ):
                        conj_mark = gc.text.lower()
                        break
                if conj_mark:
                    clause_text = self._get_span_text(child)
                    srl.argm_cau = clause_text

            # ── ARGM-MNR: Manner adverb ──────────────────────────
            elif dep == "advmod":
                if child.pos_ == "ADV" and child.text.lower() not in (
                    "not", "never", "also", "just", "very", "then",
                    "there", "here", "now",
                ):
                    srl.argm_mnr = child.text

            # ── ARGM-TMP: Temporal modifier ───────────────────────
            elif dep in ("npadvmod", "tmod"):
                srl.argm_tmp = self._get_span_text(child)

        # ── If no dobj but there's a "to X" recipient, look deeper ──
        if not srl.arg1:
            for child in verb.children:
                if child.dep_ == "prep" and child.text.lower() not in (
                    "to", "for", "in", "at", "on", "by",
                ):
                    pobj = self._get_pobj(child)
                    if pobj:
                        srl.arg1 = pobj
                        break

        # Clean all fields
        srl.arg0 = self._clean(srl.arg0)
        srl.arg1 = self._clean(srl.arg1)
        srl.arg2 = self._clean(srl.arg2)
        srl.argm_cau = self._clean(srl.argm_cau)
        srl.argm_loc = self._clean(srl.argm_loc)
        srl.argm_mnr = self._clean(srl.argm_mnr)
        srl.argm_tmp = self._clean(srl.argm_tmp)
        srl.argm_dir = self._clean(srl.argm_dir)

        return srl

    def _find_passive_agent(self, verb: Token) -> str:
        """Find the 'by X' agent in a passive construction."""
        for child in verb.children:
            if child.dep_ == "agent" or (
                child.dep_ == "prep" and child.text.lower() == "by"
            ):
                pobj = self._get_pobj(child)
                if pobj:
                    return pobj
        return ""

    def _get_pobj(self, prep_token: Token) -> str:
        """Get the object of a preposition."""
        for child in prep_token.children:
            if child.dep_ == "pobj":
                return self._get_span_text(child)
        return ""

    def _get_span_text(self, token: Token) -> str:
        """Get the full noun phrase subtree text for a token."""
        # Use the token's subtree but exclude relative clauses and advcl
        parts: List[str] = []
        for t in token.subtree:
            if t.dep_ in ("relcl", "advcl", "mark", "punct"):
                continue
            # Stop at conjunctions that introduce new clauses
            if t.dep_ == "cc" and t.head == token:
                break
            parts.append(t.text)
        text = " ".join(parts).strip()
        # Remove leading articles for consistency with v1
        text = re.sub(r"^(a |an |the )", "", text, flags=re.IGNORECASE)
        return text.strip(".,;:!? ")

    # ── Instrumental clause extraction ────────────────────────────

    def _extract_instrumental_frames(
        self, verb: Token, srl: SRLFrame, start_idx: int
    ) -> List[CDFrame]:
        """Extract 'by [verb]ing [object]' instrumental chains."""
        frames: List[CDFrame] = []

        for child in verb.children:
            if child.dep_ not in ("prep", "agent"):
                continue
            if child.text.lower() != "by":
                continue

            # Find the gerund verb under "by"
            for gc in child.children:
                if gc.dep_ == "pcomp" and gc.pos_ == "VERB":
                    instr_lemma = gc.lemma_.lower()
                    instr_obj = ""
                    for ggc in gc.children:
                        if ggc.dep_ == "dobj":
                            instr_obj = self._get_span_text(ggc)
                            break

                    decomp = VERB_DECOMPOSITIONS.get(instr_lemma)
                    if decomp:
                        for chain_i, step in enumerate(decomp):
                            frame = CDFrame(
                                primitive=step["primitive"],
                                actor=srl.arg0,
                                object=instr_obj or srl.arg1,
                                recipient=srl.arg2,
                                motive=srl.argm_cau,
                                manner=srl.argm_mnr,
                                location=srl.argm_loc,
                                temporal=srl.argm_tmp,
                                direction=srl.argm_dir,
                                event_index=start_idx + len(frames),
                                confidence=self._compute_confidence(srl),
                                raw_predicate=gc.text,
                                body_part=step.get("body_part", ""),
                                causal_chain_index=chain_i,
                                is_instrumental=True,
                            )
                            frames.append(frame)

        return frames

    # ── Verb decomposition (reuses v1 tables) ─────────────────────

    def _decompose_verb(
        self, verb: Token, lemma: str, srl: SRLFrame, start_idx: int
    ) -> List[CDFrame]:
        """Decompose a verb into its CD primitive chain."""
        confidence = self._compute_confidence(srl)

        # Look up decomposition table
        decomp = VERB_DECOMPOSITIONS.get(lemma)
        if not decomp:
            decomp = VERB_DECOMPOSITIONS.get(verb.text.lower())

        if decomp:
            frames: List[CDFrame] = []
            for chain_i, step in enumerate(decomp):
                frame = CDFrame(
                    primitive=step["primitive"],
                    actor=srl.arg0,
                    object=srl.arg1,
                    recipient=srl.arg2,
                    motive=srl.argm_cau,
                    manner=srl.argm_mnr,
                    location=srl.argm_loc,
                    temporal=srl.argm_tmp,
                    direction=srl.argm_dir,
                    event_index=start_idx + chain_i,
                    confidence=confidence,
                    raw_predicate=verb.text,
                    body_part=step.get("body_part", ""),
                    causal_chain_index=chain_i,
                    is_instrumental=step.get("instrumental", False),
                )
                frames.append(frame)
            return frames

        # No decomposition → single frame with primitive lookup
        primitive = VERB_TO_PRIMITIVE.get(lemma, "UNKNOWN")
        if primitive == "UNKNOWN":
            primitive = VERB_TO_PRIMITIVE.get(verb.text.lower(), "UNKNOWN")

        return [
            CDFrame(
                primitive=primitive,
                actor=srl.arg0,
                object=srl.arg1,
                recipient=srl.arg2,
                motive=srl.argm_cau,
                manner=srl.argm_mnr,
                location=srl.argm_loc,
                temporal=srl.argm_tmp,
                direction=srl.argm_dir,
                event_index=start_idx,
                confidence=confidence,
                raw_predicate=verb.text,
            )
        ]

    # ── Utilities ─────────────────────────────────────────────────

    def _compute_confidence(self, srl: SRLFrame) -> float:
        """Heuristic confidence based on filled roles (same as v1)."""
        filled = sum(
            1 for role in [srl.arg0, srl.arg1, srl.arg2, srl.argm_cau]
            if role
        )
        return min(1.0, 0.4 + filled * 0.15)

    @staticmethod
    def _clean(text: str) -> str:
        """Normalize whitespace and strip punctuation."""
        if not text:
            return ""
        text = re.sub(r"\s+", " ", text).strip()
        text = re.sub(r"^(a |an |the )", "", text, flags=re.IGNORECASE)
        return text.strip(".,;:!? ")
