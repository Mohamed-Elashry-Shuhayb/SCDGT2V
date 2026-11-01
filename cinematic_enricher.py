import json
import requests
import re
from typing import Dict, Any, List, Optional

from conceptual_graph import ConceptualGraph, TemporalCGChain

class CinematicEnricher:
    """
    Takes a parsed ConceptualGraph or CDFrame and uses an LLM to generate
    rich cinematic details without altering the semantic structure.
    """

    def __init__(self, model: str = "llama3.2:latest", base_url: str = "http://localhost:11434"):
        self.model = model
        self.api_url = f"{base_url}/api/chat"
        self.system_prompt = self._get_system_prompt()

    def _get_system_prompt(self) -> str:
        return """You are a professional film screenwriter and cinematographer.

Given a structured action description based on Conceptual Dependency (CD) Primitives, write a detailed cinematic scene script.
You MUST include:
1. "scene_description": A 80-120 word rich cinematic description including physical environment, textures, and atmosphere.
2. "camera": Dictionary with "type" (e.g., tracking_shot), "movement" (e.g., dolly_in), "angle" (e.g., low).
3. "lighting": Dictionary with "key" (e.g., warm_golden), "fill", "atmosphere".
4. "sound_cues": A list of short sound design strings.
5. "character_details": A dictionary mapping each character name to a dictionary of "expression" and "posture".

CRITICAL RULES:
- Keep the EXACT semantic roles provided in the input (actor, object, recipient, location).
- Do NOT change who does what to whom.
- ADD visual richness and hallucinate minor environmental details that fit the context, but do not change the core meaning.

Output ONLY a JSON object.
Schema:
{
    "scene_description": "STRING",
    "camera": {"type": "STRING", "movement": "STRING", "angle": "STRING", "speed": "STRING"},
    "lighting": {"key": "STRING", "atmosphere": "STRING"},
    "sound_cues": ["STRING", "STRING"],
    "character_details": {
        "CharacterName": {"expression": "STRING", "posture": "STRING"}
    }
}"""

    def _get_unified_system_prompt(self) -> str:
        return """You are a professional film screenwriter and director.

Given a sequence of structured actions based on Conceptual Dependency (CD) Primitives, write a single continuous cinematic scene description.
The description must be a single cohesive narrative paragraph (40-60 words max) that describes the entire sequence of actions smoothly and sequentially.

CRITICAL RULES:
- Keep the EXACT character names and roles from the input sequence.
- Do NOT change the semantic meaning or the order of the actions.
- Keep the description short (40-60 words) and focus on the physical motion, body language, and key interactions.
- Avoid excessive environmental details, scents, sounds, or irrelevant fluff (e.g. no mentions of hums, whispers of wind, or background stories).
- Use a single, continuous, active-voice narrative.

Output ONLY a JSON object.
Schema:
{
    "scene_description": "A single continuous narrative paragraph of 40-60 words.",
    "camera": {"type": "STRING", "movement": "STRING", "angle": "STRING"},
    "lighting": {"key": "STRING", "atmosphere": "STRING"}
}"""

    def enrich(self, cg: ConceptualGraph) -> Dict[str, Any]:
        """
        Enrich a single ConceptualGraph (which wraps a CDFrame) with cinematic details.
        """
        frame = cg.frame
        
        # Build a textual prompt describing the structured event
        roles_desc = f"Action (Primitive): {frame.primitive}\n"
        roles_desc += f"Verb used: {frame.raw_predicate}\n"
        if frame.actor: roles_desc += f"Actor: {frame.actor}\n"
        if frame.object: roles_desc += f"Object: {frame.object}\n"
        if frame.recipient: roles_desc += f"Recipient: {frame.recipient}\n"
        if frame.location: roles_desc += f"Location: {frame.location}\n"
        if frame.manner: roles_desc += f"Manner: {frame.manner}\n"
        if frame.motive: roles_desc += f"Motive: {frame.motive}\n"

        if frame.is_instrumental:
            roles_desc += "(This is part of an instrumental causal chain. Describe the specific physical mechanics.)\n"

        user_prompt = f"Please provide a cinematic enrichment for the following structured event:\n\n{roles_desc}"

        return self._call_llm(user_prompt)

    def enrich_chain(self, chain: TemporalCGChain) -> List[Dict[str, Any]]:
        """
        Enrich an entire chain of events.
        """
        enrichments = []
        for cg in chain.cgs:
            enrichments.append(self.enrich(cg))
        return enrichments

    def enrich_chain_unified(self, chain: TemporalCGChain) -> Dict[str, Any]:
        """
        Takes an entire chain of events (TemporalCGChain) and generates a single
        unified cinematic description of the entire action sequence.
        [DEPRECATED: causes surface repetition via verb decomposition leaking]
        """
        events_desc = []
        for i, cg in enumerate(chain.cgs):
            frame = cg.frame
            desc = f"Event {i+1} (Primitive: {frame.primitive}): "
            roles = []
            if frame.actor: roles.append(f"Actor: {frame.actor}")
            if frame.object: roles.append(f"Object: {frame.object}")
            if frame.recipient: roles.append(f"Recipient: {frame.recipient}")
            if frame.location: roles.append(f"Location: {frame.location}")
            if frame.manner: roles.append(f"Manner: {frame.manner}")
            if frame.motive: roles.append(f"Motive: {frame.motive}")
            desc += ", ".join(roles)
            if frame.raw_predicate:
                desc += f" (Verb: {frame.raw_predicate})"
            events_desc.append(desc)

        user_prompt = "Please combine the following sequential events into a single, cohesive cinematic scene description (40-60 words):\n\n"
        user_prompt += "\n".join(events_desc)

        return self._call_llm(user_prompt, system_prompt=self._get_unified_system_prompt())

    def enrich_unified_primary_only(self, chain: TemporalCGChain) -> Dict[str, Any]:
        """
        NEW METHOD: Enrich only the primary (non-instrumental, highest confidence) frame.
        This prevents verb decomposition from leaking into surface text as repetition.

        Example: "John kicks the ball" decomposes as GRASP→PROPEL→PTRANS internally,
        but we only enrich the PROPEL frame's roles, not all three.

        Returns a single cinematic enrichment of the primary action only.
        """
        if not chain.cgs:
            return {}

        # Find primary frame: non-instrumental, highest confidence
        primary_cg = None
        max_confidence = -1
        for cg in chain.cgs:
            is_instr = getattr(cg.frame, 'is_instrumental', False)
            if not is_instr and cg.frame.confidence > max_confidence:
                primary_cg = cg
                max_confidence = cg.frame.confidence

        # Fallback: if all frames are instrumental, use first non-instrumental or just first
        if primary_cg is None:
            for cg in chain.cgs:
                if not getattr(cg.frame, 'is_instrumental', False):
                    primary_cg = cg
                    break

        if primary_cg is None:
            primary_cg = chain.cgs[0]

        frame = primary_cg.frame

        # Build description of only THIS frame's roles (not all decomposed frames)
        roles_desc = f"Action (Primitive): {frame.primitive}\n"
        roles_desc += f"Verb used: {frame.raw_predicate}\n"
        if frame.actor:
            roles_desc += f"Actor: {frame.actor}\n"
        if frame.object:
            roles_desc += f"Object: {frame.object}\n"
        if frame.recipient:
            roles_desc += f"Recipient: {frame.recipient}\n"
        if frame.location:
            roles_desc += f"Location: {frame.location}\n"
        if frame.manner:
            roles_desc += f"Manner: {frame.manner}\n"
        if frame.motive:
            roles_desc += f"Motive: {frame.motive}\n"

        # For multi-event chains, add context about the sequence
        if len(chain.cgs) > 1:
            other_actors = set()
            for cg in chain.cgs:
                if cg != primary_cg and cg.frame.actor:
                    other_actors.add(cg.frame.actor)
            if other_actors:
                roles_desc += f"\nContext: This is part of a sequence also involving {', '.join(sorted(other_actors))}.\n"

        user_prompt = (
            f"Enrich this action into a SHORT, VIVID cinematic description (40-60 words max).\n"
            f"DO NOT repeat the verb. DO NOT mention decomposed sub-actions.\n"
            f"Focus on the semantic roles and their interaction.\n\n"
            f"{roles_desc}"
        )

        return self._call_llm(user_prompt, system_prompt=self._get_unified_system_prompt())

    def _call_llm(self, user_prompt: str, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        sys_prompt = system_prompt if system_prompt is not None else self.system_prompt
        try:
            response = requests.post(
                self.api_url,
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    "stream": False,
                    "format": "json",
                    "options": {"num_ctx": 4096, "temperature": 0.7}
                },
                timeout=60
            )
            response.raise_for_status()
            data = response.json()
            content = data.get("message", {}).get("content", "{}")
            
            json_match = re.search(r"\{.*\}", content, re.DOTALL)
            json_str = json_match.group(0) if json_match else content

            parsed = json.loads(json_str)
            return parsed
        except Exception as e:
            print(f"LLM Cinematic Enrichment Error: {e}")
            # Return a safe fallback
            return {
                "scene_description": "",
                "camera": {},
                "lighting": {},
                "sound_cues": [],
                "character_details": {}
            }
