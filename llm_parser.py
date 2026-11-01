import json
import requests
import re
from typing import List, Dict, Optional, Any
from dataclasses import dataclass

# Import existing dataclasses for compatibility
from semantic_parser import CDFrame, TemporalChain

class LLMParser:
    """
    Cinematic Scene Parser that uses an LLM (Ollama) to transform simple inputs
    into highly detailed, sequential video generation scripts.
    """

    def __init__(self, model: str = "llama3.2:latest", base_url: str = "http://localhost:11434"):
        self.model = model
        self.api_url = f"{base_url}/api/chat"
        self.system_prompt = self._get_system_prompt()

    def _get_system_prompt(self) -> str:
        return """You are a Cinematic Action Designer. Transform the input into a sequential "SCDG Scene Script" using Conceptual Dependency (CD) Primitives.

CD Primitives: ATRANS, PTRANS, PROPEL, MOVE, GRASP, INGEST, EXPEL, MTRANS, MBUILD, SPEAK, ATTEND.

For each event in the sequence:
1. Identify the Primitive.
2. Role Extraction: actor, object, recipient, location, manner. (Keep values as simple strings/names).
3. Creative Completion: If details are missing, creatively hallucinate location and appearance.
4. Scene Prompt: Generate a RICH cinematic description (80-120 words) including camera, lighting, and textures.

Output ONLY a JSON list of objects.
Schema:
[
  {
    "primitive": "STRING",
    "actor": "STRING",
    "object": "STRING",
    "recipient": "STRING",
    "location": "STRING",
    "manner": "STRING",
    "scene_prompt": "STRING",
    "timing": "sequential"
  }
]"""

    def _flatten_role(self, val: Any) -> str:
        """Extract a string name from potential dict/list outputs from LLM."""
        if isinstance(val, str):
            return val
        if isinstance(val, dict):
            # Try common keys for names
            for key in ["name", "label", "entity", "actor", "object"]:
                if key in val:
                    return str(val[key])
            # Fallback to first string value
            for v in val.values():
                if isinstance(v, str):
                    return v
        return str(val)

    def parse(self, text: str) -> TemporalChain:
        """Parse text using LLM and return a TemporalChain."""
        content = ""
        try:
            response = requests.post(
                self.api_url,
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": f"Input: \"{text}\". Create a detailed sequential script."}
                    ],
                    "stream": False,
                    "format": "json",
                    "options": {"num_ctx": 4096, "temperature": 0.7}
                },
                timeout=60
            )
            response.raise_for_status()
            data = response.json()
            content = data.get("message", {}).get("content", "[]")
            
            json_match = re.search(r"\[.*\]", content, re.DOTALL)
            json_str = json_match.group(0) if json_match else content

            parsed_events = json.loads(json_str)
            if isinstance(parsed_events, dict):
                parsed_events = [parsed_events]

            frames = []
            for i, ev in enumerate(parsed_events):
                if not isinstance(ev, dict): continue
                frame = CDFrame(
                    primitive=ev.get("primitive", "UNKNOWN").upper(),
                    actor=self._flatten_role(ev.get("actor", "")),
                    object=self._flatten_role(ev.get("object", "")),
                    recipient=self._flatten_role(ev.get("recipient", "")),
                    location=self._flatten_role(ev.get("location", "")),
                    manner=ev.get("manner", "sequential"),
                    event_index=i,
                    raw_predicate=ev.get("scene_prompt", ""),
                    confidence=1.0
                )
                frames.append(frame)
                
            return TemporalChain(frames=frames)

        except Exception as e:
            print(f"LLM Cinematic Parsing Error: {e}")
            if content: print(f"Raw Output: {content}")
            return TemporalChain(frames=[])

    def parse_sentence(self, text: str, idx: int = 0) -> Optional[CDFrame]:
        chain = self.parse(text)
        return chain.frames[0] if chain.frames else None
