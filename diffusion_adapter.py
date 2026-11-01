"""
SCDG-T2V → Diffusion Model Adapter
=====================================
Converts SCDG-T2V pipeline output into the three conditioning
signals a cross-attention diffusion backbone consumes:

  Signal 1 — Text conditioning
      structured_prompt  →  text encoder  →  token embeddings
      (richer than raw user input; includes camera + lighting hints)

  Signal 2 — Spatial attention masks
      layout[].bbox  →  per-role binary masks (H×W)
      (Actor left-foreground, Recipient right-foreground, etc.)

  Signal 3 — Entity embedding injection
      entity_embeddings (81-dim)  →  projection  →  (N_entities, D_model)
      (prepended to cross-attention K/V alongside text tokens)

Works with any UNet or DiT backbone that exposes cross-attention
(CogVideoX, Stable Diffusion, LaVie, VideoFusion, etc.)
No GPU or deep learning framework required to run this file —
it produces numpy arrays ready to convert to torch.Tensor.

Usage:
    from diffusion_adapter import DiffusionAdapter
    adapter = DiffusionAdapter(latent_h=64, latent_w=64, model_dim=768)
    bundle = adapter.prepare(pipeline_result)
"""

import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
import json


# ── Role priority for mask depth ordering ────────────────────────────────────
DEPTH_ORDER = {"foreground": 3, "midground": 2, "background": 1, "overlay": 4}

# ── CD primitive → video generation hints ────────────────────────────────────
PRIMITIVE_CFG_SCALE = {
    "ATRANS": 7.5,   # standard guidance
    "PTRANS": 8.5,   # motion-heavy → stronger guidance
    "MTRANS": 7.0,   # conversational → relaxed
    "MBUILD": 6.5,   # cognitive/static → low guidance
    "PROPEL": 9.0,   # action → strong guidance
    "MOVE":   8.0,
    "INGEST": 7.0,
    "EXPEL":  7.0,
    "GRASP":  8.0,
    "ATTEND": 7.5,
    "SPEAK":  7.0,
    "UNKNOWN": 7.5,
}

# ── Lighting → noise schedule hint ───────────────────────────────────────────
LIGHTING_BETA_HINT = {
    "natural":  "linear",
    "soft":     "cosine",
    "warm":     "cosine",
    "dynamic":  "linear",
    "ambient":  "cosine",
    "focused":  "linear",
    "neutral":  "linear",
}


@dataclass
class FrameConditioningBundle:
    """
    Complete conditioning bundle for one video frame/event.
    Ready to feed into a diffusion backbone.
    """
    # ── identifiers ──────────────────────────────────────────────────────────
    frame_index:      int
    primitive:        str
    confidence:       float

    # ── Signal 1: text conditioning ──────────────────────────────────────────
    structured_prompt:  str           # rich prompt with camera/lighting hints
    simplified_prompt:  str           # clean natural-language prompt
    cfg_scale:          float         # classifier-free guidance scale

    # ── Signal 2: spatial layout masks ───────────────────────────────────────
    # shape: (N_entities, latent_H, latent_W), dtype=float32
    spatial_masks:    np.ndarray
    mask_labels:      List[str]       # role name per mask channel
    mask_entities:    List[str]       # entity label per mask channel

    # ── Signal 3: entity embedding injection ─────────────────────────────────
    # shape: (N_entities, model_dim), dtype=float32  — prepend to K/V
    entity_kv:        np.ndarray
    entity_labels:    List[str]       # "role:entity" per row

    # ── Video generation parameters ──────────────────────────────────────────
    duration_s:       float
    num_frames:       int             # at 8 fps default
    camera_hint:      str
    lighting_hint:    str
    motion_hint:      str
    noise_schedule:   str             # "linear" | "cosine"

    # ── Raw layout (for downstream spatial conditioning) ─────────────────────
    layout_raw:       List[Dict]      # original bbox dicts from pipeline


@dataclass
class VideoConditioningBundle:
    """
    Full conditioning bundle for a multi-event video.
    One FrameConditioningBundle per event.
    """
    title:             str
    total_duration_s:  float
    total_frames:      int
    num_events:        int
    frames:            List[FrameConditioningBundle]
    # PRECEDES connectives between frames (for temporal conditioning)
    temporal_connectives: List[str]
    # Unified entity map across all frames
    entity_map:        Dict[str, str]   # label → type

    def to_dict(self) -> Dict:
        """JSON-serialisable summary (arrays replaced with shapes)."""
        return {
            "title":            self.title,
            "total_duration_s": self.total_duration_s,
            "total_frames":     self.total_frames,
            "num_events":       self.num_events,
            "entity_map":       self.entity_map,
            "frames": [
                {
                    "index":            f.frame_index,
                    "primitive":        f.primitive,
                    "confidence":       round(f.confidence, 3),
                    "structured_prompt": f.structured_prompt,
                    "simplified_prompt": f.simplified_prompt,
                    "cfg_scale":        f.cfg_scale,
                    "spatial_masks":    f"shape={f.spatial_masks.shape} dtype={f.spatial_masks.dtype}",
                    "mask_labels":      f.mask_labels,
                    "entity_kv":        f"shape={f.entity_kv.shape} dtype={f.entity_kv.dtype}",
                    "entity_labels":    f.entity_labels,
                    "duration_s":       f.duration_s,
                    "num_frames":       f.num_frames,
                    "camera_hint":      f.camera_hint,
                    "lighting_hint":    f.lighting_hint,
                    "motion_hint":      f.motion_hint,
                    "noise_schedule":   f.noise_schedule,
                }
                for f in self.frames
            ],
        }


class DiffusionAdapter:
    """
    Converts SCDG-T2V pipeline output → diffusion-ready conditioning bundles.

    Parameters
    ----------
    latent_h, latent_w : int
        Spatial dimensions of the diffusion model's latent space.
        Typical values: 64×64 (SD 1.x), 96×96 (SD XL), 32×56 (video).
    model_dim : int
        Cross-attention key/value dimension of the backbone.
        CLIP: 768, T5-XXL: 4096, CogVideoX: 2048.
    fps : int
        Target frame rate for num_frames calculation.
    projection_seed : int
        Seed for the random projection matrix (set to a fixed value for
        reproducibility; replace with a learned linear layer in production).
    """

    def __init__(
        self,
        latent_h: int = 64,
        latent_w: int = 64,
        model_dim: int = 768,
        fps: int = 8,
        projection_seed: int = 42,
    ):
        self.latent_h = latent_h
        self.latent_w = latent_w
        self.model_dim = model_dim
        self.fps = fps

        # Projection matrix: (401, model_dim)
        # In production → replace with nn.Linear(401, model_dim)
        rng = np.random.RandomState(projection_seed)
        self._proj = rng.randn(401, model_dim).astype(np.float32) * 0.02
        
        # Instantiate converter once to share the embedder
        from conditioning_converter import ConditioningConverter
        self.conv = ConditioningConverter()

    # ── Public API ────────────────────────────────────────────────────────────

    def prepare(self, pipeline_result: Dict) -> VideoConditioningBundle:
        """
        Main entry point.
        Takes the dict returned by SCDGPipeline.run() and returns a
        VideoConditioningBundle with all three conditioning signals.
        """
        script  = pipeline_result.get("video_script", {})
        frames  = script.get("frames", [])
        conns   = pipeline_result.get("connectives", [])
        ent_map = pipeline_result.get("entities", {})
        title   = script.get("title", "Generated Video")
        total_d = script.get("total_duration", sum(f["duration_s"] for f in frames))

        bundles = [self._prepare_frame(f) for f in frames]
        total_fr = sum(b.num_frames for b in bundles)

        return VideoConditioningBundle(
            title=title,
            total_duration_s=total_d,
            total_frames=total_fr,
            num_events=len(bundles),
            frames=bundles,
            temporal_connectives=conns,
            entity_map=ent_map,
        )

    def prepare_frame(self, frame_dict: Dict) -> FrameConditioningBundle:
        """Prepare a single frame dict (from video_script.frames[i])."""
        return self._prepare_frame(frame_dict)

    def get_text_conditioning(self, bundle: VideoConditioningBundle) -> List[str]:
        """Return structured prompts for all frames — feed to text encoder."""
        return [f.structured_prompt for f in bundle.frames]

    def get_spatial_masks(
        self, bundle: VideoConditioningBundle
    ) -> List[np.ndarray]:
        """Return per-frame spatial mask tensors (N_ent, H, W)."""
        return [f.spatial_masks for f in bundle.frames]

    def get_entity_kv(
        self, bundle: VideoConditioningBundle
    ) -> List[np.ndarray]:
        """Return per-frame entity K/V tensors (N_ent, model_dim)."""
        return [f.entity_kv for f in bundle.frames]

    def export_json(self, bundle: VideoConditioningBundle, path: str) -> None:
        """Save bundle summary (no arrays) as JSON."""
        with open(path, "w") as fh:
            json.dump(bundle.to_dict(), fh, indent=2)
        print(f"[adapter] Saved conditioning bundle → {path}")

    # ── Private helpers ───────────────────────────────────────────────────────

    def _prepare_frame(self, frame_dict: Dict) -> FrameConditioningBundle:
        prim     = frame_dict.get("primitive", "UNKNOWN")
        layout   = frame_dict.get("layout", [])
        emb_keys = frame_dict.get("embedding_keys", [])
        emb_dims = frame_dict.get("embedding_dims", {})
        dur      = frame_dict.get("duration_s", 3.0)
        lighting = frame_dict.get("lighting", "natural")
        camera   = frame_dict.get("camera", "medium_shot")
        motion   = frame_dict.get("motion", "")
        conf     = frame_dict.get("confidence", 0.7)

        # Signal 1 ── text
        s_prompt = frame_dict.get("structured_prompt", "")
        i_prompt = frame_dict.get("simplified_prompt", s_prompt)
        cfg      = PRIMITIVE_CFG_SCALE.get(prim, 7.5)

        # Signal 2 ── spatial masks
        masks, mask_labels, mask_entities = self._build_masks(layout)

        # Signal 3 ── entity K/V
        kv, kv_labels = self._build_entity_kv(emb_keys, emb_dims, frame_dict)

        return FrameConditioningBundle(
            frame_index      = frame_dict.get("event", 0),
            primitive        = prim,
            confidence       = conf,
            structured_prompt= s_prompt,
            simplified_prompt= i_prompt,
            cfg_scale        = cfg,
            spatial_masks    = masks,
            mask_labels      = mask_labels,
            mask_entities    = mask_entities,
            entity_kv        = kv,
            entity_labels    = kv_labels,
            duration_s       = dur,
            num_frames       = max(1, int(dur * self.fps)),
            camera_hint      = camera,
            lighting_hint    = lighting,
            motion_hint      = motion,
            noise_schedule   = LIGHTING_BETA_HINT.get(lighting, "linear"),
            layout_raw       = layout,
        )

    def _build_masks(
        self, layout: List[Dict]
    ) -> Tuple[np.ndarray, List[str], List[str]]:
        """
        Convert bbox layout → float32 masks (N, H, W).
        Sorted by depth: background first, foreground last (z-order).
        """
        if not layout:
            dummy = np.zeros((1, self.latent_h, self.latent_w), dtype=np.float32)
            return dummy, ["none"], ["none"]

        # Sort by depth so foreground entities appear last
        sorted_layout = sorted(
            layout,
            key=lambda x: DEPTH_ORDER.get(x.get("depth", "midground"), 2),
        )

        masks, labels, entities = [], [], []
        for item in sorted_layout:
            role   = item.get("role", "Unknown")
            entity = item.get("entity", "")
            bbox   = item.get("bbox", [0, 0, 1, 1])
            mask   = self._bbox_to_mask(bbox)
            masks.append(mask)
            labels.append(role)
            entities.append(entity)

        stacked = np.stack(masks, axis=0)  # (N, H, W)
        return stacked, labels, entities

    def _bbox_to_mask(self, bbox: List[float]) -> np.ndarray:
        """
        Convert normalised [x, y, w, h] → binary float32 mask (H, W).
        x, y, w, h are all in [0, 1] relative to frame dimensions.
        """
        x, y, w, h = bbox
        mask = np.zeros((self.latent_h, self.latent_w), dtype=np.float32)
        x1 = int(x * self.latent_w)
        y1 = int(y * self.latent_h)
        x2 = min(self.latent_w, int((x + w) * self.latent_w))
        y2 = min(self.latent_h, int((y + h) * self.latent_h))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 1.0
        return mask

    def _build_entity_kv(
        self,
        emb_keys:  List[str],
        emb_dims:  Dict[str, int],
        frame_dict: Dict,
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Reconstruct entity embeddings from the pipeline frame dict and
        project to model_dim.

        In production: swap self._proj for your trained nn.Linear.
        """
        if not emb_keys:
            dummy = np.zeros((1, self.model_dim), dtype=np.float32)
            return dummy, ["none"]

        rows, labels = [], []
        from semantic_parser import CDFrame

        # Rebuild the CDFrame from frame_dict fields (stored in video_script)
        cd = CDFrame(
            primitive   = frame_dict.get("primitive", "UNKNOWN"),
            actor       = "",
            object      = "",
            recipient   = "",
            raw_predicate = "",
        )
        # Extract role from embedding key "role:entity"
        for key in emb_keys:
            if ":" in key:
                role_name, entity_val = key.split(":", 1)
                setattr(cd, role_name.split(":")[0]
                        if ":" in role_name else role_name, entity_val)

        embs = self.conv._build_entity_embeddings(cd)

        for key in emb_keys:
            if key in embs:
                vec = embs[key].astype(np.float32)        # (401,)
                proj = vec @ self._proj                    # (model_dim,)
                norm = np.linalg.norm(proj)
                if norm > 0:
                    proj = proj / norm
                rows.append(proj)
                labels.append(key)

        if not rows:
            dummy = np.zeros((1, self.model_dim), dtype=np.float32)
            return dummy, ["none"]

        return np.stack(rows, axis=0), labels  # (N, model_dim)

    # ── PyTorch conversion helpers (no-op if torch not installed) ─────────────

    @staticmethod
    def to_torch(arr: np.ndarray, device: str = "cpu"):
        """Convert numpy array to torch.Tensor if torch is available."""
        try:
            import torch
            return torch.from_numpy(arr).to(device)
        except ImportError:
            return arr  # return numpy if torch not installed

    @staticmethod
    def add_batch_dim(arr: np.ndarray) -> np.ndarray:
        """Prepend batch dimension: (N,...) → (1, N, ...)."""
        return arr[np.newaxis, ...]


# ── Convenience wrappers ──────────────────────────────────────────────────────

def cogvideox_conditioning(
    pipeline_result: Dict,
    latent_h: int = 32,
    latent_w: int = 56,
    model_dim: int = 2048,
) -> VideoConditioningBundle:
    """
    CogVideoX preset (2048-dim Expert Transformer, 32×56 latent).
    """
    adapter = DiffusionAdapter(latent_h, latent_w, model_dim)
    return adapter.prepare(pipeline_result)


def stable_diffusion_conditioning(
    pipeline_result: Dict,
    latent_h: int = 64,
    latent_w: int = 64,
    model_dim: int = 768,
) -> VideoConditioningBundle:
    """
    Stable Diffusion / LaVie preset (CLIP 768-dim, 64×64 latent).
    """
    adapter = DiffusionAdapter(latent_h, latent_w, model_dim)
    return adapter.prepare(pipeline_result)


def lavie_conditioning(pipeline_result: Dict) -> VideoConditioningBundle:
    """LaVie V-LDM preset (CLIP 768-dim, 64×64 latent)."""
    return stable_diffusion_conditioning(pipeline_result)


def pyramidal_flow_conditioning(
    pipeline_result: Dict,
    model_dim: int = 1152,
) -> VideoConditioningBundle:
    """Pyramidal Flow DiT preset (1152-dim, variable latent)."""
    adapter = DiffusionAdapter(64, 64, model_dim)
    return adapter.prepare(pipeline_result)
