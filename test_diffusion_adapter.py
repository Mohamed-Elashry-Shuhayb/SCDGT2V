"""
test_diffusion_adapter.py
==========================
Complete test suite for the SCDG-T2V diffusion adapter.
Run with:   python3 test_diffusion_adapter.py
No external test framework needed — plain Python unittest.

Tests are grouped into 6 suites:

  Suite 1 — Smoke tests        : adapter runs without errors on all primitives
  Suite 2 — Signal 1 (text)    : prompt content, cfg_scale, noise_schedule
  Suite 3 — Signal 2 (masks)   : shape, dtype, coverage, bbox accuracy
  Suite 4 — Signal 3 (entity)  : shape, L2 norms, model_dim correctness
  Suite 5 — Multi-event        : frame count, duration, temporal chain
  Suite 6 — Model presets      : CogVideoX, SD, Pyramidal Flow dimensions
"""

import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import SCDGPipeline
from diffusion_adapter import (
    DiffusionAdapter,
    cogvideox_conditioning,
    stable_diffusion_conditioning,
    pyramidal_flow_conditioning,
    FrameConditioningBundle,
    VideoConditioningBundle,
)

# ── shared fixtures ────────────────────────────────────────────────────────────
PIPELINE = SCDGPipeline()
ADAPTER  = DiffusionAdapter(latent_h=64, latent_w=64, model_dim=768)

# one result dict per primitive for reuse
SENTENCES = {
    "ATRANS":  "John gives Mary a book in the kitchen.",
    "PTRANS":  "Mary runs quickly to the park.",
    "MTRANS":  "David tells Alice about the meeting urgently.",
    "MBUILD":  "The student thinks carefully about the problem.",
    "PROPEL":  "John kicks the ball toward the goal.",
    "SPEAK":   "David whispers to Mary in the library.",
    "INGEST":  "Alice eats the food slowly at the table.",
    "GRASP":   "John grabs the key from the bag.",
    "ATTEND":  "Mary watches the game carefully.",
    "FULL":    "John urgently sends Mary the document in the office because she needs it.",
    "MULTI":   "John gives Mary a book. Then she reads it quietly. Later David tells John.",
}


def get_bundle(key: str, h=64, w=64, dim=768) -> VideoConditioningBundle:
    r = PIPELINE.run(SENTENCES[key])
    return DiffusionAdapter(h, w, dim).prepare(r)


# ══════════════════════════════════════════════════════════════════════════════
# Suite 1 — Smoke tests
# ══════════════════════════════════════════════════════════════════════════════

class TestSmoke(unittest.TestCase):
    """Adapter runs without errors on all sentence types."""

    def _run(self, key):
        b = get_bundle(key)
        self.assertIsInstance(b, VideoConditioningBundle)
        self.assertGreater(len(b.frames), 0)
        f = b.frames[0]
        self.assertIsInstance(f, FrameConditioningBundle)

    def test_atrans(self):   self._run("ATRANS")
    def test_ptrans(self):   self._run("PTRANS")
    def test_mtrans(self):   self._run("MTRANS")
    def test_mbuild(self):   self._run("MBUILD")
    def test_propel(self):   self._run("PROPEL")
    def test_speak(self):    self._run("SPEAK")
    def test_ingest(self):   self._run("INGEST")
    def test_grasp(self):    self._run("GRASP")
    def test_attend(self):   self._run("ATTEND")
    def test_full_roles(self): self._run("FULL")
    def test_multi_event(self): self._run("MULTI")

    def test_title_is_string(self):
        b = get_bundle("ATRANS")
        self.assertIsInstance(b.title, str)
        self.assertGreater(len(b.title), 0)

    def test_entity_map_populated(self):
        r = PIPELINE.run(SENTENCES["ATRANS"])
        b = ADAPTER.prepare(r)
        # entity_map comes from pipeline result
        self.assertIsInstance(b.entity_map, dict)

    def test_temporal_connectives_list(self):
        b = get_bundle("MULTI")
        self.assertIsInstance(b.temporal_connectives, list)


# ══════════════════════════════════════════════════════════════════════════════
# Suite 2 — Signal 1: text conditioning
# ══════════════════════════════════════════════════════════════════════════════

class TestSignal1Text(unittest.TestCase):

    def setUp(self):
        self.bundle = get_bundle("ATRANS")
        self.frame  = self.bundle.frames[0]

    # ── prompt content ──────────────────────────────────────────────────────

    def test_structured_prompt_is_string(self):
        self.assertIsInstance(self.frame.structured_prompt, str)

    def test_structured_prompt_not_empty(self):
        self.assertGreater(len(self.frame.structured_prompt), 10)

    def test_structured_prompt_contains_actor(self):
        self.assertIn("John", self.frame.structured_prompt)

    def test_structured_prompt_contains_camera_hint(self):
        # every structured_prompt ends with [camera, lighting]
        self.assertIn("[", self.frame.structured_prompt)
        self.assertIn("lighting", self.frame.structured_prompt)

    def test_simplified_prompt_is_string(self):
        self.assertIsInstance(self.frame.simplified_prompt, str)
        self.assertGreater(len(self.frame.simplified_prompt), 3)

    def test_structured_richer_than_simplified(self):
        # structured prompt should be longer (has camera hints)
        self.assertGreater(
            len(self.frame.structured_prompt),
            len(self.frame.simplified_prompt),
        )

    # ── cfg scale per primitive ─────────────────────────────────────────────

    def test_cfg_scale_is_float(self):
        self.assertIsInstance(self.frame.cfg_scale, float)

    def test_cfg_scale_in_valid_range(self):
        self.assertGreaterEqual(self.frame.cfg_scale, 6.0)
        self.assertLessEqual(self.frame.cfg_scale, 10.0)

    def test_propel_has_highest_cfg(self):
        bp = get_bundle("PROPEL").frames[0]
        ba = get_bundle("ATRANS").frames[0]
        self.assertGreater(bp.cfg_scale, ba.cfg_scale)

    def test_mbuild_has_low_cfg(self):
        bm = get_bundle("MBUILD").frames[0]
        self.assertLessEqual(bm.cfg_scale, 7.0)

    def test_ptrans_higher_cfg_than_mtrans(self):
        bp = get_bundle("PTRANS").frames[0]
        bm = get_bundle("MTRANS").frames[0]
        self.assertGreaterEqual(bp.cfg_scale, bm.cfg_scale)

    # ── noise schedule ──────────────────────────────────────────────────────

    def test_noise_schedule_valid_value(self):
        valid = {"linear", "cosine"}
        self.assertIn(self.frame.noise_schedule, valid)

    def test_camera_hint_is_string(self):
        self.assertIsInstance(self.frame.camera_hint, str)
        self.assertGreater(len(self.frame.camera_hint), 0)

    def test_lighting_hint_is_string(self):
        self.assertIsInstance(self.frame.lighting_hint, str)

    def test_motion_hint_is_string(self):
        self.assertIsInstance(self.frame.motion_hint, str)


# ══════════════════════════════════════════════════════════════════════════════
# Suite 3 — Signal 2: spatial attention masks
# ══════════════════════════════════════════════════════════════════════════════

class TestSignal2Masks(unittest.TestCase):

    def setUp(self):
        self.frame = get_bundle("ATRANS").frames[0]

    # ── shape and dtype ─────────────────────────────────────────────────────

    def test_masks_shape_rank3(self):
        self.assertEqual(self.frame.spatial_masks.ndim, 3)

    def test_masks_spatial_dims_match_adapter(self):
        H, W = self.frame.spatial_masks.shape[1], self.frame.spatial_masks.shape[2]
        self.assertEqual(H, 64)
        self.assertEqual(W, 64)

    def test_masks_dtype_float32(self):
        self.assertEqual(self.frame.spatial_masks.dtype, np.float32)

    def test_masks_n_channels_matches_labels(self):
        self.assertEqual(
            self.frame.spatial_masks.shape[0],
            len(self.frame.mask_labels),
        )

    def test_mask_entities_matches_labels_count(self):
        self.assertEqual(
            len(self.frame.mask_labels),
            len(self.frame.mask_entities),
        )

    # ── value range ─────────────────────────────────────────────────────────

    def test_masks_binary_values_only(self):
        # all values should be 0.0 or 1.0
        unique = np.unique(self.frame.spatial_masks)
        for v in unique:
            self.assertIn(round(float(v), 1), [0.0, 1.0])

    def test_masks_min_zero(self):
        self.assertAlmostEqual(float(self.frame.spatial_masks.min()), 0.0)

    def test_masks_max_one(self):
        self.assertAlmostEqual(float(self.frame.spatial_masks.max()), 1.0)

    # ── coverage sanity ─────────────────────────────────────────────────────

    def test_location_mask_full_coverage(self):
        # Location = background → full frame mask
        labels = self.frame.mask_labels
        if "Location" in labels:
            idx = labels.index("Location")
            cov = self.frame.spatial_masks[idx].sum() / (64 * 64)
            self.assertAlmostEqual(cov, 1.0, places=2)

    def test_actor_mask_partial_coverage(self):
        labels = self.frame.mask_labels
        if "Actor" in labels:
            idx = labels.index("Actor")
            cov = self.frame.spatial_masks[idx].sum() / (64 * 64)
            # Actor bbox is 25% wide × 60% tall → ~15% coverage
            self.assertGreater(cov, 0.05)
            self.assertLess(cov, 0.50)

    def test_recipient_mask_partial_coverage(self):
        labels = self.frame.mask_labels
        if "Recipient" in labels:
            idx = labels.index("Recipient")
            cov = self.frame.spatial_masks[idx].sum() / (64 * 64)
            self.assertGreater(cov, 0.05)
            self.assertLess(cov, 0.50)

    def test_object_mask_smaller_than_actor(self):
        labels = self.frame.mask_labels
        if "Actor" in labels and "Object" in labels:
            ai = labels.index("Actor")
            oi = labels.index("Object")
            actor_cov  = self.frame.spatial_masks[ai].sum()
            object_cov = self.frame.spatial_masks[oi].sum()
            self.assertGreater(actor_cov, object_cov)

    # ── batch dim ───────────────────────────────────────────────────────────

    def test_add_batch_dim_shape(self):
        batched = DiffusionAdapter.add_batch_dim(self.frame.spatial_masks)
        self.assertEqual(batched.shape[0], 1)
        self.assertEqual(batched.shape[1:], self.frame.spatial_masks.shape)

    # ── cogvideox latent size ────────────────────────────────────────────────

    def test_cogvideox_mask_spatial_dims(self):
        r = PIPELINE.run(SENTENCES["ATRANS"])
        b = cogvideox_conditioning(r, latent_h=32, latent_w=56, model_dim=2048)
        H = b.frames[0].spatial_masks.shape[1]
        W = b.frames[0].spatial_masks.shape[2]
        self.assertEqual(H, 32)
        self.assertEqual(W, 56)


# ══════════════════════════════════════════════════════════════════════════════
# Suite 4 — Signal 3: entity K/V embeddings
# ══════════════════════════════════════════════════════════════════════════════

class TestSignal3EntityKV(unittest.TestCase):

    def setUp(self):
        self.frame = get_bundle("ATRANS").frames[0]

    # ── shape ───────────────────────────────────────────────────────────────

    def test_kv_rank2(self):
        self.assertEqual(self.frame.entity_kv.ndim, 2)

    def test_kv_model_dim_768(self):
        self.assertEqual(self.frame.entity_kv.shape[1], 768)

    def test_kv_n_rows_matches_labels(self):
        self.assertEqual(
            self.frame.entity_kv.shape[0],
            len(self.frame.entity_labels),
        )

    def test_kv_dtype_float32(self):
        self.assertEqual(self.frame.entity_kv.dtype, np.float32)

    # ── L2 norms ─────────────────────────────────────────────────────────────

    def test_all_entity_rows_unit_norm(self):
        for i in range(self.frame.entity_kv.shape[0]):
            norm = float(np.linalg.norm(self.frame.entity_kv[i]))
            self.assertAlmostEqual(norm, 1.0, places=4,
                msg=f"Row {i} ({self.frame.entity_labels[i]}) norm={norm:.6f}")

    def test_no_nan_in_kv(self):
        self.assertFalse(np.isnan(self.frame.entity_kv).any())

    def test_no_inf_in_kv(self):
        self.assertFalse(np.isinf(self.frame.entity_kv).any())

    # ── label format ────────────────────────────────────────────────────────

    def test_entity_labels_contain_colon(self):
        for lbl in self.frame.entity_labels:
            if lbl != "none":
                self.assertIn(":", lbl,
                    msg=f"Label '{lbl}' should be 'role:entity'")

    def test_actor_label_present_for_atrans(self):
        actor_labels = [l for l in self.frame.entity_labels if l.startswith("actor:")]
        self.assertGreater(len(actor_labels), 0)

    # ── model dim presets ───────────────────────────────────────────────────

    def test_cogvideox_kv_dim_2048(self):
        r = PIPELINE.run(SENTENCES["ATRANS"])
        b = cogvideox_conditioning(r, 32, 56, 2048)
        self.assertEqual(b.frames[0].entity_kv.shape[1], 2048)

    def test_pyramidal_flow_kv_dim_1152(self):
        r = PIPELINE.run(SENTENCES["ATRANS"])
        b = pyramidal_flow_conditioning(r, 1152)
        self.assertEqual(b.frames[0].entity_kv.shape[1], 1152)

    def test_custom_dim_400(self):
        r = PIPELINE.run(SENTENCES["ATRANS"])
        b = DiffusionAdapter(64, 64, 400).prepare(r)
        self.assertEqual(b.frames[0].entity_kv.shape[1], 400)

    # ── batch dim ───────────────────────────────────────────────────────────

    def test_add_batch_dim_kv(self):
        batched = DiffusionAdapter.add_batch_dim(self.frame.entity_kv)
        self.assertEqual(batched.shape, (1,) + self.frame.entity_kv.shape)

    # ── full-role sentence has more entity rows ──────────────────────────────

    def test_full_roles_more_entities_than_simple(self):
        simple = get_bundle("ATRANS").frames[0]
        full   = get_bundle("FULL").frames[0]
        self.assertGreaterEqual(
            full.entity_kv.shape[0],
            simple.entity_kv.shape[0],
        )


# ══════════════════════════════════════════════════════════════════════════════
# Suite 5 — Multi-event bundle
# ══════════════════════════════════════════════════════════════════════════════

class TestMultiEvent(unittest.TestCase):

    def setUp(self):
        self.result = PIPELINE.run(SENTENCES["MULTI"])
        self.bundle = ADAPTER.prepare(self.result)

    def test_three_frames_produced(self):
        self.assertEqual(self.bundle.num_events, 3)
        self.assertEqual(len(self.bundle.frames), 3)

    def test_total_duration_is_sum_of_frame_durations(self):
        expected = sum(f.duration_s for f in self.bundle.frames)
        self.assertAlmostEqual(self.bundle.total_duration_s, expected, places=2)

    def test_total_frames_is_sum(self):
        expected = sum(f.num_frames for f in self.bundle.frames)
        self.assertEqual(self.bundle.total_frames, expected)

    def test_each_frame_has_correct_num_frames(self):
        for f in self.bundle.frames:
            expected = int(f.duration_s * 8)
            self.assertEqual(f.num_frames, expected,
                msg=f"Frame {f.frame_index}: dur={f.duration_s} expected {expected} got {f.num_frames}")

    def test_frame_indices_sequential(self):
        indices = [f.frame_index for f in self.bundle.frames]
        self.assertEqual(sorted(indices), list(range(len(indices))))

    def test_each_frame_has_unique_primitive(self):
        prims = [f.primitive for f in self.bundle.frames]
        # not all three should be identical (ATRANS, ATTEND, MTRANS)
        self.assertGreater(len(set(prims)), 1)

    def test_all_frames_have_valid_masks(self):
        for f in self.bundle.frames:
            self.assertEqual(f.spatial_masks.dtype, np.float32)
            self.assertEqual(f.spatial_masks.ndim, 3)

    def test_all_frames_have_valid_kv(self):
        for f in self.bundle.frames:
            self.assertEqual(f.entity_kv.dtype, np.float32)
            self.assertFalse(np.isnan(f.entity_kv).any())

    def test_temporal_connectives_list(self):
        self.assertIsInstance(self.bundle.temporal_connectives, list)

    def test_confidence_in_range(self):
        for f in self.bundle.frames:
            self.assertGreaterEqual(f.confidence, 0.0)
            self.assertLessEqual(f.confidence,    1.0)


# ══════════════════════════════════════════════════════════════════════════════
# Suite 6 — Model presets
# ══════════════════════════════════════════════════════════════════════════════

class TestModelPresets(unittest.TestCase):

    def setUp(self):
        self.result = PIPELINE.run(SENTENCES["ATRANS"])

    def _check_bundle(self, bundle, exp_h, exp_w, exp_dim):
        f = bundle.frames[0]
        self.assertEqual(f.spatial_masks.shape[1], exp_h)
        self.assertEqual(f.spatial_masks.shape[2], exp_w)
        self.assertEqual(f.entity_kv.shape[1],     exp_dim)
        # norms still unit
        for i in range(f.entity_kv.shape[0]):
            self.assertAlmostEqual(np.linalg.norm(f.entity_kv[i]), 1.0, places=3)

    def test_stable_diffusion_preset(self):
        b = stable_diffusion_conditioning(self.result)
        self._check_bundle(b, 64, 64, 768)

    def test_cogvideox_preset(self):
        b = cogvideox_conditioning(self.result, 32, 56, 2048)
        self._check_bundle(b, 32, 56, 2048)

    def test_pyramidal_flow_preset(self):
        b = pyramidal_flow_conditioning(self.result, 1152)
        self._check_bundle(b, 64, 64, 1152)

    def test_custom_small_latent(self):
        b = DiffusionAdapter(16, 16, 512).prepare(self.result)
        self._check_bundle(b, 16, 16, 512)

    def test_custom_large_latent(self):
        b = DiffusionAdapter(128, 128, 1024).prepare(self.result)
        self._check_bundle(b, 128, 128, 1024)

    def test_fps_affects_num_frames(self):
        b8  = DiffusionAdapter(64, 64, 768, fps=8).prepare(self.result)
        b16 = DiffusionAdapter(64, 64, 768, fps=16).prepare(self.result)
        self.assertEqual(b16.frames[0].num_frames, 2 * b8.frames[0].num_frames)

    def test_json_export_roundtrip(self):
        import json, tempfile, os
        b = stable_diffusion_conditioning(self.result)
        a = DiffusionAdapter(64, 64, 768)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            path = tmp.name
        try:
            a.export_json(b, path)
            with open(path) as fh:
                data = json.load(fh)
            self.assertIn("frames",          data)
            self.assertIn("title",           data)
            self.assertIn("total_duration_s",data)
            self.assertEqual(len(data["frames"]), 1)
            frame = data["frames"][0]
            self.assertIn("structured_prompt", frame)
            self.assertIn("cfg_scale",         frame)
            self.assertIn("spatial_masks",     frame)  # stored as shape string
            self.assertIn("entity_kv",         frame)
        finally:
            os.unlink(path)


# ══════════════════════════════════════════════════════════════════════════════
# Runner
# ══════════════════════════════════════════════════════════════════════════════

def run_suite(suite_class):
    loader = unittest.TestLoader()
    suite  = loader.loadTestsFromTestCase(suite_class)
    runner = unittest.TextTestRunner(verbosity=0, stream=open(os.devnull, 'w'))
    result = runner.run(suite)
    passed = result.testsRun - len(result.failures) - len(result.errors)
    failed = result.failures + result.errors
    return passed, result.testsRun, failed


if __name__ == "__main__":
    suites = [
        ("Suite 1 — Smoke tests",          TestSmoke),
        ("Suite 2 — Signal 1 (text)",       TestSignal1Text),
        ("Suite 3 — Signal 2 (masks)",      TestSignal2Masks),
        ("Suite 4 — Signal 3 (entity K/V)", TestSignal3EntityKV),
        ("Suite 5 — Multi-event",           TestMultiEvent),
        ("Suite 6 — Model presets",         TestModelPresets),
    ]

    total_pass = total_run = 0
    all_failures = []
    WIDTH = 60

    print()
    print("█" * WIDTH)
    print("  SCDG-T2V Diffusion Adapter — Test Suite")
    print("█" * WIDTH)
    print()

    for name, cls in suites:
        passed, ran, failures = run_suite(cls)
        total_pass += passed
        total_run  += ran
        bar = "✓" * passed + "✗" * len(failures)
        status = "PASS" if not failures else "FAIL"
        print(f"  {name}")
        print(f"  [{bar}]  {passed}/{ran}  {status}")
        if failures:
            for test, tb in failures:
                short = str(test).split(" ")[0]
                line  = [l for l in tb.splitlines() if "AssertionError" in l or "Error" in l]
                msg   = line[-1].strip() if line else "see traceback"
                print(f"    ✗ {short}: {msg}")
                all_failures.append((test, tb))
        print()

    print("─" * WIDTH)
    print(f"  Total:  {total_run}  |  Passed: {total_pass}  |  Failed: {total_run - total_pass}")
    print()
    if not all_failures:
        print("  All tests passed.")
    else:
        print("  Some tests failed. Re-run with -v for full tracebacks:")
        print("  python3 -m unittest test_diffusion_adapter -v")
    print("█" * WIDTH)
    print()

    sys.exit(0 if not all_failures else 1)
