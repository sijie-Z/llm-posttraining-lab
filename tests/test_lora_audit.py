from __future__ import annotations

import sys
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from ailab.model_loader import (  # noqa: E402
    DEFAULT_LANGUAGE_TARGET_REGEX,
    build_language_target_regex,
    is_vision_module_name,
)
from scripts.audit_lora_modules import (  # noqa: E402
    FULL_TARGETS,
    audit_module_names,
    mock_names,
)


class LoraAuditTests(unittest.TestCase):
    def test_mock_tree_passes(self):
        report = audit_module_names(mock_names(), list(FULL_TARGETS))
        self.assertTrue(report["ok"])
        self.assertEqual(report["missing_targets"], [])
        self.assertEqual(report["missing_layers"], {})

    def test_missing_gdn_projection_is_detected_per_layer(self):
        report = audit_module_names(mock_names(omit="in_proj_b"), list(FULL_TARGETS))
        self.assertFalse(report["ok"])
        self.assertIn("in_proj_b", report["missing_targets"])
        self.assertEqual(len(report["missing_layers"]), 3)

    def test_vision_decoy_is_flagged_without_regex(self):
        report = audit_module_names(
            mock_names(vision_decoy=True), list(FULL_TARGETS)
        )
        self.assertFalse(report["ok"])
        self.assertEqual(len(report["vision_hits"]), 1)

    def test_vision_decoy_is_cleanly_excluded_with_language_regex(self):
        regex = build_language_target_regex(list(FULL_TARGETS))
        report = audit_module_names(
            mock_names(vision_decoy=True), list(FULL_TARGETS), target_regex=regex
        )
        self.assertTrue(report["ok"])
        self.assertEqual(report["vision_hits"], [])
        self.assertEqual(report["vision_excluded"], ["model.visual.blocks.0.attn.out_proj"])

    def test_configs_freeze_revision_and_require_audit_and_vision_isolation(self):
        for name in ("sft_9b_qlora.yaml", "sft_27b_qlora.yaml"):
            cfg = yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))
            self.assertTrue(cfg.get("revision"), f"{name} must freeze revision")
            self.assertEqual(cfg.get("model_class"), "image-text")
            self.assertTrue(cfg.get("requires_module_audit"))
            self.assertTrue(cfg["model_profile"]["freeze_vision"])
            self.assertFalse(cfg["model_profile"]["enable_thinking"])
            report = audit_module_names(
                mock_names(vision_decoy=True),
                list(cfg["lora"]["target_modules"]),
                target_regex=cfg["lora"]["target_regex"],
            )
            self.assertTrue(report["ok"], f"{name} regex failed audit: {report}")
            self.assertEqual(report["vision_hits"], [])

    def test_is_vision_module_name(self):
        self.assertTrue(is_vision_module_name("model.visual.blocks.0.attn.out_proj"))
        self.assertTrue(is_vision_module_name("model.vision_tower.patch_embed.proj"))
        self.assertFalse(is_vision_module_name("model.language_model.layers.0.linear_attn.out_proj"))
        self.assertTrue(DEFAULT_LANGUAGE_TARGET_REGEX)


if __name__ == "__main__":
    unittest.main()
