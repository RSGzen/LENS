r"""Contract tests for the arm fingerprint - no key, no DB, no Docker.

Run:  .\.venv\Scripts\python.exe -m unittest tests.test_arm -v
"""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from lens import config
from lens.experiments.arm import arm_fingerprint
from lens.tools.retrieval import hnsw_ef_for


class ArmFingerprintTestCase(unittest.TestCase):
    """The fingerprint must describe the run, not yesterday's defaults."""

    def test_shape_is_json_and_complete(self) -> None:
        arm = arm_fingerprint(recorded=True, replay=False)

        # It is written into manifest.json, so it must serialise unchanged.
        self.assertEqual(json.loads(json.dumps(arm)), arm)
        self.assertEqual(
            set(arm),
            {
                "retrieval",
                "kg",
                "citations",
                "gate",
                "context",
                "mode",
                "models",
                "prompt",
                "reasoning",
                "workers",
            },
        )
        self.assertEqual(arm["prompt"]["variant"], config.PROMPT_VARIANT)
        self.assertEqual(arm["prompt"]["context_files"], config.CONTEXT_FILES)
        self.assertEqual(arm["retrieval"]["k"], config.RETRIEVAL_K)
        self.assertEqual(arm["retrieval"]["c"], config.RETRIEVAL_C_TOP)
        # The recorded ef_search must be the one the query path set, not the
        # base constant: at the default k they differ.
        self.assertEqual(arm["retrieval"]["ef_search"], hnsw_ef_for(config.RETRIEVAL_K))
        self.assertEqual(arm["mode"]["recorded"], True)
        self.assertEqual(arm["mode"]["replay"], False)
        self.assertEqual(
            arm["reasoning"]["sub"], dict(config.MODEL_REGISTRY["sub"].reasoning or {})
        )
        self.assertEqual(
            arm["workers"],
            {"sub_tasks": config.SUB_TASK_WORKERS, "claim_extract": config.CLAIM_WORKERS},
        )

    def test_reads_config_at_call_time(self) -> None:
        # Patched config must show up: the fingerprint describes the run it is
        # attached to, so a stale copy would be worse than no copy.
        with patch.object(config, "RETRIEVAL_K", 50), patch.object(config, "KG_ENABLED", False):
            arm = arm_fingerprint(recorded=False, replay=True)

        self.assertEqual(arm["retrieval"]["k"], 50)
        self.assertEqual(arm["kg"]["enabled"], False)

    def test_records_model_ids_not_specs(self) -> None:
        arm = arm_fingerprint(recorded=True, replay=True)

        self.assertEqual(arm["models"]["root"], config.MODEL_REGISTRY["root"].id)
        self.assertEqual(arm["models"]["jev"], config.JEV_MODEL_ID)


class ModelOverrideTestCase(unittest.TestCase):
    """``LENS_ROOT_MODEL`` changes the id without breaking provider pinning."""

    def test_override_same_vendor_keeps_pins(self) -> None:
        spec = config.MODEL_REGISTRY["root"]
        overridden = config._model_override(spec, "deepseek/deepseek-v4-pro")

        self.assertEqual(overridden.id, "deepseek/deepseek-v4-pro")
        self.assertEqual(overridden.provider_only, spec.provider_only)

    def test_override_other_vendor_drops_pins(self) -> None:
        # A pin names a serving provider, and a different model family cannot be
        # served by it: keeping the pin fails at the transport with an empty
        # response, which reads like a model problem.
        overridden = config._model_override(config.MODEL_REGISTRY["root"], "qwen/qwen3-coder")

        self.assertEqual(overridden.id, "qwen/qwen3-coder")
        self.assertEqual(overridden.provider_only, ())
        self.assertEqual(overridden.provider_order, ())
        self.assertFalse(overridden.allow_fallbacks)

    def test_no_override_is_a_noop(self) -> None:
        spec = config.MODEL_REGISTRY["sub"]

        self.assertIs(config._model_override(spec, None), spec)
        self.assertIs(config._model_override(spec, ""), spec)


if __name__ == "__main__":
    unittest.main()
