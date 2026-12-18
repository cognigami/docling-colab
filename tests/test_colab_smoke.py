"""GPU lifecycle diagnostics are tested with fake Torch, never local inference."""

import contextlib
import io
import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import colab_smoke


class SmokeTests(unittest.TestCase):
    def test_kernel_identity_and_global_and_allocator_memory_are_reported(self):
        cuda = Mock()
        cuda.is_available.return_value = True
        cuda.get_device_name.return_value = "Tesla T4"
        cuda.mem_get_info.return_value = (12_000_000_000, 16_000_000_000)
        cuda.memory_allocated.return_value = 123
        cuda.memory_reserved.return_value = 456
        output = io.StringIO()
        with (
            patch.dict(
                sys.modules, {"torch": SimpleNamespace(__version__="test", cuda=cuda)}
            ),
            patch.object(colab_smoke.os, "getpid", return_value=321),
            contextlib.redirect_stdout(output),
        ):
            colab_smoke.main()
        lines = output.getvalue().splitlines()
        self.assertIn("KERNEL_PID: 321", lines)
        self.assertIn("GPU: Tesla T4", lines)
        row = next(
            line.removeprefix("CUDA_MEMORY_BYTES: ")
            for line in lines
            if line.startswith("CUDA_MEMORY_BYTES: ")
        )
        self.assertEqual(
            json.loads(row),
            {
                "free": 12_000_000_000,
                "total": 16_000_000_000,
                "allocated": 123,
                "reserved": 456,
            },
        )
        cuda.mem_get_info.assert_called_once_with(0)
        cuda.memory_allocated.assert_called_once_with(0)
        cuda.memory_reserved.assert_called_once_with(0)
        self.assertIn("SMOKE_TEST_COMPLETE", lines)

    def test_missing_cuda_reports_no_memory_and_does_not_attempt_a_fallback(self):
        cuda = Mock()
        cuda.is_available.return_value = False
        output = io.StringIO()
        with (
            patch.dict(
                sys.modules, {"torch": SimpleNamespace(__version__="test", cuda=cuda)}
            ),
            contextlib.redirect_stdout(output),
        ):
            colab_smoke.main()
        self.assertIn("CUDA available: False", output.getvalue())
        self.assertNotIn("CUDA_MEMORY_BYTES", output.getvalue())
        cuda.mem_get_info.assert_not_called()
        cuda.get_device_name.assert_not_called()

    def test_memory_query_failure_is_not_reported_as_zero_or_success(self):
        cuda = Mock()
        cuda.is_available.return_value = True
        cuda.mem_get_info.side_effect = RuntimeError("memory status unavailable")
        output = io.StringIO()
        with (
            patch.dict(
                sys.modules, {"torch": SimpleNamespace(__version__="test", cuda=cuda)}
            ),
            contextlib.redirect_stdout(output),
            self.assertRaisesRegex(RuntimeError, "memory status unavailable"),
        ):
            colab_smoke.main()
        self.assertNotIn("CUDA_MEMORY_BYTES", output.getvalue())
        self.assertNotIn("SMOKE_TEST_COMPLETE", output.getvalue())
