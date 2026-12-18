"""Wrapper contract only: a fake Pi executable, never auth or inference."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ExtractTests(unittest.TestCase):
    def setUp(self):
        root = ROOT / ".cache/tests"
        root.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=root, prefix="extract-")
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        pi = self.work / "pi"
        pi.write_text(
            '#!/bin/sh\nprintf "%s\\0" "$PWD" "$@"\nexit "${EXTRACT_TEST_EXIT:-0}"\n'
        )
        pi.chmod(0o755)
        self.env = dict(
            os.environ,
            PATH=f"{self.work}{os.pathsep}{os.defpath}",
            EXTRACT_TEST_EXIT="0",
        )

    def invoke(self, *arguments):
        return subprocess.run(
            [str(ROOT / "extract"), *arguments],
            cwd=self.work,
            env=self.env,
            capture_output=True,
            timeout=5,
            check=False,
        )

    def test_bare_name_defaults_to_pdf_same_project_and_enhancement(self):
        result = self.invoke("core_content")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.decode().split("\0"),
            [
                str(ROOT),
                "--print",
                '/pdf "pdf/core_content.pdf" "core_content" "--enhance"',
                "",
            ],
        )

    def test_shorthand_allows_project_override_without_duplicate_enhancement(self):
        result = self.invoke("book", "another_project", "--enhance")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.decode().split("\0")[2],
            '/pdf "pdf/book.pdf" "another_project" "--enhance"',
        )

    def test_shorthand_preserves_page_selection_and_default_project(self):
        result = self.invoke("book", "--review-pages", "1-3")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.decode().split("\0")[2],
            '/pdf "pdf/book.pdf" "book" "--review-pages" "1-3"',
        )

    def test_explicit_paths_do_not_gain_shorthand_defaults(self):
        for source in ("pdf/book.pdf", "book.pdf", "pdf/picture.png", "./book"):
            with self.subTest(source=source):
                result = self.invoke(source)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    result.stdout.decode().split("\0")[2], f'/pdf "{source}"'
                )

    def test_submits_headlessly_from_project_root_with_all_arguments(self):
        result = self.invoke(
            "pdf/book.pdf", "my_book", "--enhance", "--review-pages", "1-3"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.decode().split("\0"),
            [
                str(ROOT),
                "--print",
                '/pdf "pdf/book.pdf" "my_book" "--enhance" "--review-pages" "1-3"',
                "",
            ],
        )

    def test_quotes_spaces_unicode_quotes_backslashes_and_shell_syntax_as_data(self):
        arguments = [
            "pdf/My Book.pdf",
            "café",
            'a"b',
            r"a\b",
            "tail\\",
            "",
            "$(touch should_not_exist); *",
        ]
        result = self.invoke(*arguments)
        self.assertEqual(result.returncode, 0, result.stderr)
        prompt = result.stdout.decode().split("\0")[2]
        self.assertEqual(
            prompt,
            '/pdf "pdf/My Book.pdf" "café" "a\\"b" "a\\b" "tail"\\ "" "$(touch should_not_exist); *"',
        )
        self.assertFalse((ROOT / "should_not_exist").exists())
        self.assertFalse((self.work / "should_not_exist").exists())

    def test_no_arguments_and_help_do_not_invoke_pi(self):
        for arguments, code in (((), 2), (("--help",), 0), (("-h",), 0)):
            with self.subTest(arguments=arguments):
                result = self.invoke(*arguments)
                self.assertEqual(result.returncode, code)
                self.assertIn(b"Usage: ./extract", result.stdout + result.stderr)
                self.assertNotIn(b"\0", result.stdout)

    def test_pi_exit_code_is_preserved(self):
        self.env["EXTRACT_TEST_EXIT"] = "17"
        self.assertEqual(self.invoke("pdf/book.pdf").returncode, 17)
