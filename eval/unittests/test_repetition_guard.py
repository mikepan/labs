"""Tests for the sandbox-side degenerate output guard."""

import unittest

from eval.common import _is_degenerate_output


class TestRepetitionGuard(unittest.TestCase):
    def test_detects_punctuation_loop(self):
        self.assertTrue(_is_degenerate_output(",\n" * 200))

    def test_detects_repeated_line(self):
        self.assertTrue(_is_degenerate_output("    return 1\n" * 30))

    def test_allows_normal_code(self):
        code = "def perft(fen, depth):\n    if depth == 0:\n        return 1\n    return 0\n"
        self.assertFalse(_is_degenerate_output(code))

    def test_allows_numbers_in_a_list(self):
        self.assertFalse(_is_degenerate_output("[12, 34, 56, 78, 90, 123, 456]\n" * 2))

    def test_allows_deep_indentation(self):
        self.assertFalse(_is_degenerate_output(" " * 20))

    def test_allows_long_blank_run(self):
        self.assertFalse(_is_degenerate_output(" " * 300))

    def test_allows_repeated_indentation_lines(self):
        self.assertFalse(_is_degenerate_output("\n    " * 30))
