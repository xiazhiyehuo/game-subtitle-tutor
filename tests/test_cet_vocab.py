import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app import parse_example_reply, get_cet_full, load_cet6  # noqa: E402


class CetVocabTests(unittest.TestCase):
    def test_parse_collocations_list(self):
        raw = '{"collocations": ["alleviate stress —— 缓解压力"], "example": "x", "translation": "y", "usage": "z"}'
        r = parse_example_reply(raw)
        self.assertEqual(r["collocations"], ["alleviate stress —— 缓解压力"])
        self.assertEqual(r["example"], "x")

    def test_parse_collocations_string(self):
        raw = '{"collocations": "a —— 甲；b —— 乙", "example": "x"}'
        r = parse_example_reply(raw)
        self.assertEqual(r["collocations"], ["a —— 甲", "b —— 乙"])

    def test_parse_collocations_objects(self):
        raw = '{"collocations": [{"en": "alleviate stress", "cn": "缓解压力"}], "example": "x"}'
        r = parse_example_reply(raw)
        self.assertEqual(r["collocations"], ["alleviate stress —— 缓解压力"])

    def test_parse_without_collocations(self):
        r = parse_example_reply('{"example": "x", "translation": "y", "usage": "z"}')
        self.assertEqual(r["collocations"], [])

    def test_full_vocab_size_and_fields(self):
        words = get_cet_full()
        self.assertGreaterEqual(len(words), 5500)
        self.assertIn("cet4", words["abandon"]["tags"])
        self.assertIn("cet6", words["abandon"]["tags"])
        self.assertEqual(words["alleviate"]["level"], "CET-6")
        self.assertGreater(words["alleviate"]["frq"], 0)
        self.assertIn("past", words["abandon"]["forms"])

    def test_overlay_core_is_smaller(self):
        core = load_cet6()
        full = get_cet_full()
        self.assertEqual(len(core), 2345)
        self.assertLess(len(core), len(full))


if __name__ == "__main__":
    unittest.main()
