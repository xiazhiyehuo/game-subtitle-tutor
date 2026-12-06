import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app import analyze_english  # noqa: E402


class GrammarTests(unittest.TestCase):
    def test_present_continuous(self):
        r = analyze_english(
            "The enemies are advancing toward the shelter!", ["are", "advancing"]
        )
        self.assertIn("现在进行时", r["tense"])
        joined = "；".join(r["verbs"])
        self.assertIn("be → are", joined)
        self.assertIn("advance → advancing", joined)

    def test_fragment_participle_as_modifier(self):
        r = analyze_english(
            "At the heart of the ruins, atop the building drenched in cries.", []
        )
        self.assertIn("句子片段", r["tense"])
        self.assertIn("drench → drenched", "；".join(r["verbs"]))
        self.assertIn("过去分词", "；".join(r["verbs"]))

    def test_simple_past(self):
        r = analyze_english("The door opened at midnight.", ["opened"])
        self.assertIn("一般过去时", r["tense"])
        self.assertIn("open → opened（过去式）", "；".join(r["verbs"]))

    def test_past_perfect(self):
        r = analyze_english(
            "They had evacuated before the alarm.", ["had", "evacuated"]
        )
        self.assertIn("过去完成时", r["tense"])
        joined = "；".join(r["verbs"])
        self.assertIn("have → had", joined)
        self.assertIn("evacuate → evacuated", joined)

    def test_passive_past(self):
        r = analyze_english(
            "The building was drenched in cries.", ["was", "drenched"]
        )
        self.assertIn("一般过去时", r["tense"])
        self.assertEqual(r["voice"], "被动")

    def test_modal_plus_base_verb(self):
        r = analyze_english("One must fight.", ["must", "fight"])
        self.assertIn("一般现在时", r["tense"])
        joined = "；".join(r["verbs"])
        self.assertIn("must（情态动词）", joined)
        self.assertIn("fight（原形）", joined)

    def test_unknown_ed_verb_from_model_list(self):
        r = analyze_english("In the end, she apologized.", ["apologized"])
        self.assertIn("一般过去时", r["tense"])
        self.assertIn("apologize → apologized", "；".join(r["verbs"]))


if __name__ == "__main__":
    unittest.main()
