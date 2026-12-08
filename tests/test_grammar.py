import os
import sys
import threading
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app import (  # noqa: E402
    analyze_english,
    clean_english,
    clean_notes,
    has_broken_english,
    App,
    Translator,
)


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

    def test_fronted_pp_with_real_subject_and_verbs(self):
        r = analyze_english(
            "In the activity room, Yata yawned and sat on the chair with her legs crossed, expressionless.",
            ["yawned", "sat"],
        )
        self.assertIn("一般过去时", r["tense"])
        self.assertNotIn("片段", r["tense"])
        joined = "；".join(r["verbs"])
        self.assertIn("yawn → yawned（过去式）", joined)
        self.assertIn("sit → sat（过去式）", joined)

    def test_simple_past(self):
        r = analyze_english("The door opened at midnight.", ["opened"])
        self.assertIn("一般过去时", r["tense"])
        self.assertIn("open → opened（过去式）", "；".join(r["verbs"]))

    def test_clean_known_cjk_terms(self):
        en = clean_english(
            "This is the truth behind the集体昏迷事件 at Imperial Garden Academy."
        )
        self.assertEqual(
            en,
            "This is the truth behind the mass fainting incident at Imperial Garden Academy.",
        )
        self.assertNotIn("昏迷", en)

    def test_clean_quote_and_wrong_weapon_name(self):
        en = clean_english(
            "'Hundred Rainbows,' Liv sighed, holding her single-molecule vibration blade.'"
        )
        self.assertEqual(
            en,
            "'Broken Rainbow,' Liv sighed, holding her single-molecule vibration blade.",
        )

    def test_clean_note_right_side(self):
        notes = clean_notes(["集体昏迷事件 → the集体昏迷事件", "御园学院 → Imperial Garden Academy"])
        self.assertEqual(
            notes[0], "集体昏迷事件 → the mass fainting incident"
        )
        self.assertEqual(notes[1], "御园学院 → Imperial Garden Academy")

    def test_drop_broken_note(self):
        notes = clean_notes(
            ["望着手中的 → Looking at the. in his hand", "叹了口气 → sighed"]
        )
        self.assertEqual(notes, ["叹了口气 → sighed"])

    def test_drop_truncated_chinese_note(self):
        notes = clean_notes(["黎明微 → Dawn light", "黎明微醺 → Dawn light"])
        self.assertEqual(notes, ["黎明微醺 → Dawn light"])

    def test_cache_invalidates_chinese_note(self):
        class Dummy:
            pass

        d = Dummy()
        d.cache = {
            "k": {
                "src": "同样是将别人的信标接入自己的意识海",
                "en": "After all, even with projecting consciousness, it allows for multiple projecting beacons to be connected simultaneously.",
                "notes": ["但意识投射允许复数个思维信标同时接入 → it allows for multiple思维信标to be connected simultaneously."],
                "verbs": [],
            }
        }
        d.cache_lock = threading.Lock()
        self.assertIsNone(App.cache_get(d, "k"))

    def test_cache_invalidates_chinese_in_english(self):
        class Dummy:
            pass

        d = Dummy()
        d.cache = {
            "k": {
                "src": "由于誓焰机体能够代谢帕弥什病毒",
                "en": "Due to the Alpha机体 being able to metabolize the Punishing Virus.",
                "notes": [],
                "verbs": [],
            }
        }
        d.cache_lock = threading.Lock()
        self.assertIsNone(App.cache_get(d, "k"))

    def test_correct_names_and_plural_term(self):
        en = clean_english(
            "Even as Hachiman stepped in, multiple thought beacon were connected."
        )
        self.assertIn("Yata stepped in", en)
        self.assertIn("multiple thought beacons", en)
        self.assertNotIn("Hachiman", en)
        self.assertEqual(
            clean_english("Tadashi Oki moved heavy objects."),
            "Masao Osako moved heavy objects.",
        )

    def test_clean_frame_term(self):
        en = clean_english(
            "Due to the誓焰机体 being able to metabolize the Punishing Virus."
        )
        self.assertIn("Pyroath frame", en)
        self.assertNotIn("机体", en)

    def test_clean_conjunction_period(self):
        en = clean_english(
            "Is it the city that's moving, or. is this not reality?"
        )
        self.assertEqual(
            en, "Is it the city that's moving, or is this not reality?"
        )

    def test_force_translate_falls_back_to_second_model(self):
        t = Translator.__new__(Translator)
        t.cfg = {"model": "qwen2.5:7b-instruct", "fallback_model": "qwen2.5vl:3b"}

        def fake_chat(messages, model=None, **kwargs):
            if model == "qwen2.5vl:3b":
                return "Lucia tried to swing her long blade at the mist."
            return "Lucia试探性地对白雾挥舞长刃。"

        t._chat = fake_chat
        self.assertEqual(
            t._force_translate("露西亚尝试性地对白雾挥舞长刃。"),
            "Lucia tried to swing her long blade at the mist.",
        )

    def test_repair_cjk_run_with_fragment_translation(self):
        t = Translator.__new__(Translator)
        t._chat = lambda *args, **kwargs: "take life."
        self.assertEqual(
            t._repair_cjk_runs("it could夺去生命。"),
            "it could take life.",
        )

    def test_detect_broken_arrow_and_duplicate(self):
        self.assertTrue(has_broken_english("a shadow -> a shadow formed"))
        self.assertTrue(has_broken_english("a shadow a shadow formed by regret"))
        self.assertFalse(has_broken_english("a shadow formed by regret"))

    def test_clean_translate_uses_simple_json(self):
        t = Translator.__new__(Translator)
        t._chat = lambda *args, **kwargs: (
            '{"en": "Even you now are but a shadow formed from regret.", '
            '"notes": ["就连现在的你 → Even you now"]}'
        )
        out = t._clean_translate("就连现在的你，也不过是懊悔凝聚而成的影子。")
        self.assertEqual(
            out["en"], "Even you now are but a shadow formed from regret."
        )
        self.assertEqual(out["notes"], ["就连现在的你 → Even you now"])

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

    def test_with_complex_and_gerund_after_preposition(self):
        r = analyze_english(
            "With the world already turned into this, what kind of meaning "
            "is there in retreating into a shell and barely surviving?",
            ["turned", "is", "retreating", "surviving"],
        )
        self.assertEqual(r["tense"], "一般现在时")
        joined = "；".join(r["verbs"])
        self.assertIn("turn → turned（过去分词）", joined)
        self.assertIn("be → is（系动词）", joined)
        self.assertIn("retreat → retreating（动名词）", joined)
        self.assertIn("survive → surviving（动名词）", joined)

    def test_fronted_participle_then_main_clause(self):
        r = analyze_english(
            "Holding the blade horizontally in front of her with alertness, "
            "she slowly stepped into this overly magnificent city.",
            ["Holding", "stepped"],
        )
        self.assertEqual(r["tense"], "一般过去时（动词用过去式）")
        joined = "；".join(r["verbs"])
        self.assertIn("hold → Holding（现在分词）", joined)
        self.assertIn("step → stepped（过去式）", joined)

    def test_initial_participle_and_contraction(self):
        r = analyze_english(
            "Even stripped of its fleshly confines, the spirit is unwilling "
            "to journey to the beyond.",
            ["stripped", "is", "journey"],
        )
        self.assertEqual(r["tense"], "一般现在时")
        joined = "；".join(r["verbs"])
        self.assertIn("strip → stripped（过去分词·作状语）", joined)
        self.assertIn("be → is（系动词）", joined)
        self.assertIn("journey（不定式）", joined)

        r2 = analyze_english(
            "With the world already turned into this, what's the point of "
            "sealing oneself away and barely surviving?",
            ["turned", "is", "sealing", "surviving"],
        )
        self.assertEqual(r2["tense"], "一般现在时")
        self.assertIn("seal → sealing（动名词）", "；".join(r2["verbs"]))


if __name__ == "__main__":
    unittest.main()
