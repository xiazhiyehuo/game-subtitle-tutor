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
    find_cet6_words,
    has_broken_english,
    vocab_meaning,
    word_pos,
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

    def test_split_terms_prefer_longest(self):
        tr = Translator({})
        terms = dict(tr._present_terms("进入重灾区后，誓焰机体代谢帕弥什病毒。"))
        self.assertEqual(terms.get("誓焰机体"), "Pyroath frame")
        self.assertNotIn("机体", terms)
        self.assertNotIn("帕弥什", terms)
        lines = tr._glossary_lines("誓焰机体")
        self.assertIn("誓焰机体翻译成 Pyroath frame", lines)

    def test_filter_note_drops_full_sentence(self):
        note = (
            "这是一整句非常长的中文原句用来测试过滤规则到底会不会把它当成短语对照"
            " → This is a whole long English sentence that should not be kept as a note"
        )
        self.assertIsNone(Translator._filter_note(note))
        self.assertEqual(
            Translator._filter_note("露西亚 → Lucia"), "露西亚 → Lucia"
        )

    def test_split_translate_uses_translator_model(self):
        tr = Translator({"translator_model": "hy-mt2:7b", "analysis_model": ""})
        seen = {}

        def fake_chat(messages, **kwargs):
            seen.update(kwargs)
            return "Lucia waved her long blade."

        tr._chat = fake_chat
        tr._split_notes = lambda text, en: {"notes": [], "terms": []}
        data = tr.translate_split("露西亚挥舞长刃。")
        self.assertEqual(seen.get("model"), "hy-mt2:7b")
        self.assertFalse(seen.get("json_mode", True))
        self.assertEqual(data["en"], "Lucia waved her long blade.")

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

    def test_third_person_color_and_noun_lead(self):
        r = analyze_english("The dawn's gentle haze colors the clouds in the sky.")
        self.assertEqual(r["tense"], "一般现在时")
        self.assertIn("color → colors（第三人称单数）", "；".join(r["verbs"]))

        r2 = analyze_english(
            "Lucia took the lead, with Lee and Liv following to protect the Commandant."
        )
        joined = "；".join(r2["verbs"])
        self.assertIn("take → took（过去式）", joined)
        self.assertNotIn("lead", joined)

    def test_empty_verb_hint_falls_back_to_rules(self):
        r = analyze_english(
            "Lucia took the lead, with Lee and Liv following to protect the Commandant.",
            None,
        )
        self.assertEqual(r["tense"], "一般过去时（动词用过去式）")
        self.assertIn("take → took（过去式）", "；".join(r["verbs"]))

    def test_was_copula_is_past(self):
        r = analyze_english("This impact was both sudden and abnormal.")
        self.assertIn("一般过去时", r["tense"])
        self.assertIn("be → was（系动词）", "；".join(r["verbs"]))

    def test_word_pos_from_meaning(self):
        self.assertEqual(word_pos("放弃 (vt.)"), "v.")
        self.assertEqual(word_pos("异常的 (adj.)"), "adj.")
        self.assertEqual(word_pos("流产 (n.)"), "n.")
        self.assertEqual(word_pos("vt. 放弃；n. 放任"), "v./n.")
        self.assertEqual(word_pos("n. 州；a. 国家的"), "n./adj.")
        self.assertEqual(word_pos("没有词性"), "")
        self.assertEqual(word_pos("养育， 培育， 滋养 (n&vt.)"), "n./v.")
        self.assertEqual(
            vocab_meaning("仅仅， 只不过， 几乎不 (adv.)"),
            "仅仅，只不过，几乎不",
        )
        self.assertEqual(vocab_meaning("n. 人口, 人口数"), "人口，人口数")
        self.assertEqual(
            vocab_meaning("vt. 包围, 环绕, 围绕；n. 围绕物"), "包围，环绕，围绕"
        )

    def test_vocab_scan_includes_late_words_and_full_dict(self):
        sentence = (
            "Nurture Zone 368 has a permanent population of no more than 300, "
            "and is a settlement nestled in a basin surrounded by mountains—"
            "so small that it can barely be called a town."
        )
        words = [item["word"].lower() for item in find_cet6_words(sentence, 8)]
        self.assertIn("barely", words)
        self.assertIn("population", words)
        self.assertIn("basin", words)
        self.assertIn("surround", words)
        self.assertIn("nestled", words)
        self.assertNotIn("zone", words)
        top = [item["word"].lower() for item in find_cet6_words(sentence, 4)]
        self.assertIn("barely", top)

    def test_filter_note_drops_long_duplicated_phrase(self):
        note = ("手中那柄单分子振动刃「断虹」 → in his hand the single-molecule "
                "vibration blade in his hand the Broken Rainbow")
        self.assertIsNone(Translator._filter_note(note))


        r = analyze_english("The dawn light gently painted the clouds on the horizon.")
        self.assertEqual(r["tense"], "一般过去时（动词用过去式）")
        joined = "；".join(r["verbs"])
        self.assertIn("paint → painted（过去式）", joined)
        self.assertNotIn("light", joined)


if __name__ == "__main__":
    unittest.main()
