# -*- coding: utf-8 -*-
"""
Game Subtitle Tutor - 屏幕字幕 OCR + 本地大模型翻译/语法解析
无需在线 API Key，全部在本机完成。
"""
import os
import sys
import json
import re
import time
import queue
import ctypes
import random
import hashlib
import difflib
import shutil
import zipfile
import threading
from datetime import datetime

import numpy as np
import mss
import cv2
import requests
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CFG_PATH = os.path.join(BASE_DIR, "config.json")
GLOSSARY_PATH = os.path.join(BASE_DIR, "glossary.json")
LOG_DIR = os.path.join(BASE_DIR, "notes")
CACHE_PATH = os.path.join(BASE_DIR, "translation_cache.json")
SCRIPT_PATH = os.path.join(BASE_DIR, "剧情原文.txt")
CET6_PATH = os.path.join(BASE_DIR, "cet6_words.json")
CET_FULL_PATH = os.path.join(BASE_DIR, "cet_words_full.json")
VERB_E_PATH = os.path.join(BASE_DIR, "verb_e_bases.json")
WORD_CARDS_PATH = os.path.join(BASE_DIR, "word_cards.json")
CACHE_VERSION = 2

BG = "#0c1016"
SRC_FG = "#c3ccd8"
EN_FG = "#ffffff"
NOTE_FG = "#9fb3c8"
ERR_FG = "#ff9a9a"
WARN_FG = "#ffb86b"

DEFAULT_CFG = {
    "region": None,
    "model": "qwen2.5:7b-instruct",
    "fallback_model": "qwen2.5vl:3b",
    "translator_model": "",
    "analysis_model": "",
    "split_translate": False,
    "translation_engine": "",
    "num_ctx": 2048,
    "request_timeout": 180,
    "ollama": "http://127.0.0.1:11434",
    "font_size": 17,
    "note_size": 12,
    "opacity": 0.90,
    "anchor": "above",
    "free_x": None,
    "free_y": None,
    "bar_x": 40,
    "bar_y": 40,
    "show_notes": True,
    "interval": 0.30,
}

def load_glossary():
    """术语表：内置常用词 + 同目录 glossary.json（可选，用户自己加）。"""
    g = dict(DEFAULT_GLOSSARY)
    if os.path.exists(GLOSSARY_PATH):
        try:
            with open(GLOSSARY_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                for k, v in data.items():
                    if str(k).strip() and str(v).strip():
                        g[str(k).strip()] = str(v).strip()
        except Exception:
            pass
    return g


def load_cet6():
    """本地六级词表：word -> {phonetic, meaning}；没有文件时功能自动关闭。"""
    if not os.path.exists(CET6_PATH):
        return {}
    try:
        with open(CET6_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return {
                str(k).lower(): v for k, v in data.items()
                if isinstance(v, dict) and v.get("meaning")
            }
    except Exception:
        pass
    return {}


CET6_WORDS = load_cet6()
# 游戏里的专名/术语，虽然词表里有同形词，但不是六级要考的词义
CET6_SKIP = {"construct", "corrupted", "commandant", "ascendant", "punishing", "forsaken"}

_CET_FULL = None


def load_cet_full():
    """完整 CET-4/CET-6 词库，只给复习模式用，不参与实时浮窗匹配。"""
    if not os.path.exists(CET_FULL_PATH):
        return {}
    try:
        with open(CET_FULL_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        words = data.get("words") if isinstance(data, dict) else None
        if isinstance(words, dict):
            return {
                str(k).lower(): v for k, v in words.items()
                if isinstance(v, dict) and v.get("word") and v.get("meaning")
            }
    except Exception:
        pass
    return {}


def get_cet_full():
    global _CET_FULL
    if _CET_FULL is None:
        _CET_FULL = load_cet_full()
    return _CET_FULL


def load_word_cards():
    if not os.path.exists(WORD_CARDS_PATH):
        return {}
    try:
        with open(WORD_CARDS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return {str(k).lower(): v for k, v in data.items() if isinstance(v, dict)}
    except Exception:
        pass
    return {}


def save_word_cards(cards):
    """词卡缓存：原子写入，避免中途退出留下半个 JSON。"""
    try:
        tmp = WORD_CARDS_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cards, f, ensure_ascii=False, indent=1)
        os.replace(tmp, WORD_CARDS_PATH)
    except Exception:
        pass


def load_verb_e_bases():
    """以 e 结尾的常用动词原形，用来区分 liked→like 和 yawned→yawn。"""
    if not os.path.exists(VERB_E_PATH):
        return set()
    try:
        with open(VERB_E_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return {str(x).lower() for x in data if str(x).strip()}
    except Exception:
        pass
    return set()


VERB_E_BASES = load_verb_e_bases()


def _lemma_candidates(word):
    w = (word or "").lower().strip("'’")
    if w.endswith("'s") or w.endswith("’s"):
        w = w[:-2]
    out = [w]
    if len(w) > 4 and w.endswith("ies"):
        out.append(w[:-3] + "y")
    if len(w) > 4 and w.endswith("es"):
        out.append(w[:-1])
        out.append(w[:-2])
    if len(w) > 3 and w.endswith("s"):
        out.append(w[:-1])
    if len(w) > 4 and w.endswith("ed"):
        base = w[:-2]
        out += [base, base + "e"]
        if len(base) > 3 and base[-1] == base[-2]:
            out.append(base[:-1])
    if len(w) > 5 and w.endswith("ing"):
        base = w[:-3]
        out += [base, base + "e"]
        if len(base) > 3 and base[-1] == base[-2]:
            out.append(base[:-1])
    if len(w) > 4 and w.endswith("ly"):
        out.append(w[:-2])
    if len(w) > 4 and w.endswith("er"):
        out += [w[:-2], w[:-1]]
    if len(w) > 5 and w.endswith("est"):
        out.append(w[:-3])
    # 去重，保持“原形优先”
    seen = set()
    return [x for x in out if x and not (x in seen or seen.add(x))]


def word_pos(meaning):
    """从词义里取词性：兼容词尾 (vt.) 和词首 n./vt./a. 两种格式。"""
    text = meaning or ""
    pmap = {
        "n": "n.", "v": "v.", "vt": "v.", "vi": "v.", "adj": "adj.", "a": "adj.",
        "adv": "adv.", "ad": "adv.", "prep": "prep.", "conj": "conj.",
        "pron": "pron.", "num": "num.", "art": "art.", "aux": "aux.",
        "int": "int.", "abbr": "abbr.",
    }

    def one(tok):
        return pmap.get(tok.lower().strip("."), "")

    m = re.search(r"\(([a-zA-Z&./]+)\)\s*$", text)
    if m:
        found = []
        for tok in re.split(r"[&/]+", m.group(1)):
            got = one(tok)
            if got and got not in found:
                found.append(got)
        if found:
            return "/".join(found[:3])
    found = []
    for tok in re.findall(r"(?:^|[；;]\s*)([a-zA-Z]{1,5})\.\s", text):
        got = one(tok)
        if got and got not in found:
            found.append(got)
    if not found:
        m = re.match(r"\s*([a-zA-Z]{1,5})\.\s", text)
        if m:
            got = one(m.group(1))
            if got:
                found.append(got)
    return "/".join(found[:3])


def vocab_meaning(meaning, limit=18):
    """剥掉词典释义里的词性标记，只留给浮窗看的中文释义。"""
    text = (meaning or "").strip()
    text = re.sub(r"\s*\([^)]*\)\s*$", "", text).strip()
    parts = []
    for seg in re.split(r"[；;]", text):
        seg = re.sub(r"^[a-zA-Z]{1,5}\.\s*", "", seg).strip()
        seg = seg.replace(" ", "").replace(",", "，")
        seg = re.sub(r"，+", "，", seg).strip("，")
        if seg:
            parts.append(seg)
    text = parts[0] if parts else ""
    if len(text) > limit:
        text = text[:limit] + "…"
    return text


BASIC_VERB_BASES = {
    "be", "have", "do", "go", "come", "make", "take", "give", "get", "look",
    "use", "work", "want", "ask", "know", "think", "see", "tell", "leave",
    "put", "meet", "hold", "let", "mean", "feel", "try", "turn", "start",
    "show", "hear", "play", "run", "move", "live", "keep", "bring", "happen",
    "write", "sit", "stand", "lose", "pay", "seem", "set", "end", "face",
    "add", "offer", "carry", "win", "talk", "walk", "help", "pass", "pick",
    "watch", "order", "warm", "rest", "miss", "answer", "stop", "like", "love",
    "open", "close", "study", "learn", "read", "speak", "say", "call", "name",
    "dress", "wash", "clean", "cook", "eat", "drink", "sleep", "wake", "visit",
    "build", "break", "choose", "catch", "teach", "send", "spend", "ride",
    "drive", "climb", "dance", "sing", "paint", "count", "compare", "record",
}


def _fallback_verb_token(token, lookup):
    """词表没收录时，识别常见 -ed/-ied 动词变形，先放进词汇小窗，不编音标和释义。"""
    w = (token or "").lower().strip("'’")
    base = None
    if len(w) > 4 and w.endswith("ied"):
        base = w[:-3] + "y"
    elif len(w) > 4 and w.endswith("ed"):
        b = w[:-2]
        candidates = [b, b + "e"]
        if len(b) > 3 and b[-1] == b[-2]:
            candidates.append(b[:-1])
        base = next((c for c in candidates if c.isalpha() and len(c) >= 3), None)
    if not base or base in lookup or base in BASIC_VERB_BASES:
        return None
    return {
        "word": token,
        "phonetic": "",
        "meaning": "",
        "pos": "v.",
        "_fallback": True,
        "_lemma": base,
    }


def find_cet6_words(text, limit=5):
    """从英文译文里挑词；先查核心词表，再补完整词表，只做词形还原匹配。"""
    full = get_cet_full()
    found = []
    seen = set()
    tokens = re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)?", text or "")
    for i, token in enumerate(tokens):
        # 句中大写词多半是专名/术语，不混进普通词汇表
        if i > 0 and token[:1].isupper():
            continue
        matched = False
        for cand in _lemma_candidates(token):
            if cand in CET6_SKIP:
                continue
            item = CET6_WORDS.get(cand) or full.get(cand)
            if not item:
                continue
            matched = True
            key = item.get("word", cand).lower()
            if key in seen:
                break
            seen.add(key)
            found.append({
                "word": item.get("word", cand),
                "phonetic": item.get("phonetic", ""),
                "meaning": item.get("meaning", ""),
                "pos": word_pos(item.get("meaning", "")),
                "_order": len(found),
            })
            break
        if not matched:
            fb = _fallback_verb_token(token, full)
            if fb:
                key = fb["word"].lower()
                if key not in seen:
                    seen.add(key)
                    fb["_order"] = len(found)
                    found.append(fb)

    def vocab_rank(item):
        if item.get("_fallback"):
            return 4
        p = item.get("pos", "")
        if "adv." in p:
            return 0
        if "adj." in p:
            return 1
        if "v." in p:
            return 2
        return 3

    found.sort(key=lambda item: (vocab_rank(item), item.pop("_order")))
    for item in found:
        item.pop("_fallback", None)
        item.pop("_lemma", None)
    return found[:limit]

def system_prompt(glossary):
    terms = "；".join(f"{k}={v}" for k, v in glossary.items()) or "（无）"
    return (
        "你是游戏字幕的英语学习助手。用户给你一句游戏简体中文台词。\n"
        "如果输入里带【前文】，前文只用来理解指代、称呼和省略，不要翻译前文，"
        "只输出【当前句】的英文。\n"
        "请完成：\n"
        "1. 先理解整句在游戏语境里的意思，再翻译成自然、地道的英文。"
        "避免中式英语、逐字直译和翻译腔；省略的主语、谓语按英语习惯补全，"
        "但不要添加原文没有的信息。保持说话人的语气：口语台词用自然口语，"
        "叙述用叙述语气。若直译会显得生硬，优先译出语气和意图"
        "（例如质问“你究竟是什么东西”可译 What exactly are you?，不必逐字译成 thing）。"
        "指人时不要用 it：女儿、儿子、女孩、男孩等明确性别时用 she/he，"
        "不要因为中文省略主语就一律补 it。"
        "对话里回应对方时，中文省略的主语常常是 you：如果前文是对方在说自己"
        "（例如“我并不是她的女儿，只是寄宿在老师家的学生”），当前句“原来如此，我还以为肯定是女儿来着”"
        "应译 I see. I thought you were definitely her daughter.，不要补成 it 或 my。"
        "亲属称谓不要擅自加 my/your/his/her：只有前文明确说话人与对方的关系时才用所有格，"
        "否则按上下文用 the/a，或保留原文的模糊性；不要凭空添加“我的”。"
        "翻译后自查一遍：如果有中式英语、搭配错误或时态不一致，改成更自然的表达再输出。"
        "时态必须跟原句一致：原句叙述已经发生的事，译文用过去式；不要把过去发生的事改成现在时。"
        "译文必须是纯英文：除术语表里的专有名词外，不要把任何汉字留在译文里；"
        "校训、成语、口号按整体意思译，不要逐字保留中文；"
        "不要把普通中文词（如“天地”“之人”）当成专有名词保留；"
        "口号优先简洁自然，例如“趋近完美之人”可译 approach perfection，不必硬译成 perfect person。"
        "中文“动词+宾语+的+名词”要先判断修饰关系：例如“追着抓走希瓦的构造体”"
        "是“追着那个抓走希瓦的构造体”，不是“追着并抓走希瓦的构造体”。"
        "“观察身后的情况”不要逐字译成 check the situation behind，优先用 check what was behind / see what was happening behind。"
        "“抓走”译成 take away / carry off / abduct，不要只译成 take。\n"
        "“有什么意义”不要逐字译成 what meaning is there，优先用 What's the point of...。\n"
        "2. 写 2-3 条“中文片段 → 英文对应”的对照，对照必须来自译文实际用词；"
        "只做词汇/短语对照，不要解释语法。\n"
        "3. verbs：按译文顺序列出整句实际出现的动词和助动词，包括引号、从句里的动词；"
        "照抄英文形式，例如 [\"are\", \"advancing\", \"must\", \"evacuate\"]；名词、形容词不算。\n"
        "4. terms 只列术语表里出现的专有名词，表外的不列。\n"
        f"【术语表】{terms}\n"
        "只输出 JSON，格式："
        '{"en": "...", "notes": ["中文片段 → 英文对应", "..."], '
        '"verbs": ["are", "advancing"], "terms": [{"cn": "...", "en": "..."}]}\n'
        "示例输入：指挥官，敌人正在向避难所推进。\n"
        "示例输出："
        '{"en": "Commander, the enemies are advancing towards the shelter.", '
        '"notes": ["指挥官 → Commander", "敌人 → the enemies", '
        '"正在向避难所推进 → are advancing towards the shelter"], '
        '"verbs": ["are", "advancing"], '
        '"terms": [{"cn": "指挥官", "en": "Commander"}]}'
    )


BLACKLIST = re.compile(
    r"^(跳过|跳过剧情|自动|自动播放|隐藏|显示|回顾|加入书签|继续|点击.*继续|开始战斗|战斗胜利|行动失败)$"
)
BAD_SUB = ("抵制不良游戏", "拒绝盗版", "适度游戏", "沉迷游戏", "合理安排时间",
           "健康游戏忠告", "开局登录送", "正版", "千抽", "赛年", "限时活动")
UI_NOISE = ("此电脑", "迅雷下载", "选择单个文件", "共享云内容", "本地磁盘",
            "文件资源管理器", "新建文件夹", "控制面板", "任务栏", "开始菜单",
            "应用商店", "Windows 更新", "登录选项", "隐私和安全性",
            "网络和 Internet", "时间和语言", "存储设置", "电源和睡眠",
            "显示设置", "声音设置", "通知和操作", "投影到此电脑", "远程桌面")
# 复习窗/控制条自己也会被截进去，整块丢掉，别让按钮文字混进台词
OCR_SKIP = {"上一句", "下一句", "显示答案", "隐藏答案", "随机", "记住了",
            "取消掌握", "刷新", "复习", "词本", "资源", "预处理",
            "空格", "Shift"}
# 商店/活跃度/背包/委托等菜单字，不是剧情台词；不拦会一直翻译，GPU 满载
MENU_NOISE = ("DAILY ACTIVITY", "Shift /100", "今日活跃度", "消耗100毫升血清",
              "每周精英", "研发券", "补给包", "委托系统", "寒潮预警",
              "宿舍-", "采购商店", "领取奖励", "任务奖励", "背包", "仓库")
# PP-OCRv4 对少数生僻字会稳定认错；只修高频、确定的词，不做全文改写
OCR_FIXES = (("血肉的案白", "血肉的窠臼"), ("血肉的寞白", "血肉的窠臼"),
             ("血肉的窠白", "血肉的窠臼"), ("八哭", "八咫"))
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

DEFAULT_GLOSSARY = {
    "指挥官": "Commander",
    "感染体": "the Infected",
    "构造体": "Construct",
    "保育区": "Nurture Zone",
    "避难所": "Shelter",
    "八咫": "Yata",
    "希瓦": "Shiva",
    "断虹": "Broken Rainbow",
    "大迫正男": "Masao Osako",
    "大迫义弘": "Yoshihiro Osako",
    "大迫组": "Osako Group",
    "幸平": "Kohei",
    "誓焰": "Pyroath",
    "誓焰机体": "Pyroath frame",
    "机体": "frame",
    "思维信标": "thought beacon",
    "意识海": "consciousness sea",
    "意识投射": "consciousness projection",
    "接入": "connect",
    "御园学院": "Imperial Garden Academy",
    "集体昏迷事件": "mass fainting incident",
    "集体昏迷": "mass fainting",
    "重灾区": "heavily infected zone",
}

# 这几个剧情词模型偶尔会原样留在英文里，做确定性替换，避免“the集体昏迷事件”
EN_FIXES = {
    "御园学院": "Imperial Garden Academy",
    "集体昏迷事件": "mass fainting incident",
    "集体昏迷": "mass fainting",
    "大迫正男": "Masao Osako",
    "大迫义弘": "Yoshihiro Osako",
    "大迫组": "Osako Group",
    "幸平": "Kohei",
    "誓焰": "Pyroath",
    "誓焰机体": "Pyroath frame",
    "机体": "frame",
    "思维信标": "thought beacon",
    "意识海": "consciousness sea",
    "意识投射": "consciousness projection",
    "接入": "connect",
}

# 模型已经译错、但错得很稳定的英文，直接纠正
EN_CORRECTIONS = {
    "Hundred Rainbows": "Broken Rainbow",
    "Hachiman": "Yata",
    "Tadashi Oki": "Masao Osako",
}


def fix_stray_quote(en):
    """去掉句首引号有、句尾多出来的那一个引号，并清理标点前空格。"""
    en = (en or "").strip()
    if len(en) >= 2 and en[0] in "'\"" and en[-1] == en[0] and en.count(en[0]) % 2 == 1:
        en = en[:-1].rstrip()
    en = re.sub(r"\s+([.,!?;:])", r"\1", en)
    en = re.sub(r"([.,!?;:])\1+", r"\1", en)
    return en.strip()


def clean_english(en):
    """把模型偶尔留在英文里的已知剧情词换掉；未知汉字仍交给可疑标记。"""
    en = en or ""
    for cn, en_term in EN_FIXES.items():
        if cn in en:
            en = re.sub(
                re.escape(cn),
                lambda m, term=en_term: (
                    (" " if m.string[:m.start()][-1:].isalnum() else "")
                    + term
                    + (" " if m.string[m.end():][:1].isalnum() else "")
                ),
                en,
            )
    for wrong, right in EN_CORRECTIONS.items():
        en = en.replace(wrong, right)
    en = re.sub(r"\b(be|is|are|was|were|been|being)\s+connect\b",
                r"\1 connected", en, flags=re.I)
    en = re.sub(r"\b(multiple|several|many|two|three|four|five)\s+thought beacon\b",
                r"\1 thought beacons", en, flags=re.I)
    # 中文省略号常被模型译成“or. is ...”这种断句，连词后不应有句号
    en = re.sub(r"\b(or|and|but)\.\s+(?=[a-z])", r"\1 ", en)
    if CJK_RE.search(en):
        en = en.replace("天地", " world").replace("之人", " people")
    en = re.sub(r"\s+", " ", en).strip()
    return fix_stray_quote(en)


def clean_notes(notes):
    """对照条的右半边也必须是英文；明显断掉的坏对照直接不显示。"""
    bad_tail = re.compile(r"\b(?:the|a|an|of|to|in|on|at|for|with|by|from)\.(?:\s|$)", re.I)
    bad_cn_tail = set("微的地得很更最又还也都就才在把被让使对向从与和及或而且但却竟居然")
    out = []
    for note in notes or []:
        if isinstance(note, str) and "→" in note:
            cn, en = note.split("→", 1)
            cn = cn.strip()
            if len(cn) >= 2 and cn[-1] in bad_cn_tail:
                continue
            en = clean_english(en)
            if CJK_RE.search(en) or bad_tail.search(en) or not re.search(r"[A-Za-z]", en):
                continue
            out.append(f"{cn} → {en}")
        else:
            out.append(note)
    return out


def has_broken_english(en):
    """识别模型把对照/箭头写进译文，或把同一短语重复两遍的坏输出。"""
    en = en or ""
    if "->" in en or "→" in en:
        return True
    words = re.findall(r"[A-Za-z']+", en.lower())
    if len(words) < 6:
        return False
    for n in (2, 3, 4):
        for i in range(len(words) - 2 * n + 1):
            if words[i:i + n] == words[i + n:i + 2 * n]:
                return True
    return False


# ---------------- 英文语法小工具（规则版，不依赖大模型） ----------------
AUX_BE = {"am", "is", "are", "was", "were", "be", "been", "being"}
AUX_HAVE = {"have", "has", "had", "having"}
MODALS = {"will", "would", "shall", "should", "can", "could", "may", "might", "must"}
CONTRACTIONS = {
    "what's": ["what", "is"], "that's": ["that", "is"], "it's": ["it", "is"],
    "he's": ["he", "is"], "she's": ["she", "is"], "there's": ["there", "is"],
    "where's": ["where", "is"], "who's": ["who", "is"], "how's": ["how", "is"],
    "i'm": ["i", "am"], "we're": ["we", "are"], "they're": ["they", "are"],
    "you're": ["you", "are"], "isn't": ["is", "not"], "aren't": ["are", "not"],
    "wasn't": ["was", "not"], "weren't": ["were", "not"], "don't": ["do", "not"],
    "doesn't": ["does", "not"], "didn't": ["did", "not"], "can't": ["can", "not"],
    "couldn't": ["could", "not"], "won't": ["will", "not"], "wouldn't": ["would", "not"],
    "shouldn't": ["should", "not"], "haven't": ["have", "not"], "hasn't": ["has", "not"],
    "hadn't": ["had", "not"], "let's": ["let", "us"],
}

VERBS = set("""
be have do say go come make take give get see know think tell find become begin run hold keep stand
understand lose meet pay send build break bring buy catch choose drive eat fall feel fight fly forget
grow hear hit hurt lead let lie light mean put read ride rise sell set shoot show shut sing sit sleep
speak spend spread steal strike strip swim teach throw wake wear win write withdraw creep draw flee
evacuate advance retreat devour linger cross consume swallow protect survive destroy infect corrupt
awaken escape rescue save defend attack pursue capture release arrive return leave stay wait hurry
move reach enter open close lock fire kill die live breathe remember love fear hope believe trust
need want try fail search explore approach glance chase check look watch listen touch carry receive fix clean wash cook drink walk jump step
climb travel follow guide hide cover turn change remain seem appear happen exist belong decide plan
prepare promise refuse accept allow order command warn explain describe report announce confirm deny
admit agree argue discuss join repeat finish continue start stop end rise sink hang drop lift push
pull drag beat shake spin roll slide slip bend twist grab seize grasp point wave nod smile laugh cry
scream shout whisper sigh inhale exhale perish wound heal cure invade occupy free bind tie cut tear
burn freeze melt flow pour fill empty float
spill drench scatter echo shine glow fade tremble shatter collapse crumble rot decay
color paint render illuminate
""".split())

IRREG = {
    "be": ("was", "been"), "have": ("had", "had"), "do": ("did", "done"),
    "say": ("said", "said"), "go": ("went", "gone"), "come": ("came", "come"),
    "make": ("made", "made"), "take": ("took", "taken"), "give": ("gave", "given"),
    "get": ("got", "got"), "see": ("saw", "seen"), "know": ("knew", "known"),
    "think": ("thought", "thought"), "tell": ("told", "told"), "find": ("found", "found"),
    "become": ("became", "become"), "begin": ("began", "begun"), "run": ("ran", "run"),
    "hold": ("held", "held"), "keep": ("kept", "kept"), "stand": ("stood", "stood"),
    "understand": ("understood", "understood"), "lose": ("lost", "lost"),
    "meet": ("met", "met"), "pay": ("paid", "paid"), "send": ("sent", "sent"),
    "build": ("built", "built"), "break": ("broke", "broken"), "bring": ("brought", "brought"),
    "buy": ("bought", "bought"), "catch": ("caught", "caught"), "choose": ("chose", "chosen"),
    "drive": ("drove", "driven"), "eat": ("ate", "eaten"), "fall": ("fell", "fallen"),
    "feel": ("felt", "felt"), "fight": ("fought", "fought"), "fly": ("flew", "flown"),
    "forget": ("forgot", "forgotten"), "grow": ("grew", "grown"), "hear": ("heard", "heard"),
    "hit": ("hit", "hit"), "hurt": ("hurt", "hurt"), "lead": ("led", "led"),
    "let": ("let", "let"), "lie": ("lay", "lain"), "light": ("lit", "lit"),
    "mean": ("meant", "meant"), "put": ("put", "put"), "read": ("read", "read"),
    "ride": ("rode", "ridden"), "rise": ("rose", "risen"), "sell": ("sold", "sold"),
    "set": ("set", "set"), "shoot": ("shot", "shot"), "show": ("showed", "shown"),
    "shut": ("shut", "shut"), "sing": ("sang", "sung"), "sit": ("sat", "sat"),
    "sleep": ("slept", "slept"), "speak": ("spoke", "spoken"), "spend": ("spent", "spent"),
    "spread": ("spread", "spread"), "steal": ("stole", "stolen"), "strike": ("struck", "struck"),
    "swim": ("swam", "swum"), "teach": ("taught", "taught"), "throw": ("threw", "thrown"),
    "wake": ("woke", "woken"), "wear": ("wore", "worn"), "win": ("won", "won"),
    "write": ("wrote", "written"), "withdraw": ("withdrew", "withdrawn"),
    "creep": ("crept", "crept"), "draw": ("drew", "drawn"), "flee": ("fled", "fled"),
    "leave": ("left", "left"),
}
IRREG_REV = {}
for _b, (_p, _pp) in IRREG.items():
    IRREG_REV.setdefault(_p, (_b, "过去式"))
    IRREG_REV.setdefault(_pp, (_b, "过去分词"))
    VERBS.add(_b)


def _guess_base(w):
    cands = []
    if w.endswith("ied") and len(w) > 4:
        cands.append((w[:-3] + "y", "过去式/过去分词"))
    if w.endswith("ed") and len(w) > 3:
        cands.append((w[:-2], "过去式/过去分词"))
        cands.append((w[:-1], "过去式/过去分词"))
        if len(w) > 4 and w[-3] == w[-4]:
            cands.append((w[:-3], "过去式/过去分词"))
    if w.endswith("ing") and len(w) > 4:
        cands.append((w[:-3], "现在分词"))
        cands.append((w[:-3] + "e", "现在分词"))
        if len(w) > 5 and w[-4] == w[-5]:
            cands.append((w[:-4], "现在分词"))
    if w.endswith("ies") and len(w) > 4:
        cands.append((w[:-3] + "y", "第三人称单数"))
    if w.endswith("es") and len(w) > 3:
        cands.append((w[:-2], "第三人称单数"))
    if w.endswith("s") and not w.endswith("ss") and len(w) > 2:
        cands.append((w[:-1], "第三人称单数"))
    for base, form in cands:
        if base in VERBS and base != w:
            return base, form
    return None


def analyze_english(sentence, verb_words=None):
    """从英文句子中提取时态、语态、动词原形。纯规则，不调用模型。
    verb_words: 模型给出的句中动词/助动词（原样），用于避免把名词误判为动词。"""
    raw_tokens = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", sentence or "")
    tokens = []
    for t in raw_tokens:
        tokens.extend(CONTRACTIONS.get(t.lower(), [t]))
    low = [t.lower() for t in tokens]
    n = len(tokens)
    if n == 0:
        return {"tense": "", "verbs": [], "voice": ""}
    allowed = set()
    for _v in (verb_words or []):
        for _part in re.split(r"[\s/]+", str(_v).strip()):
            if _part:
                allowed.add(_part.lower())
    strict = verb_words is not None
    allowed_bases = set(allowed)
    for _w in list(allowed):
        _p = _guess_base(_w)
        if _p:
            allowed_bases.add(_p[0])

    def _allowed(lw):
        if lw in allowed:
            return True
        _p = _guess_base(lw)
        return bool(_p and _p[0] in allowed_bases)

    def _naive(lw):
        """模型认定是动词但词表里没有时的兜底，按词尾猜原形和形态。"""
        if lw.endswith("ied") and len(lw) > 4:
            return lw[:-3] + "y", "过去式"
        if lw.endswith("ed") and len(lw) > 3:
            plain = lw[:-2]
            with_e = lw[:-1]
            if with_e in VERB_E_BASES or with_e in VERBS:
                return with_e, "过去式"
            if len(lw) > 4 and lw[-3] == lw[-4]:
                return lw[:-3], "过去式"
            return plain, "过去式"
        if lw.endswith("ing") and len(lw) > 4:
            return lw[:-3], "现在分词"
        if lw.endswith("s") and not lw.endswith("ss") and len(lw) > 2:
            return lw[:-1], "第三人称单数"
        return lw, "原形"
    FRAG_START = {"at", "in", "on", "under", "with", "without", "from", "through",
                  "across", "beneath", "above", "below", "inside", "outside", "after",
                  "before", "during", "among", "over", "to", "of", "by", "for", "into",
                  "onto", "upon", "within", "beyond", "behind"}
    SUBJ_PRON = {"i", "you", "he", "she", "it", "we", "they", "this", "that",
                 "these", "those", "there", "who", "which"}
    DETS_FRAG = {"the", "a", "an", "this", "that", "these", "those", "my", "your",
                 "his", "her", "its", "our", "their"}
    PREP_HINT = {"in", "with", "by", "on", "at", "from", "of", "over", "under",
                 "across", "through", "around", "beneath", "above", "below",
                 "into", "onto", "upon", "within", "beyond", "behind", "without"}

    def _segment_has_finite(clause):
        if not clause:
            return False
        cl = [x.lower() for x in clause]
        si = None
        if cl[0] in SUBJ_PRON or clause[0][:1].isupper():
            si = 0
        elif cl[0] in DETS_FRAG and len(cl) > 1:
            si = 1
        if si is None:
            return False
        for j in range(si + 1, min(si + 5, len(cl))):
            w = cl[j]
            if w in PREP_HINT:
                # 已经越过谓语进入介词短语，后面的名词/三单形式不算谓语
                return False
            if w in ("not", "never", "also", "only", "just", "still", "even"):
                continue
            if w == "to":
                return False
            parsed = IRREG_REV.get(w)
            if parsed:
                form = parsed[1]
            else:
                parsed = _guess_base(w)
                if parsed:
                    form = parsed[1]
                elif strict and _allowed(w):
                    form = _naive(w)[1]
                else:
                    continue
            if not form.startswith(("过去式", "原形", "第三人称单数")):
                continue
            nxt = cl[j + 1] if j + 1 < len(cl) else ""
            # the building drenched in cries：-ed 后接介词，仍是分词定语
            if w.endswith("ed") and nxt in PREP_HINT:
                continue
            return True
        return False

    def _has_finite_clause():
        """逗号后是否有“主语 + 限定动词”，避免把 In..., Yata yawned and sat...
        这种完整句误判成介词短语片段。"""
        text = sentence or ""
        for m in re.finditer(r"[,，]", text):
            clause = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text[m.end():])
            if _segment_has_finite(clause):
                return True
        return False

    # 片段判断：整句以介词开头、没有助动词/情态动词、也没有主语代词，
    # 且逗号后没有“主语 + 限定动词”时，才按旁白片段处理。
    fragment_mode = (
        low[0] in FRAG_START
        and not any(w in AUX_BE or w in AUX_HAVE or w in MODALS for w in low)
        and not any(w in SUBJ_PRON for w in low)
        and not _has_finite_clause()
    )
    PREPS = {"in", "with", "by", "on", "at", "from", "of", "over", "under",
             "across", "through", "around", "beneath", "above", "below",
             "into", "onto", "upon", "within", "beyond", "behind", "without",
             "after", "before", "during", "among", "between", "for", "to"}
    ADVERBS = {"barely", "almost", "only", "just", "still", "even", "not", "never",
               "always", "often", "really", "simply", "quietly", "slowly", "softly",
               "gently", "heavily", "warmly", "brightly"}

    def _prev_form(idx):
        for _it in reversed(items):
            if _it[0] < idx:
                return _it[3]
        return ""

    def _with_complex(idx):
        """with + 名词 + 分词；中间出现主语代词就说明 with 只是状语。"""
        for k in range(max(0, idx - 5), idx):
            if low[k] == "with":
                return not any(w in SUBJ_PRON for w in low[k + 1:idx])
        return False

    items = []  # (index, surface, base, form)
    for i, w in enumerate(tokens):
        lw = low[i]
        if lw in AUX_BE:
            items.append((i, w, "be", "助动词"))
        elif lw in AUX_HAVE:
            items.append((i, w, "have", "助动词"))
        elif lw in MODALS:
            items.append((i, w, lw, "情态动词"))
        elif strict and not _allowed(lw):
            continue
        elif i > 0 and w[:1].isupper() and lw not in VERBS:
            # 句中大写词多为专有名词（如 the Corrupted），不当动词处理
            continue
        elif lw in IRREG_REV:
            base, form = IRREG_REV[lw]
            prev = low[max(0, i - 4):i]
            if lw == "lead" and i > 0 and low[i - 1] == "the" and (
                    i + 1 >= n or low[i + 1] in PREPS or low[i + 1] in
                    ("and", "or", "with", "while", "as", "to", "of")):
                # took the lead / the lead of...：这里是名词，不是动词
                continue
            if lw == "light" and i + 1 < n and (
                    low[i + 1] in ADVERBS or _guess_base(low[i + 1])):
                # the dawn light gently painted...：light 是名词
                continue
            if any(p in ("have", "has", "had", "be", "been", "is", "are", "was", "were") for p in prev):
                form = "过去分词"
            elif "with" in low[max(0, i - 3):i]:
                # with + 名词 + 过去分词（with 复合结构），不是一般过去时
                form = "过去分词"
            elif fragment_mode and form in ("过去式", "过去分词"):
                form = "过去分词·作定语"
            items.append((i, w, base, form))
        else:
            parsed = _guess_base(lw)
            if parsed:
                base, form = parsed
                if form == "现在分词":
                    prev = low[i - 1] if i > 0 else ""
                    prev2 = low[i - 2] if i > 1 else ""
                    if prev in PREPS or (prev in ADVERBS and prev2 in ("and", "or")
                                         and _prev_form(i) == "动名词"):
                        # in retreating / without saying / and barely surviving：
                        # 介词后面是动名词，不是进行时
                        form = "动名词"
                if form.startswith("过去式"):
                    prev = low[max(0, i - 5):i]
                    if (lw.endswith("ed") and i + 1 < n and i > 0
                            and low[i + 1] in ("zone", "area", "region", "people",
                                               "civilians", "population")
                            and low[i - 1].endswith("ly")):
                        # heavily infected zone：-ed 是形容词，不是谓语
                        continue
                    if any(p in ("have", "has", "had", "be", "been", "is", "are", "was", "were") for p in prev):
                        form = "过去分词"
                    elif _with_complex(i):
                        # with + 名词 + 过去分词（with 复合结构），不是一般过去时
                        form = "过去分词"
                    elif (all(p in ("even", "if", "once", "when", "though", "although",
                                   "after", "before", "while", "unless", "since", "because", "as")
                                   for p in low[:i])
                          and i + 1 < n and low[i + 1] in PREPS):
                        # Even (if) stripped of... / Driven by...：句首过去分词作状语
                        form = "过去分词·作状语"
                    elif fragment_mode:
                        form = "过去分词·作定语"
                    else:
                        form = "过去式"
                items.append((i, w, base, form))
            elif lw in VERBS:
                if lw == "lead" and i > 0 and low[i - 1] == "the" and (
                        i + 1 >= n or low[i + 1] in PREPS or low[i + 1] in
                        ("and", "or", "with", "while", "as", "to", "of")):
                    continue
                if lw == "light" and i + 1 < n and (
                        low[i + 1] in ADVERBS or _guess_base(low[i + 1])):
                    continue
                # to + 动词原形是不定式；情态动词后仍是原形
                form = "不定式" if i > 0 and low[i - 1] == "to" else "原形"
                items.append((i, w, lw, form))
            elif strict and _allowed(lw):
                base, form = _naive(lw)
                if form == "原形" and i > 0 and low[i - 1] == "to":
                    form = "不定式"
                if form in ("过去式", "过去分词"):
                    prev = low[max(0, i - 5):i]
                    if any(p in ("have", "has", "had", "be", "been", "is", "are", "was", "were") for p in prev):
                        form = "过去分词"
                    elif _with_complex(i):
                        form = "过去分词"
                    elif fragment_mode:
                        form = "过去分词·作定语"
                elif form == "现在分词":
                    prev = low[i - 1] if i > 0 else ""
                    prev2 = low[i - 2] if i > 1 else ""
                    if prev in PREPS or (prev in ADVERBS and prev2 in ("and", "or")
                                         and _prev_form(i) == "动名词"):
                        form = "动名词"
                items.append((i, w, base, form))

    # 片段里模型常不列分词，补一层：-ed/-ing 且后面紧跟介词、前面不是限定词的，按分词定语收进来
    if fragment_mode:
        PREPS = {"in", "with", "by", "on", "at", "from", "of", "over", "under",
                 "across", "through", "around", "beneath", "above", "below"}
        DETS = {"the", "a", "an", "this", "that", "these", "those", "my", "your",
                "his", "her", "its", "our", "their"}
        have = {it[0] for it in items}
        for i, w in enumerate(tokens):
            if i in have:
                continue
            lw = low[i]
            nxt = low[i + 1] if i + 1 < n else ""
            prev = low[i - 1] if i > 0 else ""
            if nxt not in PREPS or prev in DETS:
                continue
            if not (lw.endswith("ed") or lw.endswith("ing")):
                continue
            parsed = _guess_base(lw)
            if not parsed:
                continue
            base, form = parsed
            form = "过去分词·作定语" if form.startswith("过去") else "现在分词·作定语"
            items.append((i, w, base, form))

    imap = {it[0]: it for it in items}
    # be 后面接现在/过去分词才算助动词；否则是系动词（如 there is / is the color）
    for k, it in enumerate(items):
        if it[2] != "be" or it[3] != "助动词":
            continue
        nxt = None
        for j in range(it[0] + 1, min(it[0] + 5, n)):
            if j in imap:
                nxt = imap[j]
                break
        if not nxt or nxt[3] not in ("现在分词", "过去分词"):
            items[k] = (it[0], it[1], "be", "系动词")
    imap = {it[0]: it for it in items}

    def next_item(idx, pred, span=4):
        for j in range(idx + 1, min(idx + 1 + span, n)):
            if j in imap and pred(imap[j]):
                return j
        return None

    tenses = []
    voice = "主动"
    # 完成时
    for i, lw in enumerate(low):
        if lw in ("have", "has", "had"):
            j = None
            for k in range(i + 1, min(i + 5, n)):
                it = imap.get(k)
                if it and it[3] == "过去分词":
                    j = k
                    break
            if j is not None:
                tenses.append("现在完成时（%s + 过去分词）" % lw if lw in ("have", "has")
                              else "过去完成时（had + 过去分词）")
    # 进行时
    for i, lw in enumerate(low):
        if lw in AUX_BE:
            # there is / is there：be 是谓语，不是进行时助动词
            if (i > 0 and low[i - 1] == "there") or (i + 1 < n and low[i + 1] == "there"):
                continue
            j = next_item(i, lambda it: it[3] == "现在分词")
            if j is not None:
                tenses.append("现在进行时（%s + 现在分词）" % lw if lw in ("am", "is", "are")
                              else "过去进行时（%s + 现在分词）" % lw)
    # 只有分词、没有助动词的片段：分词不是谓语，别标成进行时
    if fragment_mode:
        tenses = [t for t in tenses if "进行时" not in t]
    # 将来时
    if any(w in ("will", "shall") for w in low):
        tenses.append("一般将来时（will/shall + 动词原形）")
    # 被动
    for i, lw in enumerate(low):
        if lw in AUX_BE:
            if (i > 0 and low[i - 1] == "there") or (i + 1 < n and low[i + 1] == "there"):
                continue
            if next_item(i, lambda it: it[3] == "过去分词") is not None:
                voice = "被动"
                break
    # be 的过去式 + 过去分词：一般过去时的被动
    for i, lw in enumerate(low):
        if lw in ("was", "were"):
            if (i > 0 and low[i - 1] == "there") or (i + 1 < n and low[i + 1] == "there"):
                continue
            if next_item(i, lambda it: it[3] == "过去分词") is not None:
                tenses.append("一般过去时（was/were + 过去分词，被动）")
                break
    # be 的过去式作系动词（was/were + 表语）也是过去时
    if any(it[2] == "be" and it[3] == "系动词" and it[1].lower() in ("was", "were")
           for it in items):
        tenses.append("一般过去时（was/were + 表语）")
    # 一般过去时
    if any(it[3] == "过去式" for it in items):
        tenses.append("一般过去时（动词用过去式）")
    has_finite = any(it[3] in ("原形", "第三人称单数", "过去式", "情态动词", "助动词", "系动词") for it in items)
    if not tenses:
        tenses.append("一般现在时" if has_finite else "无明显谓语（句子片段）")
    tenses = list(dict.fromkeys(tenses))

    shown = []
    seen = set()
    for _, surface, base, form in items:
        key = (base, form)
        if key in seen:
            continue
        seen.add(key)
        if form in ("原形", "不定式"):
            shown.append("%s（%s）" % (base, form))
        elif form == "情态动词":
            shown.append("%s（情态动词）" % base)
        elif form == "助动词":
            if base == surface.lower():
                shown.append("%s（助动词）" % surface)
            else:
                shown.append("%s → %s（助动词）" % (base, surface))
        else:
            shown.append("%s → %s（%s）" % (base, surface, form))
        if len(shown) >= 5:
            break

    return {"tense": "；".join(tenses), "verbs": shown, "voice": voice}


def set_dpi_aware():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def set_low_priority():
    """OCR 是突发 CPU 活，降一档让游戏/音频线程先跑。"""
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        kernel32.SetPriorityClass.restype = ctypes.c_bool
        handle = kernel32.GetCurrentProcess()
        kernel32.SetPriorityClass(handle, 0x00004000)
    except Exception:
        pass


def virtual_screen():
    """整个虚拟桌面（含副屏）的物理像素范围：x, y, w, h。"""
    u = ctypes.windll.user32
    try:
        return (u.GetSystemMetrics(76), u.GetSystemMetrics(77),
                u.GetSystemMetrics(78), u.GetSystemMetrics(79))
    except Exception:
        return (0, 0, u.GetSystemMetrics(0), u.GetSystemMetrics(1))


def load_cfg():
    cfg = dict(DEFAULT_CFG)
    if os.path.exists(CFG_PATH):
        try:
            with open(CFG_PATH, "r", encoding="utf-8") as f:
                cfg.update(json.load(f))
        except Exception:
            pass
    return cfg


def save_cfg(cfg):
    try:
        with open(CFG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def norm_key(text):
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", text or "")


def clean_ocr_text(text):
    """只收拾 OCR 的重复虚词/标点，不改正常叠词（人人、天天、看看）。"""
    text = (text or "").strip()
    for old, new in OCR_FIXES:
        text = text.replace(old, new)
    text = re.sub(r"([是的了在和不就都也又很还只我你他她它这那哪谁])\1+", r"\1", text)
    text = re.sub(r"([，。！？；：、])\1+", r"\1", text)
    text = re.sub(r"(?:空格|Shift|空格Shift)+$", "", text).strip()
    return text


def ocr_quality(text):
    """给两次 OCR 结果打分：完整句、汉字多、重复字少的优先。"""
    text = clean_ocr_text(text)
    if not text:
        return -999
    score = len(CJK_RE.findall(text)) * 2
    if re.search(r"[。！？…]$", text):
        score += 8
    elif re.search(r"[，、；：]$", text):
        score += 1
    score -= len(re.findall(r"(.)\1", text)) * 2
    return score


def pick_better_ocr(a, b, prefer_b=False):
    a, b = clean_ocr_text(a), clean_ocr_text(b)
    if not a:
        return b
    if not b:
        return a
    ka = (ocr_quality(a), len(a))
    kb = (ocr_quality(b), len(b))
    if kb > ka:
        return b
    if ka > kb:
        return a
    # 同分时优先第二次（放大图）结果：小字/形近字通常更准
    return b if (prefer_b and b != a) else a


def load_cache():
    if not os.path.exists(CACHE_PATH):
        return {}
    try:
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        if int(data.get("version", 1)) < CACHE_VERSION:
            return {}
        entries = data.get("entries")
        if isinstance(entries, dict):
            return entries
        return {}
    except Exception:
        pass
    return {}


def save_cache(entries):
    try:
        tmp = CACHE_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"version": CACHE_VERSION, "entries": entries}, f,
                      ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp, CACHE_PATH)
    except Exception:
        pass


def quality_flags(src, data):
    """实时规则版质检：只标“值得人看一眼”的句子，不假装能判对错。"""
    flags = []
    src = (src or "").strip()
    en = (data.get("en") or "").strip()
    if not en:
        flags.append("译文为空")
        return flags
    if CJK_RE.search(en):
        flags.append("英文残留汉字")
    if data.get("_fallback"):
        flags.append("模型 JSON 不完整")
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", en)
    cn_len = len(CJK_RE.findall(src))
    if cn_len >= 6 and len(words) <= 2:
        flags.append("译文过短")
    elif cn_len >= 10 and len(en) < max(8, cn_len * 0.35):
        flags.append("译文明显偏短")
    analysis = data.get("analysis") or {}
    tense = str(analysis.get("tense") or "")
    # 很短的台词/感叹/省略句本来就可能没有完整主谓，不要一律报警
    if cn_len >= 10 and len(words) >= 5:
        if "无明显谓语" in tense or "句子片段" in tense:
            flags.append("语法：缺完整谓语")
        if not analysis.get("verbs"):
            flags.append("语法：未识别到动词")
    if re.search(r"\b(?:Eight Cries|Eight Cry|Eightcrying|Bakku|Shiwa|Hachi-koo|Ba Kue)\b", en, re.I):
        flags.append("专名译法可能未统一")
    if "构造体" in src and re.search(r"\bconstruct\b", en):
        flags.append("术语 Construct 未大写")
    return flags



def parse_json_reply(s):
    s = (s or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        d = json.loads(s)
        parsed_ok = True
    except Exception:
        parsed_ok = False
        m = re.search(r"\{.*\}", s, re.S)
        try:
            d = json.loads(m.group(0)) if m else {}
        except Exception:
            d = {}
    if not isinstance(d, dict):
        d = {}
    d["_fallback"] = not parsed_ok
    if not parsed_ok:
        # 模型有时会在英文里塞未转义的引号，导致 JSON 非法；
        # 按固定字段顺序把 en 整段抠出来，避免整句变成原始 JSON。
        m = re.search(r'"en"\s*:\s*"(.*?)(?:"|\')\s*,\s*"notes"', s, re.S)
        if m:
            d["en"] = m.group(1)
            if not d.get("notes"):
                m_n = re.search(r'"notes"\s*:\s*\[(.*?)\]\s*,\s*"verbs"', s, re.S)
                if m_n:
                    d["notes"] = re.findall(r'"((?:[^"\\]|\\.)*)"', m_n.group(1))
            if not d.get("verbs"):
                m_v = re.search(r'"verbs"\s*:\s*\[(.*?)\]', s, re.S)
                if m_v:
                    d["verbs"] = re.findall(r'"((?:[^"\\]|\\.)*)"', m_v.group(1))
    if not d.get("en"):
        d["en"] = s[:300]
    notes = []
    for n in d.get("notes") or []:
        s2 = str(n).strip()
        if not s2:
            continue
        if s2.lower().startswith("terms") or s2.startswith("术语："):
            continue
        notes.append(s2)
    d["notes"] = notes[:3]
    d["verbs"] = [str(v).strip() for v in (d.get("verbs") or []) if str(v).strip()][:12]
    terms = []
    for t in d.get("terms") or []:
        if isinstance(t, dict):
            cn = str(t.get("cn", "")).strip()
            en = str(t.get("en", "")).strip()
            if cn and en:
                terms.append({"cn": cn, "en": en})
        elif isinstance(t, str) and t.strip():
            s2 = t.strip()
            for sep in ("=", "＝", "："):
                if sep in s2:
                    cn, en = s2.split(sep, 1)
                    if cn.strip() and en.strip():
                        terms.append({"cn": cn.strip(), "en": en.strip()})
                    break
    d["terms"] = [t for t in terms if t.get("cn") in GLOSSARY][:6]
    return d


def format_collocations(coll):
    """把模型/旧缓存里的搭配统一成“英文 —— 中文”字符串。"""
    if isinstance(coll, str):
        coll = re.split(r"[;；\n]+", coll)
    if isinstance(coll, dict):
        coll = [coll]
    if not isinstance(coll, (list, tuple)):
        return []
    out = []
    for x in coll:
        if isinstance(x, dict):
            en = str(x.get("en") or x.get("phrase") or "").strip()
            cn = str(x.get("cn") or x.get("meaning") or "").strip()
            if en:
                out.append(en + (" —— " + cn if cn else ""))
        else:
            s = str(x).strip()
            if s:
                out.append(s)
    return out[:3]


def parse_example_reply(s):
    s = (s or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        d = json.loads(s)
    except Exception:
        m = re.search(r"\{.*\}", s, re.S)
        try:
            d = json.loads(m.group(0)) if m else {}
        except Exception:
            d = {}
    if not isinstance(d, dict):
        d = {}
    return {
        "example": str(d.get("example", "") or "").strip(),
        "translation": str(d.get("translation", "") or "").strip(),
        "usage": str(d.get("usage", "") or "").strip(),
        "collocations": format_collocations(d.get("collocations", [])),
    }


class Ocr:
    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR
        # 默认配置会把短边放大到 736，1814x259 会被拉成超大图，单次要 1.5 秒。
        # 限制长边 + 固定 4 线程后约 150ms，字幕一闪而过也能抓到。
        self.engine = RapidOCR(
            det_limit_side_len=1280,
            det_limit_type="max",
            intra_op_num_threads=4,
            inter_op_num_threads=4,
            text_score=0.32,
        )

    @staticmethod
    def _overlap(a, b):
        """两个框的交集占较小框的比例；用来丢掉同一行的重复框。"""
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        iw = max(0, min(ax2, bx2) - max(ax1, bx1))
        ih = max(0, min(ay2, by2) - max(ay1, by1))
        inter = iw * ih
        small = min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1))
        return inter / small if small > 0 else 0.0

    def _read_once(self, img_bgr):
        try:
            result, _ = self.engine(img_bgr)
        except Exception:
            return ""
        if not result:
            return ""
        raw = []
        for box, text, score in result:
            if score is not None and float(score) < 0.30:
                continue
            text = (text or "").strip()
            if not text or text in OCR_SKIP:
                continue
            # 纯符号/单个字母通常是边框、图标，不是台词
            if not CJK_RE.search(text) and len(text) <= 2:
                continue
            try:
                xs = [p[0] for p in box]
                ys = [p[1] for p in box]
                rect = (min(xs), min(ys), max(xs), max(ys))
            except Exception:
                rect = (0, 0, 0, 0)
            raw.append((len(text), float(score or 0), rect, text))
        # 同一行经常被检出“整行 + 半行”两个框，直接拼接会出现“是是”这种重复。
        # 文本长的优先，和已保留框重叠超过 60% 的短框丢掉。
        kept = []
        for n, score, rect, text in sorted(raw, key=lambda x: (x[0], x[1]), reverse=True):
            if any(self._overlap(rect, k[2]) > 0.60 for k in kept):
                continue
            kept.append((n, score, rect, text))
        kept.sort(key=lambda x: (round(x[2][1] / 18.0), x[2][0]))
        text = " ".join(t for _, _, _, t in kept)
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
        text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[，。！？、；：,.!?])", "", text)
        text = re.sub(r"(?<=[，。！？、；：,.!?])\s+(?=[\u4e00-\u9fff])", "", text)
        text = re.sub(r"[·….]{2,}\s*$", "……", text)
        return clean_ocr_text(text.strip())

    def read(self, img_bgr):
        text = self._read_once(img_bgr)
        # 小字/艺术字放大 2 倍再读一次：实测能把“蒙绕”读回“萦绕”，
        # 只多花约 30ms，所以每次都用放大图做第二意见。
        try:
            up = cv2.resize(img_bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            text2 = self._read_once(up)
        except Exception:
            text2 = ""
        return pick_better_ocr(text, text2, prefer_b=True)


class Translator:
    def __init__(self, cfg):
        self.cfg = cfg
        self.glossary = load_glossary()

    def _chat(self, messages, json_mode=True, temperature=0.1, num_predict=260, model=None):
        base = self.cfg["ollama"].rstrip("/")
        payload = {
            "model": model or self.cfg["model"],
            "messages": messages,
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
                "num_ctx": int(self.cfg.get("num_ctx", 4096)),
            },
        }
        if json_mode:
            payload["format"] = "json"
        r = requests.post(base + "/api/chat", json=payload,
                          timeout=float(self.cfg.get("request_timeout", 180)))
        r.raise_for_status()
        return (r.json().get("message") or {}).get("content") or ""

    def _request(self, text, system_prompt, json_mode=True):
        content = self._chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text},
            ],
            json_mode=json_mode,
        )
        return parse_json_reply(content)

    def _present_terms(self, text):
        present = []
        for cn, en in self.glossary.items():
            pos = (text or "").find(cn)
            if pos >= 0:
                # 同一位置时先给长词，避免“机体”抢在“誓焰机体”前面
                present.append((pos, -len(cn), cn, en))
        present.sort()
        picked = []
        for pos, _, cn, en in present:
            # “帕弥什病毒”出现时不再重复给“帕弥什”
            if any(cn in longer for _, _, longer, _ in picked):
                continue
            picked.append((pos, -len(cn), cn, en))
        return [(cn, en) for _, _, cn, en in picked]

    def _glossary_lines(self, text):
        """只把原句里实际出现的术语塞给翻译模型，避免术语表太长干扰输出。"""
        return [f"{cn}翻译成 {en}" for cn, en in self._present_terms(text)]

    @staticmethod
    def _filter_note(note):
        if not isinstance(note, str) or "→" not in note:
            return None
        left, right = [x.strip() for x in note.split("→", 1)]
        if not left or not right:
            return None
        if CJK_RE.search(right) or left == right:
            return None
        # 小模型偶尔把整句中文和整句英文当“对照”，这种不要
        if len(left) > 17 or len(right.split()) > 10:
            return None
        return f"{left} → {right}"

    def _split_notes(self, text, en):
        """小模型只做词汇/短语对照，不负责语法；语法仍由 analyze_english 规则算。"""
        notes = []
        terms = []
        seen_notes = set()
        seen_terms = set()

        def add_note(note):
            fixed = self._filter_note(note)
            if not fixed:
                return
            key = fixed.lower()
            if key not in seen_notes:
                seen_notes.add(key)
                notes.append(fixed)

        def add_term(cn, term_en):
            cn = (cn or "").strip()
            term_en = (term_en or "").strip()
            if not cn or not term_en or cn not in self.glossary:
                return
            if term_en.lower() != self.glossary[cn].lower():
                return
            key = (cn, term_en.lower())
            if key not in seen_terms:
                seen_terms.add(key)
                terms.append({"cn": cn, "en": term_en})

        # 术语由词表确定，保证专名一定正确；短语对照优先用模型输出。
        present = self._present_terms(text)
        for cn, term_en in present:
            add_term(cn, term_en)

        model = self.cfg.get("analysis_model")
        if model:
            system = (
                "你是英语学习助手。给定中文原句和英文译文，输出 JSON。"
                "notes 是 2-3 条词汇/短语对照，格式严格为「中文片段 → 英文对应」，"
                "中文片段必须是原句中的一小段，英文对应必须是译文中的一小段；"
                "严禁把整句中文或整句英文抄进 notes。terms 只列游戏专名或固定术语，最多 4 条。"
                "示例输入：中文原句：露西亚挥剑。英文译文：Lucia swung her sword. "
                '示例输出：{"notes": ["露西亚 → Lucia", "挥剑 → swung her sword"], '
                '"terms": ["露西亚=Lucia"]}。只输出 JSON，不要解释。'
            )
            try:
                content = self._chat(
                    [
                        {"role": "system", "content": system},
                        {"role": "user", "content": f"中文原句：{text}\n英文译文：{en}"},
                    ],
                    json_mode=True,
                    temperature=0.0,
                    num_predict=220,
                    model=model,
                )
                parsed = parse_json_reply(content)
                for note in parsed.get("notes") or []:
                    add_note(note)
                for term in parsed.get("terms") or []:
                    if isinstance(term, dict):
                        add_term(term.get("cn", ""), term.get("en", ""))
                    elif isinstance(term, str) and "=" in term:
                        cn, term_en = term.split("=", 1)
                        add_term(cn, term_en)
            except Exception:
                pass

        # 模型没给够对照时，用术语表兜底
        for cn, term_en in present:
            add_note(f"{cn} → {term_en}")

        return {"notes": notes[:3], "terms": terms[:6]}

    def translate_split(self, text, context=None):
        """专用翻译模型只出英文；小模型只出对照；语法由规则引擎负责。"""
        model_text = re.sub(r"[“”「」『』]", "'", text or "")
        # OCR 常把“八咫”只读成“八”；只在“八 + 说话/叹气”这类明确语境补全，
        # 避免把“八秒”“八成”里的数字八当成角色名。
        if "八咫" not in model_text:
            model_text = re.sub(
                r"八(?=叹了口气|叹了|说道|说|问道|问|答道|答|笑了笑|笑|看了看|看)",
                "八咫",
                model_text,
            )
        ctx = [c for c in (context or []) if c and c.strip()][-2:]
        ctx = [re.sub(r"[“”「」『』]", "'", c) for c in ctx]

        parts = []
        glossary = self._glossary_lines(model_text)
        if glossary:
            parts.append("参考下面的翻译：\n" + "\n".join(glossary))
        if ctx:
            parts.append("【背景信息】\n" + "\n".join("- " + c for c in ctx))
            parts.append(
                "请结合背景信息将以下文本翻译成英语，注意只需要输出翻译后的结果，不要额外解释："
            )
        else:
            parts.append(
                "将以下文本翻译成英语，注意只需要输出翻译后的结果，不要额外解释："
            )
        prompt = "\n".join(parts) + "\n\n" + model_text

        raw = self._chat(
            [{"role": "user", "content": prompt}],
            json_mode=False,
            temperature=0.0,
            num_predict=240,
            model=self.cfg.get("translator_model"),
        )
        out = (raw or "").strip()
        out = re.sub(r"^```[a-zA-Z]*\s*", "", out)
        out = re.sub(r"\s*```$", "", out)
        out = out.strip().strip('"').strip("'")
        out = re.sub(r"^(英文|English|Translation|译文)\s*[:：]\s*", "", out, flags=re.I)
        en = clean_english(out.strip())

        if not en or CJK_RE.search(en):
            forced = self._force_translate(text)
            if forced:
                en = clean_english(forced)

        analysis = self._split_notes(text, en)
        data = {
            "en": en,
            "notes": analysis["notes"],
            "verbs": [],
            "terms": analysis["terms"],
        }
        # 引号里的动词规则引擎不一定能识别，补一下常见动词
        quoted = " ".join(re.findall(r"['\"]([^'\"]{1,160})['\"]", en))
        have = set()
        for word in re.findall(r"[A-Za-z]+", quoted):
            lw = word.lower()
            if lw in VERBS and lw not in have:
                data["verbs"].append(word)
                have.add(lw)
        return data

    def generate_example(self, word, meaning, source="", sentence=""):
        system = (
            "你是英语写作/阅读例句生成器。给定一个单词、中文释义和一句游戏原文，"
            "写 1 个自然、适合阅读或写作语境的英文例句：主题偏学术、社会、校园、科技或心理，"
            "长度 15-25 个词，必须自然使用该单词或其常见变形；不要照抄游戏原句；"
            "不要出现中文。再给例句的中文翻译，以及一句不超过 40 字的用法说明"
            "（常见搭配、语域或易错点）。再给 2-3 个常见搭配，必须用对象数组，"
            "en 是英文搭配，cn 是中文释义；例如"
            '{"en": "alleviate stress", "cn": "缓解压力"}。'
            "只输出 JSON："
            '{"collocations": [{"en": "...", "cn": "..."}], "example": "...", '
            '"translation": "...", "usage": "..."}'
        )
        user = (
            f"单词：{word}\n释义：{meaning}\n"
            f"游戏原句（只作背景，不要照抄）：{source or sentence or '（无）'}"
        )
        content = self._chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            json_mode=True,
            temperature=0.4,
            num_predict=360,
        )
        return parse_example_reply(content)

    def _clean_translate(self, text):
        """主提示词把箭头/重复写进译文时，用更简单的任务重译一次。"""
        system = (
            "把用户给出的中文游戏台词译成一句自然、地道的英文。保留原句的语气和比喻，"
            "不要简化掉修饰语。\n"
            "不要添加原文没有的意象、动作或修饰语，不要扩写。\n"
            "再给 2-3 条“中文片段 → 英文对应”，对照必须来自译文实际用词。\n"
            "只输出 JSON：{\"en\": \"...\", \"notes\": [\"中文片段 → 英文对应\"]}。\n"
            "英文译文和对照的右半边都不能出现汉字、箭头或解释。"
        )
        try:
            content = self._chat(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": text},
                ],
                json_mode=True,
                temperature=0.0,
                num_predict=260,
            )
            data = parse_json_reply(content)
        except Exception:
            return None
        if not isinstance(data, dict) or not data.get("en"):
            return None
        data["en"] = clean_english(data.get("en") or "")
        data["notes"] = clean_notes(data.get("notes"))
        data["verbs"] = []
        data["terms"] = []
        return data

    def _force_translate(self, text):
        """最后一道兜底：7B 仍吐中文时，换 3B 视觉模型只做这一句翻译。"""
        system = "Translate Chinese game lines to English. Output English only."
        user = (
            "Example: 她挥剑。 -> She swung her sword.\n"
            f"Now translate: {text}"
        )
        models = [None, self.cfg.get("fallback_model", "qwen2.5vl:3b")]
        for model in models:
            try:
                out = self._chat(
                    [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    json_mode=False,
                    temperature=0.0,
                    num_predict=120,
                    model=model,
                )
            except Exception:
                continue
            out = clean_english((out or "").strip().strip('"').strip("'"))
            if out and not CJK_RE.search(out):
                return out
        return ""

    def _repair_cjk_runs(self, en):
        """模型偶尔把句尾中文原样留在译文里；逐段让模型只译这几个字。"""
        if not CJK_RE.search(en):
            return en
        system = (
            "下面这句英文里混入了一段中文。把这段中文译成自然英文，用来替换它。"
            "只输出这段中文的英文，不要重复整句，不要解释，不要汉字。"
            "如果是动作，按整句时态翻译；如果是名词，用自然的名词短语。"
        )
        count = 0

        def repl(m):
            nonlocal count
            if count >= 3:
                return m.group(0)
            count += 1
            phrase = m.group(0)
            user = f"英文句子：{en}\n中文片段：{phrase}"
            try:
                out = self._chat(
                    [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    json_mode=False,
                    temperature=0.0,
                    num_predict=60,
                )
            except Exception:
                return phrase
            out = (out or "").strip().strip('"').strip("'").strip("。．，,！!？?；;：: .")
            if not out or CJK_RE.search(out):
                return phrase
            before = en[:m.start()]
            after = en[m.end():]
            lead = " " if before and before[-1:].isalnum() else ""
            tail = " " if after and after[0:1].isalnum() else ""
            return lead + out + tail

        en = CJK_RUN_RE.sub(repl, en)
        en = (en.replace("。", ".").replace("，", ",")
                .replace("！", "!").replace("？", "?"))
        en = re.sub(r"\s+([.,!?;:])", r"\1", en)
        en = re.sub(r"([.,!?;:])\1+", r"\1", en)
        return re.sub(r"\s+", " ", en).strip()

    def translate(self, text, context=None):
        if self.cfg.get("split_translate") and self.cfg.get("translator_model"):
            return self.translate_split(text, context)
        # 中文引号会让模型在 JSON 字符串里输出未转义的 "，直接把 JSON 截断；
        # 送给模型前统一换成单引号，显示仍用原文。
        model_text = re.sub(r"[“”「」『』]", "'", text or "")
        # 带上最近 2 句前文，帮助模型判断“女儿/他/她/那家伙”等指代；
        # 前文只作理解用，提示词明确要求只翻译当前句。
        ctx = [c for c in (context or []) if c and c.strip()][-2:]
        ctx = [re.sub(r"[“”「」『』]", "'", c) for c in ctx]
        if ctx:
            user_text = (
                "【前文，只帮助理解，不要翻译】\n"
                + "\n".join("- " + c for c in ctx)
                + "\n【当前句，只翻译这一句】\n"
                + model_text
            )
        else:
            user_text = model_text
        # Ollama 的 JSON 模式遇到引号句会偶发 500，这类句子改用普通模式，
        # 提示词本身仍要求只输出 JSON，parse_json_reply 仍能解析。
        json_mode = not bool(re.search(r"[“”「」『』']", text or ""))
        try:
            data = self._request(user_text, system_prompt(self.glossary), json_mode=json_mode)
        except requests.HTTPError:
            # JSON 模式偶发 500，退回普通模式再试一次
            data = self._request(user_text, system_prompt(self.glossary), json_mode=False)
        # 模型偶尔会把“天地/之人”这类词原样留在英文里；发现汉字就重试一次
        if CJK_RE.search((data.get("en") or "")):
            fix_prompt = (system_prompt(self.glossary) + "\n【重要】上一版译文残留了汉字，"
                          "请把残留中文全部译成英文；除术语表专有名词外，译文里不得出现汉字。")
            try:
                data = self._request(user_text, fix_prompt, json_mode=json_mode)
            except Exception:
                pass
        # 兜底：模型仍把最常见的中文实词留在句子里时，直接换成英文
        en = clean_english(data.get("en") or "")
        notes = clean_notes(data.get("notes"))
        bad_note = any(
            CJK_RE.search((n.split("→", 1)[1] if "→" in n else ""))
            for n in notes if isinstance(n, str)
        )
        if has_broken_english(en) or bad_note:
            clean = self._clean_translate(text)
            if clean:
                data.update(clean)
                en = data["en"]
                notes = data["notes"]
        data["notes"] = notes
        en = self._repair_cjk_runs(en)
        # 模型有时整句只把专名译成英文，剩下的中文原样返回；
        # 逐段修复也会被它原样吐回中文，这时改用简化任务整句重译。
        if CJK_RE.search(en):
            for _ in range(2):
                clean = self._clean_translate(text)
                cand = clean_english((clean or {}).get("en") or "")
                if not cand or CJK_RE.search(cand):
                    continue
                data.update(clean)
                data["notes"] = clean_notes(clean.get("notes"))
                en = cand
                break
        if CJK_RE.search(en):
            forced = self._force_translate(text)
            if forced:
                en = forced
                data["notes"] = []
                data["verbs"] = []
                data["terms"] = []
        if en.startswith("'") and not en.endswith("'"):
            en += "'"
        data["en"] = en
        data["notes"] = clean_notes(data.get("notes"))
        if "构造体" in (text or ""):
            en = re.sub(r"\bconstruct(s?)\b", lambda m: "Construct" + m.group(1),
                        data.get("en") or "", flags=re.I)
            data["en"] = en
        # 引号里的校训/口号，模型常不把其中的动词算进 verbs；补上常见动词
        quoted = " ".join(re.findall(r"['\"]([^'\"]{1,160})['\"]", data.get("en") or ""))
        if not quoted and "'" in (data.get("en") or ""):
            quoted = (data.get("en") or "").split("'", 1)[1]
        have = set(str(v).lower() for v in (data.get("verbs") or []))
        for w in re.findall(r"[A-Za-z]+", quoted):
            lw = w.lower()
            if lw in VERBS and lw not in have:
                data.setdefault("verbs", []).append(w)
                have.add(lw)
        return data


class Overlay:
    """字幕译文悬浮窗，鼠标穿透，不抢焦点。"""

    def __init__(self, root, app):
        self.app = app
        self.win = tk.Toplevel(root)
        self.win.withdraw()
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.attributes("-alpha", float(app.cfg.get("opacity", 0.9)))
        self.win.configure(bg=BG)

        self.frame = tk.Frame(self.win, bg=BG, padx=14, pady=10)
        self.frame.pack(fill="both", expand=True)

        self.lbl_src = tk.Label(
            self.frame, text="", bg=BG, fg=SRC_FG,
            font=("Microsoft YaHei UI", 10), justify="left", anchor="w",
        )
        self.lbl_src.pack(fill="x")

        self.lbl_en = tk.Label(
            self.frame, text="", bg=BG, fg=EN_FG,
            font=("Microsoft YaHei UI", int(app.cfg.get("font_size", 15)), "bold"),
            justify="left", anchor="w",
        )
        self.lbl_en.pack(fill="x", pady=(2, 4))

        self.lbl_note = tk.Label(
            self.frame, text="", bg=BG, fg=NOTE_FG,
            font=("Microsoft YaHei UI", int(app.cfg.get("note_size", 10))),
            justify="left", anchor="w",
        )
        self.lbl_note.pack(fill="x")

        self._click_through()
        self.drag_enabled = False
        for w in (self.win, self.frame, self.lbl_src, self.lbl_en, self.lbl_note):
            w.bind("<ButtonPress-1>", self._drag_start)
            w.bind("<B1-Motion>", self._drag_move)
            w.bind("<ButtonRelease-1>", self._drag_end)

    def _hwnd(self):
        self.win.update_idletasks()
        return ctypes.windll.user32.GetParent(self.win.winfo_id()) or self.win.winfo_id()

    def _click_through(self, enabled=True):
        try:
            hwnd = self._hwnd()
            GWL_EXSTYLE = -20
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            if enabled:
                # 穿透 | 工具窗口 | 不激活
                style |= 0x00000020 | 0x00000080 | 0x08000000
            else:
                # 去掉穿透和不激活，才能接住鼠标拖动
                style &= ~0x00000020
                style &= ~0x08000000
            ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
            if not enabled:
                # 提到最前，避免被同样置顶的游戏窗口压住
                ctypes.windll.user32.SetWindowPos(
                    hwnd, -1, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010
                )
        except Exception:
            pass

    def _move(self, ow, oh, px, py):
        """摆位置；tkinter 的 +- 坐标写法能落到副屏/负坐标。"""
        try:
            self.win.geometry(f"{int(ow)}x{int(oh)}+{int(px)}+{int(py)}")
            self.win.update_idletasks()
        except Exception:
            pass

    # ---------- 自由拖动 ----------
    def _drag_start(self, e):
        if not getattr(self, "drag_enabled", False):
            return
        self._dx = e.x_root - self.win.winfo_rootx()
        self._dy = e.y_root - self.win.winfo_rooty()

    def _drag_move(self, e):
        if not getattr(self, "drag_enabled", False):
            return
        self.win.geometry(f"+{e.x_root - self._dx}+{e.y_root - self._dy}")

    def _drag_end(self, e):
        if not getattr(self, "drag_enabled", False):
            return
        x, y = self.win.winfo_x(), self.win.winfo_y()
        self.app.cfg["anchor"] = "free"
        self.app.cfg["free_x"] = int(x)
        self.app.cfg["free_y"] = int(y)
        save_cfg(self.app.cfg)
        self.app.bar.set_status(f"位置已固定：{x}, {y}")

    def set_drag(self, enabled):
        self.drag_enabled = bool(enabled)
        self._click_through(not self.drag_enabled)
        if self.drag_enabled:
            try:
                self.win.deiconify()
                self.win.lift()
                self.win.attributes("-topmost", True)
            except Exception:
                pass
        try:
            self.frame.configure(
                highlightthickness=2 if self.drag_enabled else 0,
                highlightbackground="#4aa8ff",
            )
            self.win.configure(cursor="fleur" if self.drag_enabled else "")
        except Exception:
            pass

    def place(self):
        if not self.app.region:
            return
        # 正在拖动时不要自动归位，否则新字幕一来就把窗口拽回去
        if getattr(self, "drag_enabled", False):
            return
        x, y, w, h = self.app.region
        self.win.update_idletasks()
        anchor = self.app.cfg.get("anchor", "above")
        if anchor == "cover":
            ow = int(max(420, min(w, 1600)))
        else:
            ow = int(min(max(w, 560), 1200))
        for lbl in (self.lbl_src, self.lbl_en, self.lbl_note):
            lbl.configure(wraplength=ow - 32)
        self.win.geometry(f"{ow}x1+0+0")
        self.win.update_idletasks()
        oh = self.win.winfo_reqheight()
        vx, vy, vw, vh = virtual_screen()
        px = int(x + (w - ow) / 2)
        if anchor == "below":
            py = y + h + 10
        elif anchor == "right":
            px = x + w + 12
            py = y
        elif anchor == "cover":
            px = x
            py = y
        elif anchor == "free" and self.app.cfg.get("free_x") is not None:
            px = int(self.app.cfg["free_x"])
            py = int(self.app.cfg["free_y"])
        else:
            py = y - oh - 10
        if anchor != "free":
            if py < vy:
                py = y + h + 10
            if py + oh > vy + vh:
                py = max(vy, y - oh - 10)
        px = max(vx, min(px, vx + vw - ow))
        py = max(vy, min(py, vy + vh - oh))
        alpha = 0.97 if anchor == "cover" else float(self.app.cfg.get("opacity", 0.9))
        try:
            self.win.attributes("-alpha", alpha)
        except Exception:
            pass
        self._move(ow, oh, px, py)

    def show(self, src, data):
        en = (data.get("en") or "").strip()
        analysis = data.get("analysis") or {}
        notes = [str(n).strip() for n in (data.get("notes") or []) if str(n).strip()]
        terms = []
        for t in (data.get("terms") or []):
            if isinstance(t, dict) and t.get("cn"):
                terms.append(f"{t.get('cn')} = {t.get('en', '')}")
            elif isinstance(t, str) and t.strip():
                terms.append(t.strip())
        lines = []
        if data.get("flags"):
            lines.append("⚠ 可疑：" + "；".join(data["flags"]))
        if analysis.get("tense"):
            voice = "；语态：" + analysis["voice"] if analysis.get("voice") == "被动" else ""
            lines.append("时态：" + analysis["tense"] + voice)
        if analysis.get("verbs"):
            lines.append("动词：" + "；".join(analysis["verbs"]))
        lines += ["· " + n for n in notes]
        if data.get("cet6"):
            parts = []
            for item in data["cet6"][:4]:
                pos = item.get("pos") or word_pos(item.get("meaning", ""))
                meaning = vocab_meaning(item.get("meaning", ""))
                head = f"{item.get('word', '')} {item.get('phonetic', '')}".strip()
                if pos:
                    head += f" ({pos})"
                if meaning:
                    head += f" {meaning}"
                parts.append(head)
            lines.append("· 词汇：" + "；".join(parts))
        if terms:
            lines.append("· 术语：" + "；".join(terms))
        self.lbl_src.configure(text=src)
        self.lbl_en.configure(text=en, fg=EN_FG)
        self.lbl_note.configure(text="\n".join(lines) if lines else "",
                               fg=WARN_FG if data.get("flags") else NOTE_FG)
        self.win.deiconify()
        self.place()

    def show_status(self, text):
        self.lbl_src.configure(text="")
        self.lbl_en.configure(text=text, fg=EN_FG)
        self.lbl_note.configure(text="", fg=NOTE_FG)
        self.win.deiconify()
        self.place()

    def show_error(self, text):
        self.lbl_src.configure(text="")
        self.lbl_en.configure(text="翻译失败：" + text[:120], fg=ERR_FG)
        self.lbl_note.configure(text="", fg=NOTE_FG)
        self.win.deiconify()
        self.place()

    def hide(self):
        self.win.withdraw()


class Cet6Window:
    """当前这句里的词，以及按需生成的例句。"""

    def __init__(self, root, app, src, data):
        self.app = app
        self.src = src
        self.data = data
        self.items = []
        self.examples = {}
        self.busy = False

        self.win = tk.Toplevel(root)
        self.win.title("词汇与例句")
        self.win.configure(bg=BG)
        self.win.attributes("-topmost", True)
        vx, vy, vw, vh = virtual_screen()
        w, h = 780, 560
        x = vx + max(40, (vw - w) // 2)
        y = vy + max(40, (vh - h) // 2)
        self.win.geometry(f"{w}x{h}+{x}+{y}")
        self.win.minsize(620, 420)
        self.win.protocol("WM_DELETE_WINDOW", self.close)

        self.text = tk.Text(
            self.win, bg=BG, fg="#dbe4ee", insertbackground="#dbe4ee",
            font=("Microsoft YaHei UI", 10), wrap="word",
            padx=16, pady=12, relief="flat", bd=0,
        )
        scroll = tk.Scrollbar(self.win, command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        self.text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        self.text.tag_configure("title", foreground="#ffffff",
                                font=("Microsoft YaHei UI", 11, "bold"))
        self.text.tag_configure("src", foreground=SRC_FG,
                                font=("Microsoft YaHei UI", 10))
        self.text.tag_configure("en", foreground=EN_FG,
                                font=("Microsoft YaHei UI", 11, "bold"))
        self.text.tag_configure("word", foreground="#8fd3ff",
                                font=("Microsoft YaHei UI", 11, "bold"))
        self.text.tag_configure("meaning", foreground=NOTE_FG)
        self.text.tag_configure("example", foreground="#c9f0d0")
        self.text.tag_configure("usage", foreground=WARN_FG)

        bar = tk.Frame(self.win, bg="#141a22", padx=10, pady=7)
        bar.pack(side="bottom", fill="x")
        self.status = tk.Label(
            bar, text="", bg="#141a22", fg="#9fb3c8",
            font=("Microsoft YaHei UI", 9),
        )
        self.status.pack(side="left")

        def mk(text, cmd):
            b = tk.Button(
                bar, text=text, command=cmd, relief="flat", bd=0,
                bg="#1f2937", fg="#dbe4ee", padx=10, pady=3,
                activebackground="#2b3a4d", activeforeground="#ffffff",
                font=("Microsoft YaHei UI", 9),
            )
            b.pack(side="right", padx=3)
            return b

        mk("关闭", self.close)
        mk("词库", self.app.open_vocab)
        mk("复制", self.copy)
        mk("存例句", self.save)
        self.btn_gen = mk("生成例句", self.generate)

        self.refresh(src, data)

    def refresh(self, src, data):
        self.src = src
        self.data = data
        self.items = list(data.get("cet6") or [])[:8]
        cards = getattr(self.app, "word_cards", {}) or {}
        self.examples = {
            item.get("word", ""): cards[item.get("word", "").lower()]
            for item in self.items
            if cards.get(item.get("word", "").lower())
        }
        self.render()
        self.status.configure(text=f"本地词表命中 {len(self.items)} 个词")

    def render(self):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("end", "原文\n", "title")
        self.text.insert("end", (self.src or "") + "\n\n", "src")
        self.text.insert("end", "英文\n", "title")
        self.text.insert("end", (self.data.get("en") or "") + "\n\n", "en")
        if not self.items:
            self.text.insert("end", "这句没有可标注的词。\n")
        for i, item in enumerate(self.items, 1):
            word = item.get("word", "")
            self.text.insert(
                "end",
                f"{i}. {word}  {item.get('phonetic', '')}\n",
                "word",
            )
            self.text.insert(
                "end",
                f"   释义：{item.get('meaning', '')}\n",
                "meaning",
            )
            ex = self.examples.get(word)
            if ex:
                coll = format_collocations(ex.get("collocations"))
                if coll:
                    self.text.insert("end", "   搭配：" + "；".join(coll) + "\n", "usage")
                if ex.get("example"):
                    self.text.insert("end", f"   例句：{ex['example']}\n", "example")
                if ex.get("translation"):
                    self.text.insert("end", f"   译文：{ex['translation']}\n", "meaning")
                if ex.get("usage"):
                    self.text.insert("end", f"   用法：{ex['usage']}\n", "usage")
            self.text.insert("end", "\n")
        self.text.insert(
            "end",
            "提示：例句由本地模型按阅读/写作语境生成，不是真题；"
            "生成后可以点「存例句」写进生词本。\n",
            "usage",
        )
        self.text.configure(state="disabled")
        self.text.see("1.0")

    def generate(self):
        if self.busy or not self.items:
            return
        self.busy = True
        self.btn_gen.configure(state="disabled", text="生成中…")
        self.status.configure(text="本地模型生成中，每个词约几秒…")
        threading.Thread(target=self._generate_worker, daemon=True).start()

    def _generate_worker(self):
        cards = getattr(self.app, "word_cards", {}) or {}
        for item in self.items[:3]:
            word = item.get("word", "")
            key = word.lower()
            ex = cards.get(key)
            if not ex:
                try:
                    ex = self.app.translator.generate_example(
                        word,
                        item.get("meaning", ""),
                        self.src,
                        self.data.get("en", ""),
                    )
                except Exception as e:
                    ex = {"example": "", "translation": "", "usage": "生成失败：" + str(e)[:100],
                          "collocations": []}
            try:
                self.win.after(0, self._set_example, word, ex)
            except Exception:
                return
        try:
            self.win.after(0, self._finish)
        except Exception:
            pass

    def _set_example(self, word, ex):
        self.examples[word] = ex
        cards = getattr(self.app, "word_cards", None)
        if cards is None:
            self.app.word_cards = {}
            cards = self.app.word_cards
        cards[word.lower()] = ex
        save_word_cards(cards)
        self.render()

    def _finish(self):
        self.busy = False
        try:
            self.btn_gen.configure(state="normal", text="重新生成")
        except Exception:
            pass
        self.status.configure(text="例句已生成；橙色「用法」是给你记搭配的")

    def save(self):
        if not self.examples:
            messagebox.showinfo("词汇例句", "先点「生成例句」。", parent=self.win)
            return
        try:
            os.makedirs(LOG_DIR, exist_ok=True)
            day = datetime.now().strftime("%Y-%m-%d")
            path = os.path.join(LOG_DIR, f"词汇-{day}.md")
            first = not os.path.exists(path)
            with open(path, "a", encoding="utf-8") as f:
                if first:
                    f.write(f"# 词汇与例句 {day}\n\n")
                for item in self.items:
                    word = item.get("word", "")
                    ex = self.examples.get(word)
                    if not ex:
                        continue
                    f.write(f"## {datetime.now().strftime('%H:%M:%S')}  {word}\n")
                    f.write(f"- 音标：{item.get('phonetic', '')}\n")
                    f.write(f"- 释义：{item.get('meaning', '')}\n")
                    f.write(f"- 游戏原句：{self.src}\n")
                    f.write(f"- 游戏译文：{self.data.get('en', '')}\n")
                    coll = format_collocations(ex.get("collocations"))
                    if coll:
                        f.write(f"- 搭配：{'；'.join(coll)}\n")
                    f.write(f"- 例句：{ex.get('example', '')}\n")
                    f.write(f"- 例句译文：{ex.get('translation', '')}\n")
                    f.write(f"- 用法：{ex.get('usage', '')}\n\n")
            self.status.configure(text=f"已写入 {path}")
        except Exception as e:
            messagebox.showerror("词汇例句", f"保存失败：{e}", parent=self.win)

    def copy(self):
        try:
            content = self.text.get("1.0", "end").strip()
            self.win.clipboard_clear()
            self.win.clipboard_append(content)
            self.win.update()
            self.status.configure(text="已复制到剪贴板")
        except Exception:
            pass

    def close(self):
        try:
            self.app.cet6_win = None
            self.win.destroy()
        except Exception:
            pass


class VocabWindow:
    """完整词库，只用于复习，不参与实时浮窗匹配。"""

    BG2 = "#0f141a"
    CARD = "#151d26"
    FG = "#e6edf5"
    MUTED = "#8fa3b8"
    ACCENT = "#4aa8ff"

    def __init__(self, root, app):
        self.app = app
        self.words = get_cet_full()
        self.cards = app.word_cards
        self.matches = []
        self.current = None
        self.busy = False
        self._search_job = None

        self.win = tk.Toplevel(root)
        self.win.title("词汇本 · 复习模式")
        self.win.configure(bg=self.BG2)
        self.win.geometry("1080x700")
        self.win.minsize(860, 520)
        self.win.attributes("-topmost", True)
        self.win.protocol("WM_DELETE_WINDOW", self.close)

        top = tk.Frame(self.win, bg=self.BG2)
        top.pack(fill="x", padx=16, pady=(12, 4))
        tk.Label(top, text="词汇本", bg=self.BG2, fg=self.FG,
                 font=("Microsoft YaHei UI", 16, "bold")).pack(side="left")
        tk.Label(
            top,
            text="完整词库 · 只在这里复习，浮窗只显示当前句词汇",
            bg=self.BG2, fg=self.MUTED, font=("Microsoft YaHei UI", 9),
        ).pack(side="left", padx=(12, 0))
        self.count_lbl = tk.Label(top, text="", bg=self.BG2, fg=self.MUTED,
                                  font=("Microsoft YaHei UI", 9))
        self.count_lbl.pack(side="right")

        bar = tk.Frame(self.win, bg=self.BG2)
        bar.pack(fill="x", padx=16, pady=(6, 4))
        tk.Label(bar, text="搜索", bg=self.BG2, fg=self.MUTED,
                 font=("Microsoft YaHei UI", 10)).pack(side="left")
        self.q_var = tk.StringVar()
        self.entry = tk.Entry(
            bar, textvariable=self.q_var, bg="#1b2430", fg=self.FG,
            insertbackground=self.FG, relief="flat", bd=0,
            font=("Microsoft YaHei UI", 10), width=32,
        )
        self.entry.pack(side="left", padx=(6, 10), ipady=4)
        self.q_var.trace_add("write", lambda *a: self.schedule_refresh())
        self.entry.bind("<Return>", lambda e: self.refresh_list())

        tk.Label(bar, text="范围", bg=self.BG2, fg=self.MUTED,
                 font=("Microsoft YaHei UI", 10)).pack(side="left")
        self.level_var = tk.StringVar(value="全部")
        lv = ttk.Combobox(bar, textvariable=self.level_var, values=("全部", "常用", "进阶"),
                          state="readonly", width=7, font=("Microsoft YaHei UI", 9))
        lv.pack(side="left", padx=(6, 10))
        lv.bind("<<ComboboxSelected>>", lambda e: self.refresh_list())

        tk.Label(bar, text="排序", bg=self.BG2, fg=self.MUTED,
                 font=("Microsoft YaHei UI", 10)).pack(side="left")
        self.sort_var = tk.StringVar(value="高频优先")
        sv = ttk.Combobox(bar, textvariable=self.sort_var, values=("高频优先", "字母序"),
                          state="readonly", width=9, font=("Microsoft YaHei UI", 9))
        sv.pack(side="left", padx=(6, 10))
        sv.bind("<<ComboboxSelected>>", lambda e: self.refresh_list())

        tk.Button(
            bar, text="随机一个", command=self.pick_random, relief="flat", bd=0,
            bg="#1f2937", fg="#dbe4ee", padx=10, pady=3,
            activebackground="#2b3a4d", activeforeground="#ffffff",
            font=("Microsoft YaHei UI", 9),
        ).pack(side="left")

        body = tk.Frame(self.win, bg=self.BG2)
        body.pack(fill="both", expand=True, padx=16, pady=(4, 0))

        left = tk.Frame(body, bg=self.BG2, width=470)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        self.list = tk.Listbox(
            left, bg="#111821", fg="#dbe4ee", selectbackground="#24435f",
            selectforeground="#ffffff", relief="flat", bd=0,
            font=("Microsoft YaHei UI", 9), activestyle="none",
            exportselection=False,
        )
        lscroll = tk.Scrollbar(left, command=self.list.yview)
        self.list.configure(yscrollcommand=lscroll.set)
        self.list.pack(side="left", fill="both", expand=True)
        lscroll.pack(side="right", fill="y")
        self.list.bind("<<ListboxSelect>>", self.on_select)
        self.list.bind("<Double-Button-1>", lambda e: self.generate())

        right = tk.Frame(body, bg=self.CARD)
        right.pack(side="left", fill="both", expand=True, padx=(10, 0))
        self.detail = tk.Text(
            right, bg=self.CARD, fg=self.FG, insertbackground=self.FG,
            font=("Microsoft YaHei UI", 10), wrap="word",
            padx=18, pady=14, relief="flat", bd=0,
        )
        dscroll = tk.Scrollbar(right, command=self.detail.yview)
        self.detail.configure(yscrollcommand=dscroll.set)
        self.detail.pack(side="left", fill="both", expand=True)
        dscroll.pack(side="right", fill="y")
        self.detail.tag_configure("word", foreground="#ffffff",
                                  font=("Microsoft YaHei UI", 19, "bold"))
        self.detail.tag_configure("phonetic", foreground="#8fd3ff",
                                  font=("Microsoft YaHei UI", 11))
        self.detail.tag_configure("meta", foreground=self.MUTED,
                                  font=("Microsoft YaHei UI", 9))
        self.detail.tag_configure("label", foreground="#ffb86b",
                                  font=("Microsoft YaHei UI", 10, "bold"))
        self.detail.tag_configure("body", foreground="#dbe4ee",
                                  font=("Microsoft YaHei UI", 10))
        self.detail.tag_configure("example", foreground="#c9f0d0",
                                  font=("Microsoft YaHei UI", 10))
        self.detail.tag_configure("muted", foreground="#71839a",
                                  font=("Microsoft YaHei UI", 9))

        bottom = tk.Frame(self.win, bg=self.BG2)
        bottom.pack(fill="x", padx=16, pady=(8, 12))
        self.status = tk.Label(bottom, text="", bg=self.BG2, fg=self.MUTED,
                               font=("Microsoft YaHei UI", 9))
        self.status.pack(side="left")

        def mk(text, cmd):
            b = tk.Button(
                bottom, text=text, command=cmd, relief="flat", bd=0,
                bg="#1f2937", fg="#dbe4ee", padx=12, pady=4,
                activebackground="#2b3a4d", activeforeground="#ffffff",
                font=("Microsoft YaHei UI", 9),
            )
            b.pack(side="right", padx=3)
            return b

        mk("关闭", self.close)
        self.btn_save = mk("存例句", self.save)
        mk("复制", self.copy)
        self.btn_gen = mk("生成搭配例句", self.generate)

        self.refresh_list()
        self.win.after(80, self.win.focus_force)

    def schedule_refresh(self):
        if self._search_job:
            try:
                self.win.after_cancel(self._search_job)
            except Exception:
                pass
        self._search_job = self.win.after(180, self.refresh_list)

    def refresh_list(self):
        self._search_job = None
        q = self.q_var.get().strip().lower()
        level = self.level_var.get()
        data = []
        for w in self.words.values():
            tags = w.get("tags") or []
            if level == "常用" and "cet4" not in tags:
                continue
            if level == "进阶" and "cet6" not in tags:
                continue
            if q and q not in w["word"].lower() and q not in w["meaning"].lower():
                continue
            data.append(w)
        if self.sort_var.get() == "高频优先":
            data.sort(key=lambda w: (w.get("frq") or 999999, w["word"].lower()))
        else:
            data.sort(key=lambda w: w["word"].lower())
        total = len(data)
        self.matches = data[:500]
        self.list.delete(0, "end")
        for w in self.matches:
            meaning = re.sub(r"\s+", " ", w.get("meaning", ""))
            pos = word_pos(w.get("meaning", "")) or "词"
            self.list.insert("end", f"[{pos}] {w['word']}  {meaning[:46]}")
        if total > len(self.matches):
            self.count_lbl.configure(text=f"共 {total} 词 · 列表显示前 {len(self.matches)}")
        else:
            self.count_lbl.configure(text=f"共 {total} 词")
        if self.matches:
            self.list.selection_set(0)
            self.list.activate(0)
            self.show_index(0)
        else:
            self.current = None
            self.render_empty()
        self.status.configure(text="输入英文或中文释义搜索；双击列表可直接生成搭配例句")

    def on_select(self, event=None):
        sel = self.list.curselection()
        if sel:
            self.show_index(sel[0])

    def show_index(self, i):
        if not (0 <= i < len(self.matches)):
            return
        w = self.matches[i]
        self.current = w
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("end", w.get("word", ""), "word")
        if w.get("phonetic"):
            self.detail.insert("end", "  " + w["phonetic"], "phonetic")
        self.detail.insert("end", "\n")
        pos = word_pos(w.get("meaning", ""))
        meta = [f"词性 {pos}"] if pos else []
        if w.get("frq"):
            meta.append(f"词频 #{w['frq']}")
        if w.get("bnc"):
            meta.append(f"BNC #{w['bnc']}")
        if w.get("collins"):
            meta.append("柯林斯 " + "★" * int(w["collins"]))
        if w.get("oxford"):
            meta.append("牛津核心")
        self.detail.insert("end", " · ".join(meta) + "\n\n", "meta")
        self.detail.insert("end", "释义\n", "label")
        self.detail.insert("end", w.get("meaning", "") + "\n\n", "body")

        forms = w.get("forms") or {}
        names = {
            "past": "过去式", "done": "过去分词", "ing": "现在分词",
            "third": "三单", "plural": "复数", "er": "比较级",
            "est": "最高级", "lemma": "原形", "change": "变形",
        }
        if forms:
            self.detail.insert("end", "词形\n", "label")
            self.detail.insert(
                "end",
                " · ".join(f"{names.get(k, k)} {v}" for k, v in forms.items()) + "\n\n",
                "body",
            )

        card = self.cards.get(w["word"].lower())
        if not card:
            self.detail.insert(
                "end",
                "还没有搭配和例句。点下面的「生成搭配例句」，"
                "本地模型会按阅读/写作语境生成，并缓存在 word_cards.json。\n",
                "muted",
            )
        else:
            coll = format_collocations(card.get("collocations"))
            if coll:
                self.detail.insert("end", "常见搭配\n", "label")
                for c in coll:
                    self.detail.insert("end", "· " + c + "\n", "body")
                self.detail.insert("end", "\n")
            if card.get("example"):
                self.detail.insert("end", "例句\n", "label")
                self.detail.insert("end", card["example"] + "\n", "example")
            if card.get("translation"):
                self.detail.insert("end", "译文  " + card["translation"] + "\n", "body")
            if card.get("usage"):
                self.detail.insert("end", "用法  " + card["usage"] + "\n", "muted")
        self.detail.configure(state="disabled")
        self.detail.see("1.0")
        self.btn_gen.configure(text="重新生成" if card else "生成搭配例句")

    def render_empty(self):
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("end", "没有匹配的词。\n", "body")
        self.detail.insert("end", "换个关键词，或把范围切回「全部」。\n", "muted")
        self.detail.configure(state="disabled")
        self.btn_gen.configure(text="生成搭配例句")

    def generate(self):
        if self.busy or not self.current:
            return
        word = self.current["word"]
        if self.cards.get(word.lower()):
            self.status.configure(text="这个词已有缓存，直接显示")
            self.show_index(self.list.curselection()[0] if self.list.curselection() else 0)
            return
        self.busy = True
        self.btn_gen.configure(state="disabled", text="生成中…")
        self.status.configure(text="本地模型生成中，约几秒…")
        threading.Thread(target=self._worker, args=(self.current,), daemon=True).start()

    def _worker(self, w):
        try:
            card = self.app.translator.generate_example(w["word"], w.get("meaning", ""))
        except Exception as e:
            card = {"example": "", "translation": "", "usage": "生成失败：" + str(e)[:100],
                    "collocations": []}
        try:
            self.win.after(0, self._set_card, w["word"].lower(), card)
        except Exception:
            pass

    def _set_card(self, key, card):
        self.busy = False
        if card.get("example"):
            self.cards[key] = card
            save_word_cards(self.cards)
            self.status.configure(text="已生成，并缓存到 word_cards.json")
        else:
            self.status.configure(text=card.get("usage") or "生成失败")
        try:
            self.btn_gen.configure(state="normal")
        except Exception:
            pass
        self.show_index(self.list.curselection()[0] if self.list.curselection() else 0)

    def pick_random(self):
        if not self.matches:
            self.refresh_list()
        if not self.matches:
            return
        j = random.randrange(len(self.matches))
        self.list.selection_clear(0, "end")
        self.list.selection_set(j)
        self.list.activate(j)
        self.list.see(j)
        self.show_index(j)

    def save(self):
        if not self.current:
            return
        key = self.current["word"].lower()
        card = self.cards.get(key)
        if not card:
            messagebox.showinfo("词汇本", "先点「生成搭配例句」。", parent=self.win)
            return
        try:
            os.makedirs(LOG_DIR, exist_ok=True)
            day = datetime.now().strftime("%Y-%m-%d")
            path = os.path.join(LOG_DIR, f"词汇-{day}.md")
            first = not os.path.exists(path)
            with open(path, "a", encoding="utf-8") as f:
                if first:
                    f.write(f"# 词汇与例句 {day}\n\n")
                w = self.current
                f.write(f"## {datetime.now().strftime('%H:%M:%S')}  {w['word']}\n")
                f.write(f"- 音标：{w.get('phonetic', '')}\n")
                f.write(f"- 等级：{w.get('level', '')}\n")
                if w.get("frq"):
                    f.write(f"- 词频排名：#{w['frq']}\n")
                f.write(f"- 释义：{w.get('meaning', '')}\n")
                coll = format_collocations(card.get("collocations"))
                if coll:
                    f.write(f"- 搭配：{'；'.join(coll)}\n")
                f.write(f"- 例句：{card.get('example', '')}\n")
                f.write(f"- 例句译文：{card.get('translation', '')}\n")
                f.write(f"- 用法：{card.get('usage', '')}\n\n")
            self.status.configure(text=f"已写入 {path}")
        except Exception as e:
            messagebox.showerror("词汇本", f"保存失败：{e}", parent=self.win)

    def copy(self):
        try:
            content = self.detail.get("1.0", "end").strip()
            self.win.clipboard_clear()
            self.win.clipboard_append(content)
            self.win.update()
            self.status.configure(text="已复制当前词卡")
        except Exception:
            pass

    def close(self):
        try:
            self.app.vocab_win = None
            self.win.destroy()
        except Exception:
            pass


class Bar:
    """小小的控制条。"""

    def __init__(self, root, app):
        self.app = app
        self.win = tk.Toplevel(root)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.configure(bg="#141a22")
        self._drag_dx = 0
        self._drag_dy = 0
        self._dragging = False
        x = int(app.cfg.get("bar_x", 40))
        y = int(app.cfg.get("bar_y", 40))
        self.win.geometry(f"+{x}+{y}")

        f = tk.Frame(self.win, bg="#141a22", padx=8, pady=6)
        f.pack()
        self.handle = tk.Label(
            f, text="⠿", bg="#141a22", fg="#8b98a8",
            font=("Segoe UI Symbol", 12), cursor="fleur", padx=3,
        )
        self.handle.pack(side="left", padx=(0, 2))
        self.status = tk.Label(
            f, text="启动中…", bg="#141a22", fg="#c9d1d9",
            font=("Microsoft YaHei UI", 9),
        )
        self.status.pack(side="left", padx=(0, 8))
        for w in (self.handle, f, self.status):
            w.bind("<ButtonPress-1>", self._start_move)
            w.bind("<B1-Motion>", self._move)
            w.bind("<ButtonRelease-1>", self._end_move)

        def mk(text, cmd):
            b = tk.Button(
                f, text=text, command=cmd, relief="flat", bd=0,
                bg="#1f2937", fg="#dbe4ee", padx=9, pady=2,
                activebackground="#2b3a4d", activeforeground="#ffffff",
                font=("Microsoft YaHei UI", 9),
            )
            b.pack(side="left", padx=2)
            return b

        mk("框选", app.select_region)
        mk("暂停", app.toggle_pause)
        mk("重译", app.retranslate)
        mk("位置", app.cycle_anchor)
        self.drag_btn = mk("移动", app.toggle_drag)
        mk("副屏", app.move_to_next_monitor)
        mk("预处理", app.open_preprocess)
        mk("复习", app.open_review)
        mk("词汇", app.open_cet6)
        mk("词本", app.open_log)
        mk("资源", app.open_resources)
        mk("×", app.quit)
        self.win.after(200, self._clamp_position)
        self.win.after(300, self._keep_top)

    def _raise(self):
        try:
            self.win.lift()
            self.win.attributes("-topmost", True)
            hwnd = ctypes.windll.user32.GetParent(self.win.winfo_id()) or self.win.winfo_id()
            ctypes.windll.user32.SetWindowPos(
                hwnd, -1, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010
            )
        except Exception:
            pass

    def _keep_top(self):
        self._raise()
        try:
            self.win.after(3000, self._keep_top)
        except Exception:
            pass

    def _clamp_position(self):
        try:
            self.win.update_idletasks()
            bw = max(120, self.win.winfo_reqwidth())
            bh = max(30, self.win.winfo_reqheight())
            # 这里必须用“整个虚拟桌面”的物理坐标，不能再按主屏宽高缩一次，
            # 否则副屏 x=2560 会被压回主屏右边缘，看起来就是“跳回来”。
            vx, vy, vw, vh = virtual_screen()
            x = max(vx, min(int(self.win.winfo_x()), vx + vw - bw))
            y = max(vy, min(int(self.win.winfo_y()), vy + vh - bh))
            self.win.geometry(f"+{x}+{y}")
            return x, y
        except Exception:
            return self.win.winfo_x(), self.win.winfo_y()

    def _start_move(self, e):
        self._dragging = True
        self._drag_dx = e.x_root - self.win.winfo_rootx()
        self._drag_dy = e.y_root - self.win.winfo_rooty()
        try:
            self.win.lift()
        except Exception:
            pass

    def _move(self, e):
        x = e.x_root - self._drag_dx
        y = e.y_root - self._drag_dy
        self.win.geometry(f"+{int(x)}+{int(y)}")

    def _end_move(self, e):
        if not getattr(self, "_dragging", False):
            return
        self._dragging = False
        x, y = self._clamp_position()
        self.app.cfg["bar_x"] = int(x)
        self.app.cfg["bar_y"] = int(y)
        save_cfg(self.app.cfg)

    def set_status(self, text):
        self.status.configure(text=text)


class Selector:
    """全屏半透明，拖拽框选字幕区域。"""

    def __init__(self, root, app, on_done):
        self.app = app
        self.on_done = on_done
        self.top = tk.Toplevel(root)
        self.top.attributes("-fullscreen", True)
        self.top.attributes("-topmost", True)
        self.top.attributes("-alpha", 0.30)
        self.top.configure(bg="black", cursor="crosshair")

        self.canvas = tk.Canvas(
            self.top, bg="black", highlightthickness=0, cursor="crosshair"
        )
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_text(
            30, 24, anchor="nw", fill="#7fd0ff",
            font=("Microsoft YaHei UI", 14, "bold"),
            text="拖拽框选游戏字幕区域（只框字幕文字那一条，越准越好）　Esc 取消",
        )
        self.top.bind("<Escape>", lambda e: self.cancel())
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.rect = None
        self.sx = self.sy = 0

    def _press(self, e):
        self.sx, self.sy = e.x, e.y
        if self.rect:
            self.canvas.delete(self.rect)
        self.rect = self.canvas.create_rectangle(
            self.sx, self.sy, self.sx, self.sy, outline="#4aa8ff", width=3
        )

    def _drag(self, e):
        if self.rect:
            self.canvas.delete(self.rect)
        self.rect = self.canvas.create_rectangle(
            self.sx, self.sy, e.x, e.y, outline="#4aa8ff", width=3
        )

    def _release(self, e):
        x1, y1 = min(self.sx, e.x), min(self.sy, e.y)
        x2, y2 = max(self.sx, e.x), max(self.sy, e.y)
        self.top.destroy()
        if x2 - x1 < 80 or y2 - y1 < 18:
            self.on_done(False)
            return
        self.on_done(True, (x1, y1, x2 - x1, y2 - y1))

    def cancel(self):
        self.top.destroy()
        self.on_done(False)


MASTERY_PATH = os.path.join(BASE_DIR, "review_record.json")


def load_review_entries():
    """把 生词本/*.md 读成复习条目列表。"""
    entries = []
    if not os.path.isdir(LOG_DIR):
        return entries
    for name in sorted(os.listdir(LOG_DIR), reverse=True):
        if not name.endswith(".md"):
            continue
        path = os.path.join(LOG_DIR, name)
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
        except Exception:
            continue
        date = name[:-3]
        for block in reversed(re.split(r"^## ", text, flags=re.M)[1:]):
            lines = block.splitlines()
            if not lines:
                continue
            tm = lines[0].strip()

            def grab(label, b=block):
                m = re.search(r"\*\*" + label + r"\*\*：(.+)", b)
                return m.group(1).strip() if m else ""

            src = grab("原文")
            en = grab("英文")
            if not src or not en:
                continue
            if any(b in src for b in BAD_SUB):
                continue
            notes = [m.group(1).strip() for m in re.finditer(r"^- (.+)$", block, re.M)]
            notes = [n for n in notes if not n.startswith("术语：")]
            key = hashlib.sha1((src + "|" + en).encode("utf-8")).hexdigest()[:16]
            entries.append({
                "date": date, "time": tm, "src": src, "en": en,
                "tense": grab("时态"), "verbs": grab("动词"),
                "notes": notes, "key": key,
            })
    return entries


def load_mastery():
    try:
        with open(MASTERY_PATH, "r", encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def save_mastery(d):
    try:
        with open(MASTERY_PATH, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


class ReviewWindow:
    """生词本复习：先看中文回忆英文，再显示时态/动词/对照。"""

    BG2 = "#0f141a"
    CARD = "#151d26"
    FG = "#e6edf5"
    MUTED = "#8fa3b8"
    ACCENT = "#4aa8ff"

    def __init__(self, root, app):
        self.app = app
        self.mastery = load_mastery()
        self.all = []
        self.entries = []
        self.idx = 0
        self.revealed = False

        self.win = tk.Toplevel(root)
        self.win.title("复习 · 游戏台词")
        self.win.configure(bg=self.BG2)
        self.win.geometry("960x640")
        self.win.minsize(760, 480)
        self.win.protocol("WM_DELETE_WINDOW", self.close)

        top = tk.Frame(self.win, bg=self.BG2)
        top.pack(fill="x", padx=18, pady=(14, 6))
        tk.Label(top, text="复习模式", bg=self.BG2, fg=self.FG,
                 font=("Microsoft YaHei UI", 15, "bold")).pack(side="left")
        tk.Label(top, text="日期", bg=self.BG2, fg=self.MUTED,
                 font=("Microsoft YaHei UI", 10)).pack(side="left", padx=(18, 4))
        self.date_var = tk.StringVar(value="全部")
        self.combo = ttk.Combobox(top, textvariable=self.date_var, width=12,
                                  state="readonly", font=("Microsoft YaHei UI", 10))
        self.combo.pack(side="left")
        self.combo.bind("<<ComboboxSelected>>", lambda e: self.apply_filter())
        self.only_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            top, text="只看没掌握", variable=self.only_var, command=self.apply_filter,
            bg=self.BG2, fg=self.MUTED, selectcolor="#1f2937",
            activebackground=self.BG2, activeforeground=self.FG,
            font=("Microsoft YaHei UI", 10),
        ).pack(side="left", padx=(12, 0))
        self.progress = tk.Label(top, text="", bg=self.BG2, fg=self.MUTED,
                                 font=("Microsoft YaHei UI", 10))
        self.progress.pack(side="right")

        card = tk.Frame(self.win, bg=self.CARD, padx=24, pady=18)
        card.pack(fill="both", expand=True, padx=18, pady=6)
        self.src_lbl = tk.Label(
            card, text="", bg=self.CARD, fg=self.FG,
            font=("Microsoft YaHei UI", 15, "bold"),
            justify="left", anchor="w", wraplength=860,
        )
        self.src_lbl.pack(fill="x")
        self.hint = tk.Label(
            card, text="", bg=self.CARD, fg=self.MUTED,
            font=("Microsoft YaHei UI", 10), justify="left", anchor="w",
            wraplength=860,
        )
        self.hint.pack(fill="x", pady=(8, 10))
        self.en_lbl = tk.Label(
            card, text="", bg=self.CARD, fg="#ffffff",
            font=("Microsoft YaHei UI", 18, "bold"),
            justify="left", anchor="w", wraplength=860,
        )
        self.en_lbl.pack(fill="x", pady=(0, 8))
        self.meta_lbl = tk.Label(
            card, text="", bg=self.CARD, fg="#9fb3c8",
            font=("Microsoft YaHei UI", 12), justify="left", anchor="w",
            wraplength=860,
        )
        self.meta_lbl.pack(fill="x")
        self.notes_lbl = tk.Label(
            card, text="", bg=self.CARD, fg="#c9d1d9",
            font=("Microsoft YaHei UI", 12), justify="left", anchor="w",
            wraplength=860,
        )
        self.notes_lbl.pack(fill="x", pady=(6, 0))

        bottom = tk.Frame(self.win, bg=self.BG2)
        bottom.pack(fill="x", padx=18, pady=(6, 16))

        def mk(text, cmd, accent=False):
            b = tk.Button(
                bottom, text=text, command=cmd, relief="flat", bd=0,
                bg=self.ACCENT if accent else "#1f2937", fg="#ffffff",
                padx=14, pady=4, font=("Microsoft YaHei UI", 10),
                activebackground="#2b3a4d", activeforeground="#ffffff",
            )
            b.pack(side="left", padx=4)
            return b

        mk("上一句", lambda: self.next(-1))
        self.reveal_btn = mk("显示答案", self.toggle_reveal, accent=True)
        mk("下一句", lambda: self.next(1))
        mk("随机", self.pick_random)
        self.mark_btn = mk("记住了", self.toggle_mastered)
        mk("刷新", self.refresh)
        mk("词汇本", self.app.open_vocab)

        self.win.bind("<space>", lambda e: self.on_space())
        self.win.bind("<Right>", lambda e: self.next(1))
        self.win.bind("<Left>", lambda e: self.next(-1))
        self.win.bind("<Key-m>", lambda e: self.toggle_mastered())
        self.win.bind("<Escape>", lambda e: self.close())

        self.refresh()
        self.win.focus_force()

    def refresh(self):
        self.all = load_review_entries()
        dates = sorted({e["date"] for e in self.all}, reverse=True)
        values = ["全部"] + dates
        self.combo["values"] = values
        if self.date_var.get() not in values:
            self.date_var.set("全部")
        self.apply_filter()

    def apply_filter(self):
        sel = self.date_var.get()
        data = [e for e in self.all if sel == "全部" or e["date"] == sel]
        if self.only_var.get():
            data = [e for e in data if not self.mastery.get(e["key"], {}).get("mastered")]
        self.entries = data
        self.idx = 0
        self.revealed = False
        self.render()

    def render(self):
        n = len(self.entries)
        if n == 0:
            self.src_lbl.config(text="还没有可复习的记录")
            self.hint.config(text="玩几句，让字幕翻出来；或取消“只看没掌握”。")
            self.en_lbl.config(text="")
            self.meta_lbl.config(text="")
            self.notes_lbl.config(text="")
            self.progress.config(text="0 句")
            self.mark_btn.config(text="记住了", state="disabled")
            return
        e = self.entries[self.idx]
        mastered = bool(self.mastery.get(e["key"], {}).get("mastered"))
        self.src_lbl.config(text=e["src"])
        self.progress.config(text=f"第 {self.idx + 1} / {n} 句" + ("　✓ 已掌握" if mastered else ""))
        self.mark_btn.config(text="取消掌握" if mastered else "记住了", state="normal")
        if not self.revealed:
            self.hint.config(text="先自己在脑子里译一遍，按空格或点“显示答案”。")
            self.en_lbl.config(text="")
            self.meta_lbl.config(text="")
            self.notes_lbl.config(text="")
            self.reveal_btn.config(text="显示答案")
            return
        self.hint.config(text="")
        self.en_lbl.config(text=e["en"])
        meta = []
        if e["tense"]:
            meta.append("时态：" + e["tense"])
        if e["verbs"]:
            meta.append("动词：" + e["verbs"])
        self.meta_lbl.config(text="\n".join(meta))
        self.notes_lbl.config(text="\n".join("· " + x for x in e["notes"]))
        self.reveal_btn.config(text="隐藏答案")

    def toggle_reveal(self):
        if not self.entries:
            return
        self.revealed = not self.revealed
        self.render()

    def on_space(self):
        if not self.entries:
            return
        if not self.revealed:
            self.revealed = True
            self.render()
        else:
            self.next(1)

    def next(self, delta):
        if not self.entries:
            return
        self.idx = (self.idx + delta) % len(self.entries)
        self.revealed = False
        self.render()

    def pick_random(self):
        if not self.entries:
            return
        if len(self.entries) > 1:
            while True:
                j = random.randrange(len(self.entries))
                if j != self.idx:
                    break
            self.idx = j
        self.revealed = False
        self.render()

    def toggle_mastered(self):
        if not self.entries:
            return
        e = self.entries[self.idx]
        cur = bool(self.mastery.get(e["key"], {}).get("mastered"))
        if cur:
            self.mastery.pop(e["key"], None)
        else:
            self.mastery[e["key"]] = {
                "mastered": True,
                "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        save_mastery(self.mastery)
        if self.only_var.get() and not cur:
            self.entries.pop(self.idx)
            if self.idx >= len(self.entries):
                self.idx = 0
            self.revealed = False
            self.render()
        else:
            self.render()

    def close(self):
        try:
            self.app.review = None
            self.win.destroy()
        except Exception:
            pass


class PreprocessWindow:
    """剧情文本批量预处理：导入/粘贴 → 批量翻译 → 写入缓存。"""

    def __init__(self, root, app):
        self.app = app
        self.win = tk.Toplevel(root)
        self.win.title("剧情预处理")
        self.win.geometry("760x560")
        self.win.configure(bg=BG)
        self.win.attributes("-topmost", True)
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self.win.after(120, self.win.lift)
        self.stop_flag = False
        self.running = False
        self.was_paused = False

        head = tk.Frame(self.win, bg=BG)
        head.pack(fill="x", padx=12, pady=(12, 4))
        tk.Label(head, text="剧情预处理", bg=BG, fg=EN_FG,
                 font=("Microsoft YaHei UI", 12, "bold")).pack(anchor="w")
        tk.Label(
            head,
            text="每行一句。已缓存的句子自动跳过；预处理期间会暂停实时翻译。",
            bg=BG, fg=NOTE_FG, font=("Microsoft YaHei UI", 9),
        ).pack(anchor="w", pady=(2, 0))

        def btn(parent, text, cmd):
            return tk.Button(
                parent, text=text, command=cmd, relief="flat", bd=0,
                bg="#1f2937", fg="#dbe4ee", activebackground="#2b3a4d",
                activeforeground="#ffffff", padx=10, pady=4,
                font=("Microsoft YaHei UI", 9),
            )

        tools = tk.Frame(self.win, bg=BG)
        tools.pack(fill="x", padx=12, pady=(6, 4))
        self.collect_btn = btn(tools, "开始采集（只存原文，不翻译）", self.toggle_collect)
        self.collect_btn.pack(side="left")
        tk.Label(tools, text="采集写入 剧情原文.txt", bg=BG, fg=NOTE_FG,
                 font=("Microsoft YaHei UI", 9)).pack(side="left", padx=8)

        body = tk.Frame(self.win, bg=BG)
        body.pack(fill="both", expand=True, padx=12)
        self.text = tk.Text(
            body, wrap="word", undo=True, bg="#111820", fg="#dbe4ee",
            insertbackground="#ffffff", relief="flat", padx=8, pady=8,
            font=("Microsoft YaHei UI", 10),
        )
        sb = ttk.Scrollbar(body, command=self.text.yview)
        self.text.configure(yscrollcommand=sb.set)
        self.text.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        foot = tk.Frame(self.win, bg=BG)
        foot.pack(fill="x", padx=12, pady=8)
        btn(foot, "导入 txt", self.import_txt).pack(side="left")
        self.start_btn = btn(foot, "开始预处理", self.start)
        self.start_btn.pack(side="left", padx=6)
        self.stop_btn = btn(foot, "停止", self.stop)
        self.stop_btn.configure(state="disabled")
        self.stop_btn.pack(side="left")
        btn(foot, "关闭", self.close).pack(side="right")

        self.progress = tk.Label(
            self.win, text="0 / 0", bg=BG, fg="#8fd18f", anchor="w",
            font=("Microsoft YaHei UI", 9),
        )
        self.progress.pack(fill="x", padx=12, pady=(0, 10))

    def toggle_collect(self):
        on = not self.app.collecting
        self.app.set_collecting(on)
        self.collect_btn.configure(
            text="停止采集" if on else "开始采集（只存原文，不翻译）"
        )
        if on:
            self.progress.configure(text="采集剧情中：播剧情/回放，字幕会自动存进 剧情原文.txt")

    def import_txt(self):
        path = filedialog.askopenfilename(
            parent=self.win, title="选择剧情文本",
            filetypes=[("文本文件", "*.txt"), ("所有文件", "*.*")],
        )
        if not path:
            return
        content = None
        for enc in ("utf-8", "utf-8-sig", "gbk", "gb18030"):
            try:
                with open(path, "r", encoding=enc) as f:
                    content = f.read()
                break
            except Exception:
                continue
        if content is None:
            self.progress.configure(text="读取失败：编码不支持")
            return
        self.text.delete("1.0", "end")
        self.text.insert("1.0", content)
        self.progress.configure(text=f"已导入 {len(content.splitlines())} 行")

    def start(self):
        if self.running:
            return
        raw = self.text.get("1.0", "end")
        lines = []
        seen = set()
        for line in raw.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if len(CJK_RE.findall(s)) < 2 or len(s) > 120:
                continue
            key = norm_key(s)
            if not key or key in seen:
                continue
            seen.add(key)
            lines.append(s)
        if not lines:
            self.progress.configure(text="没有可处理的句子")
            return
        self.running = True
        self.stop_flag = False
        self.was_paused = self.app.paused
        self.app.paused = True
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.progress.configure(text=f"0 / {len(lines)}")
        self.app.bar.set_status("预处理中…")
        threading.Thread(target=self._run, args=(lines,), daemon=True).start()

    def _run(self, lines):
        total = len(lines)
        added = skipped = errors = 0
        done = 0
        last_error = ""
        for i, s in enumerate(lines, 1):
            if self.stop_flag:
                break
            key = norm_key(s)
            if self.app.cache_get(key):
                skipped += 1
            else:
                try:
                    ctx = lines[max(0, i - 3):i - 1]
                    data = self.app.translator.translate(s, context=ctx)
                    data["analysis"] = analyze_english(
                        data.get("en", ""), data.get("verbs")
                    )
                    self.app.cache_put(key, s, data, persist=False)
                    added += 1
                except Exception as e:
                    errors += 1
                    last_error = str(e)
            done = i
            if i % 10 == 0:
                self.app.save_cache()
                self.app.ui_q.put(
                    ("pre_progress", (i, total, added, skipped, errors))
                )
        self.app.save_cache()
        self.app.ui_q.put(
            ("pre_progress", (done, total, added, skipped, errors))
        )
        self.app.ui_q.put(
            ("pre_done", (added, skipped, errors, self.stop_flag, last_error))
        )

    def set_progress(self, done, total, added, skipped, errors):
        self.progress.configure(
            text=f"{done}/{total}　新增 {added}　跳过 {skipped}　失败 {errors}"
        )

    def finished(self, added, skipped, errors, stopped, last_error=""):
        self.running = False
        self.stop_flag = False
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.app.paused = self.was_paused
        if stopped:
            msg = f"已停止：新增 {added}，跳过 {skipped}，失败 {errors}"
        else:
            msg = f"完成：新增 {added}，跳过 {skipped}，失败 {errors}"
        if errors and last_error:
            msg += f"（最近错误：{last_error[:60]}）"
        self.progress.configure(text=msg)

    def stop(self):
        self.stop_flag = True
        self.progress.configure(text="正在停止…")

    def close(self):
        self.stop_flag = True
        if self.running:
            self.app.paused = self.was_paused
        if self.app.collecting:
            self.app.set_collecting(False)
        self.app.pre = None
        try:
            self.win.destroy()
        except Exception:
            pass



class ResourceWindow:
    """资源管理：查看占用，归档/压缩旧生词本，清理缓存和剧情原文。"""

    def __init__(self, root, app):
        self.app = app
        self.win = tk.Toplevel(root)
        self.win.title("资源管理")
        self.win.geometry("720x560")
        self.win.configure(bg=BG)
        self.win.attributes("-topmost", True)
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self.win.after(120, self.win.lift)

        head = tk.Frame(self.win, bg=BG)
        head.pack(fill="x", padx=14, pady=(14, 4))
        tk.Label(head, text="资源管理", bg=BG, fg=EN_FG,
                 font=("Microsoft YaHei UI", 13, "bold")).pack(anchor="w")
        tk.Label(
            head,
            text="生词本按日期排列。选旧日期 → 归档 → 压缩归档，能省磁盘；"
                 "缓存清空后实时翻译会重新变慢。",
            bg=BG, fg=NOTE_FG, font=("Microsoft YaHei UI", 9),
            justify="left", wraplength=680,
        ).pack(anchor="w", pady=(2, 0))

        self.summary = tk.Label(
            self.win, text="", bg=BG, fg="#8fd18f", anchor="w",
            font=("Microsoft YaHei UI", 10), justify="left",
        )
        self.summary.pack(fill="x", padx=14, pady=(8, 4))

        body = tk.Frame(self.win, bg=BG)
        body.pack(fill="both", expand=True, padx=14)
        self.listbox = tk.Listbox(
            body, selectmode="extended", bg="#111820", fg="#dbe4ee",
            selectbackground="#2b4a6b", selectforeground="#ffffff",
            relief="flat", bd=0, font=("Microsoft YaHei UI", 10),
            activestyle="none",
        )
        sb = ttk.Scrollbar(body, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=sb.set)
        self.listbox.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        foot = tk.Frame(self.win, bg=BG)
        foot.pack(fill="x", padx=14, pady=8)

        def btn(parent, text, cmd, accent=False):
            return tk.Button(
                parent, text=text, command=cmd, relief="flat", bd=0,
                bg="#1f2937" if not accent else "#2f5d8a",
                fg="#dbe4ee", activebackground="#2b3a4d",
                activeforeground="#ffffff", padx=10, pady=4,
                font=("Microsoft YaHei UI", 9),
            )

        btn(foot, "打开生词本", self.open_notes).pack(side="left")
        btn(foot, "归档选中", self.archive_selected).pack(side="left", padx=6)
        btn(foot, "归档已掌握", self.archive_mastered).pack(side="left")
        btn(foot, "压缩归档（删原文件）", self.compress_archive).pack(side="left", padx=6)
        btn(foot, "刷新", self.refresh).pack(side="right")

        tools = tk.Frame(self.win, bg=BG)
        tools.pack(fill="x", padx=14, pady=(0, 10))
        btn(tools, "清理翻译缓存", self.clear_cache).pack(side="left")
        btn(tools, "删除剧情原文", self.delete_script).pack(side="left", padx=6)
        btn(tools, "打开工具文件夹", self.open_base).pack(side="right")

        self.files = []
        self.refresh()

    def refresh(self):
        self.listbox.delete(0, "end")
        self.files = []
        notes_kb = 0
        if os.path.isdir(LOG_DIR):
            for name in sorted(os.listdir(LOG_DIR), reverse=True):
                if not name.lower().endswith(".md"):
                    continue
                path = os.path.join(LOG_DIR, name)
                try:
                    size = os.path.getsize(path)
                except Exception:
                    continue
                notes_kb += size
                self.files.append(path)
                self.listbox.insert("end", f"{name}    {size / 1024:.1f} KB")
        cache_n = len(self.app.cache)
        cache_kb = os.path.getsize(CACHE_PATH) / 1024 if os.path.exists(CACHE_PATH) else 0
        script_kb = os.path.getsize(SCRIPT_PATH) / 1024 if os.path.exists(SCRIPT_PATH) else 0
        self.summary.configure(
            text=f"生词本：{len(self.files)} 个文件，共 {notes_kb / 1024:.1f} KB    "
                 f"翻译缓存：{cache_n} 句，{cache_kb:.1f} KB    "
                 f"剧情原文：{script_kb:.1f} KB"
        )

    def selected_paths(self):
        return [self.files[i] for i in self.listbox.curselection() if i < len(self.files)]

    def open_notes(self):
        try:
            os.makedirs(LOG_DIR, exist_ok=True)
            os.startfile(LOG_DIR)
        except Exception as e:
            messagebox.showerror("打开失败", str(e), parent=self.win)

    def open_base(self):
        try:
            os.startfile(BASE_DIR)
        except Exception as e:
            messagebox.showerror("打开失败", str(e), parent=self.win)

    def archive_selected(self):
        paths = self.selected_paths()
        if not paths:
            messagebox.showinfo("没有选中", "先在列表里选要归档的日期。", parent=self.win)
            return
        dest_dir = os.path.join(BASE_DIR, "归档")
        os.makedirs(dest_dir, exist_ok=True)
        moved = 0
        for src in paths:
            try:
                name = os.path.basename(src)
                dest = os.path.join(dest_dir, name)
                if os.path.exists(dest):
                    stem, ext = os.path.splitext(name)
                    dest = os.path.join(dest_dir, f"{stem}-{datetime.now():%H%M%S}{ext}")
                shutil.move(src, dest)
                moved += 1
            except Exception as e:
                messagebox.showerror("归档失败", f"{os.path.basename(src)}\n{e}", parent=self.win)
                break
        self.refresh()
        messagebox.showinfo("归档完成", f"已移动 {moved} 个文件到 归档/。", parent=self.win)

    def archive_mastered(self):
        mastery = load_mastery()
        mastered = {k for k, v in mastery.items()
                    if isinstance(v, dict) and v.get("mastered")}
        if not mastered:
            messagebox.showinfo(
                "没有已掌握", "先在复习窗里点「记住了」，这里才能归档。",
                parent=self.win,
            )
            return
        if not os.path.isdir(LOG_DIR):
            return
        if not messagebox.askyesno(
            "归档已掌握",
            "把生词本里已标记「记住了」的句子移到 归档/已掌握.md？\n"
            "原文件会删除这些句子，之后可再解压归档找回。",
            parent=self.win,
        ):
            return
        dest_dir = os.path.join(BASE_DIR, "归档")
        os.makedirs(dest_dir, exist_ok=True)
        archive_path = os.path.join(dest_dir, "已掌握.md")
        chunks = []
        moved = 0
        for name in sorted(os.listdir(LOG_DIR), reverse=True):
            if not name.lower().endswith(".md"):
                continue
            path = os.path.join(LOG_DIR, name)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()
            except Exception:
                continue
            parts = re.split(r"(?m)^## ", text)
            if len(parts) <= 1:
                continue
            kept = [parts[0].rstrip()]
            file_moved = 0
            for block in parts[1:]:
                section = "## " + block
                m_src = re.search(r"\*\*原文\*\*：([^\n]+)", section)
                m_en = re.search(r"\*\*英文\*\*：([^\n]+)", section)
                if m_src and m_en:
                    src = m_src.group(1).strip()
                    en = m_en.group(1).strip()
                    key = hashlib.sha1((src + "|" + en).encode("utf-8")).hexdigest()[:16]
                    if key in mastered:
                        chunks.append(section.strip())
                        moved += 1
                        file_moved += 1
                        continue
                kept.append(section.rstrip())
            if file_moved:
                try:
                    with open(path, "w", encoding="utf-8") as f:
                        f.write("\n\n".join(kept).rstrip() + "\n")
                except Exception:
                    pass
        if chunks:
            try:
                with open(archive_path, "a", encoding="utf-8") as f:
                    f.write("\n\n".join(chunks).rstrip() + "\n")
            except Exception as e:
                messagebox.showerror("写入失败", str(e), parent=self.win)
                return
        self.refresh()
        messagebox.showinfo(
            "归档完成", f"已归档 {moved} 句到 归档/已掌握.md。",
            parent=self.win,
        )

    def compress_archive(self):
        dest_dir = os.path.join(BASE_DIR, "归档")
        if not os.path.isdir(dest_dir):
            messagebox.showinfo("没有归档", "先归档旧生词本，再压缩。", parent=self.win)
            return
        files = [os.path.join(dest_dir, n) for n in os.listdir(dest_dir)
                 if os.path.isfile(os.path.join(dest_dir, n))]
        if not files:
            messagebox.showinfo("没有归档", "归档文件夹是空的。", parent=self.win)
            return
        if not messagebox.askyesno(
            "压缩归档",
            f"把 {len(files)} 个归档文件压成一个 zip，并删除原文件？\n"
            "之后要复习旧内容，解压这个 zip 即可。",
            parent=self.win,
        ):
            return
        zip_path = os.path.join(dest_dir, f"生词本归档-{datetime.now():%Y%m%d-%H%M%S}.zip")
        try:
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
                for path in files:
                    z.write(path, os.path.basename(path))
            for path in files:
                os.remove(path)
        except Exception as e:
            messagebox.showerror("压缩失败", str(e), parent=self.win)
            return
        messagebox.showinfo("压缩完成", f"已生成：\n{zip_path}", parent=self.win)

    def clear_cache(self):
        if not messagebox.askyesno(
            "清理翻译缓存",
            "清空后，之前翻过的句子不再秒出，会重新调用模型。确定？",
            parent=self.win,
        ):
            return
        with self.app.cache_lock:
            self.app.cache = {}
        self.app.save_cache()
        self.refresh()
        messagebox.showinfo("已清理", "翻译缓存已清空。", parent=self.win)

    def delete_script(self):
        if not os.path.exists(SCRIPT_PATH):
            messagebox.showinfo("没有文件", "剧情原文.txt 还不存在。", parent=self.win)
            return
        if not messagebox.askyesno(
            "删除剧情原文",
            "删除 剧情原文.txt？已经写入缓存的译文不受影响。",
            parent=self.win,
        ):
            return
        try:
            os.remove(SCRIPT_PATH)
        except Exception as e:
            messagebox.showerror("删除失败", str(e), parent=self.win)
            return
        self.refresh()

    def close(self):
        self.app.res = None
        try:
            self.win.destroy()
        except Exception:
            pass



class App:
    def __init__(self, root):
        self.root = root
        self.cfg = load_cfg()
        self.ocr = Ocr()
        self.translator = Translator(self.cfg)
        self.running = True
        self.paused = False
        self.region = tuple(self.cfg["region"]) if self.cfg.get("region") else None
        self.last_norm = ""
        self.recent_src = []
        self.last_src = ""
        self.last_data = None
        self.cet6_win = None
        self.vocab_win = None
        self.word_cards = load_word_cards()
        self.job_q = queue.Queue(maxsize=1)
        self.ui_q = queue.Queue()
        self.review = None
        self.pre = None
        self.res = None
        self.cache_lock = threading.Lock()
        self.cache = load_cache()
        self.collecting = False
        self.collected_keys = set()

        self.overlay = Overlay(root, self)
        self.bar = Bar(root, self)
        self.overlay.hide()

        threading.Thread(target=self.capture_loop, daemon=True).start()
        threading.Thread(target=self.worker_loop, daemon=True).start()
        threading.Thread(target=self.check_model, daemon=True).start()

        if not self.region:
            self.root.after(300, self.select_region)
        else:
            self.overlay.show_status("已就绪 · 等字幕出现")
        self.root.after(120, self.drain_ui)

    # ---------- 模型检查 ----------
    def check_model(self):
        base = self.cfg["ollama"].rstrip("/")
        try:
            r = requests.get(base + "/api/tags", timeout=3)
            names = [m.get("name", "") for m in (r.json().get("models") or [])]
        except Exception:
            self.ui_q.put(("status", "Ollama 未启动"))
            return
        if self.cfg["model"] not in names:
            self.ui_q.put(("status", "模型未下载"))
        else:
            self.ui_q.put(("status", "监听中"))

    # ---------- 区域选择 ----------
    def select_region(self):
        self.paused = True
        Selector(self.root, self, self._on_region_done)

    def _on_region_done(self, ok, region=None):
        if ok and region:
            self.region = region
            self.cfg["region"] = list(region)
            save_cfg(self.cfg)
            self.recent_src = []
            self.last_norm = ""
            self.bar.set_status(f"区域 {region[2]}x{region[3]}")
            self.overlay.show_status("已就绪 · 等字幕出现")
        else:
            self.bar.set_status("监听中" if self.region else "未选区")
        self.paused = False

    # ---------- 抓屏识别 ----------
    def capture_loop(self):
        interval = float(self.cfg.get("interval", 0.3))
        with mss.mss() as sct:
            prev_small = None
            dirty = False
            stable = 0
            last_change = 0.0
            while self.running:
                if self.paused or not self.region:
                    time.sleep(0.3)
                    prev_small = None
                    continue
                try:
                    x, y, w, h = self.region
                    mon = {"left": int(x), "top": int(y), "width": int(w), "height": int(h)}
                    frame = np.asarray(sct.grab(mon))[:, :, :3]
                except Exception:
                    time.sleep(0.5)
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                small = cv2.resize(gray, (64, 20), interpolation=cv2.INTER_AREA)
                if prev_small is None:
                    prev_small = small
                    text0 = self.ocr.read(frame)
                    if self.is_dialogue(text0):
                        if self.collecting:
                            self.collect(text0)
                        else:
                            self.submit(text0)
                    time.sleep(interval)
                    continue
                diff = float(
                    np.mean(np.abs(small.astype(np.int16) - prev_small.astype(np.int16)))
                )
                prev_small = small
                now = time.time()
                if diff > 1.5:
                    dirty = True
                    stable = 0
                    last_change = now
                elif dirty:
                    stable += 1
                # 字幕停留很短，等 3 帧(0.9s)常常已经切走；1 帧稳定就抓。
                if dirty and (stable >= 1 or now - last_change > 1.2):
                    time.sleep(0.10)
                    try:
                        x, y, w, h = self.region
                        frame = np.asarray(
                            sct.grab({"left": int(x), "top": int(y),
                                      "width": int(w), "height": int(h)})
                        )[:, :, :3]
                    except Exception:
                        pass
                    text = self.ocr.read(frame)
                    # 字幕有淡入/打字机效果，隔 0.2 秒再读一次，取更完整的那次
                    time.sleep(0.20)
                    try:
                        frame2 = np.asarray(
                            sct.grab({"left": int(x), "top": int(y),
                                      "width": int(w), "height": int(h)})
                        )[:, :, :3]
                        text2 = self.ocr.read(frame2)
                        text = pick_better_ocr(text, text2)
                    except Exception:
                        pass
                    dirty = False
                    stable = 0
                    if self.is_dialogue(text):
                        if self.collecting:
                            self.collect(text)
                        else:
                            self.submit(text)
                time.sleep(interval)

    @staticmethod
    def is_menu_text(text):
        if any(b in text for b in MENU_NOISE):
            return True
        cjk = len(CJK_RE.findall(text))
        latin = len(re.findall(r"[A-Za-z]", text))
        digits = len(re.findall(r"\d", text))
        # 菜单常见“少量汉字 + 大量英文/数字/斜杠”
        if latin >= 3 and cjk <= 12:
            return True
        if digits >= 3 and cjk <= 12:
            return True
        if "/" in text and digits:
            return True
        return False

    @staticmethod
    def is_dialogue(text):
        if not text:
            return False
        n = len(CJK_RE.findall(text))
        # 允许“嗯。”“走。”这种一字台词，别整句丢掉
        if n < 1 or len(text) > 180:
            return False
        if any(b in text for b in BAD_SUB) and len(text) < 40:
            return False
        if any(b in text for b in UI_NOISE):
            return False
        if App.is_menu_text(text):
            return False
        return not BLACKLIST.match(text.strip())

    # ---------- 缓存 / 剧情采集 ----------
    def cache_get(self, key):
        with self.cache_lock:
            item = self.cache.get(key)
            if not item or not item.get("en"):
                return None
            # 换翻译模型后，旧模型的译文不再可信；只复用同一引擎写回的条目
            engine = (getattr(self, "cfg", {}) or {}).get("translation_engine")
            if engine and item.get("engine") != engine:
                return None
            # 含已知错译的旧条目直接作废，重新翻译时才能用上新术语表
            if any(wrong in (item.get("en") or "") for wrong in EN_CORRECTIONS):
                return None
            raw_en = item.get("en") or ""
            # 原文里还夹着汉字，说明旧译文没翻干净；不要靠 EN_FIXES 遮过去，直接重译
            if CJK_RE.search(raw_en):
                return None
            out = dict(item)
            out["en"] = clean_english(raw_en)
            raw_notes = item.get("notes") or []
            out["notes"] = clean_notes(raw_notes)
            # 旧缓存里如果还有箭头、重复短语或汉字，直接作废，让上层重新翻译
            if has_broken_english(out["en"]) or CJK_RE.search(out["en"]):
                return None
            # 对照条原文里有汉字，或清洗时丢掉了坏对照，也说明旧译文不可靠
            if len(out["notes"]) != len(raw_notes):
                return None
            bad_note = any(
                CJK_RE.search((n.split("→", 1)[1] if "→" in n else ""))
                for n in raw_notes if isinstance(n, str)
            )
            if bad_note:
                return None
            out["verbs"] = list(item.get("verbs") or [])
            out["terms"] = list(item.get("terms") or [])
            # 语法规则会更新，旧缓存里的分析可能是错的；每次命中都用当前规则重算
            out["analysis"] = analyze_english(out.get("en", ""), None)
            out["flags"] = quality_flags(out.get("src", ""), out)
            out["cet6"] = find_cet6_words(out.get("en", ""), limit=8)
            out["_cached"] = True
            out["_logged"] = bool(item.get("logged"))
        if not out["analysis"]:
            out["analysis"] = analyze_english(out.get("en", ""), None)
        return out

    def cache_put(self, key, src, data, persist=True):
        if not key or not data.get("en"):
            return
        entry = {
            "src": src,
            "en": data.get("en", ""),
            "notes": list(data.get("notes") or []),
            "verbs": list(data.get("verbs") or []),
            "terms": list(data.get("terms") or []),
            "analysis": dict(data.get("analysis") or {}),
            "engine": (getattr(self, "cfg", {}) or {}).get("translation_engine", ""),
            "logged": False,
        }
        with self.cache_lock:
            self.cache[key] = entry
            if persist:
                save_cache(self.cache)

    def cache_mark_logged(self, key):
        with self.cache_lock:
            item = self.cache.get(key)
            if item and not item.get("logged"):
                item["logged"] = True
                save_cache(self.cache)

    def save_cache(self):
        with self.cache_lock:
            save_cache(self.cache)

    def collect(self, text):
        text = (text or "").strip()
        if not text:
            return
        key = norm_key(text)
        if not key or key in self.collected_keys:
            return
        if self.last_norm and difflib.SequenceMatcher(None, key, self.last_norm).ratio() > 0.90:
            return
        self.last_norm = key
        self.collected_keys.add(key)
        try:
            first = not os.path.exists(SCRIPT_PATH)
            with open(SCRIPT_PATH, "a", encoding="utf-8") as f:
                if first:
                    f.write("# 剧情原文（OCR 采集）\n\n")
                f.write(text + "\n")
        except Exception:
            return
        self.ui_q.put(("status", f"采集中… 已存 {len(self.collected_keys)} 句"))

    def set_collecting(self, enabled):
        self.collecting = bool(enabled)
        if self.collecting:
            self.collected_keys = set()
            try:
                with open(SCRIPT_PATH, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith("#"):
                            continue
                        key = norm_key(line)
                        if key:
                            self.collected_keys.add(key)
            except Exception:
                pass
            self.last_norm = ""
            self.bar.set_status(f"采集剧情中… 已有 {len(self.collected_keys)} 句")
        else:
            self.last_norm = ""
            self.bar.set_status(f"采集结束：{len(self.collected_keys)} 句")

    def open_preprocess(self):
        try:
            if self.pre is not None and self.pre.win.winfo_exists():
                self.pre.win.deiconify()
                self.pre.win.lift()
                return
        except Exception:
            pass
        self.pre = PreprocessWindow(self.root, self)

    def open_resources(self):
        try:
            if self.res is not None and self.res.win.winfo_exists():
                self.res.win.deiconify()
                self.res.win.lift()
                self.res.refresh()
                return
        except Exception:
            pass
        self.res = ResourceWindow(self.root, self)

    def open_cet6(self):
        data = self.last_data
        if not data or not data.get("cet6"):
            self.bar.set_status("这句没有可标注的词，已打开词本")
            self.open_vocab()
            return
        try:
            if self.cet6_win is not None and self.cet6_win.win.winfo_exists():
                self.cet6_win.win.deiconify()
                self.cet6_win.win.lift()
                self.cet6_win.refresh(self.last_src, data)
                return
        except Exception:
            pass
        self.cet6_win = Cet6Window(self.root, self, self.last_src, data)

    def open_vocab(self):
        try:
            if self.vocab_win is not None and self.vocab_win.win.winfo_exists():
                self.vocab_win.win.deiconify()
                self.vocab_win.win.lift()
                return
        except Exception:
            pass
        self.vocab_win = VocabWindow(self.root, self)

    def remember_context(self, text):
        text = (text or "").strip()
        if not text:
            return
        self.recent_src.append(text)
        self.recent_src = self.recent_src[-3:]

    def submit(self, text, force=False):
        norm = norm_key(text)
        if not norm:
            return
        if self.last_norm and difflib.SequenceMatcher(None, norm, self.last_norm).ratio() > 0.90:
            return
        self.last_norm = norm
        cached = None if force else self.cache_get(norm)
        if cached:
            self.remember_context(text)
            self.ui_q.put(("result", (text, cached)))
            return
        try:
            self.job_q.put_nowait(text)
        except queue.Full:
            try:
                self.job_q.get_nowait()
            except queue.Empty:
                pass
            try:
                self.job_q.put_nowait(text)
            except queue.Full:
                pass

    def worker_loop(self):
        while self.running:
            try:
                text = self.job_q.get(timeout=0.5)
            except queue.Empty:
                continue
            self.ui_q.put(("status", "翻译中…"))
            try:
                data = self.translator.translate(text, context=self.recent_src[-2:])
                verbs_hint = data.get("verbs") or None
                data["analysis"] = analyze_english(data.get("en", ""), verbs_hint)
                data["flags"] = quality_flags(text, data)
                data["cet6"] = find_cet6_words(data.get("en", ""), limit=8)
                if re.search(r"[。！？!?…][\"'”’」』]?$", text.strip()):
                    self.cache_put(norm_key(text), text, data)
                self.remember_context(text)
                self.ui_q.put(("result", (text, data)))
            except Exception as e:
                self.ui_q.put(("error", str(e)))

    # ---------- UI 更新 ----------
    def drain_ui(self):
        while True:
            try:
                kind, payload = self.ui_q.get_nowait()
            except queue.Empty:
                break
            if kind == "result":
                src, data = payload
                self.last_src = src
                self.last_data = data
                self.overlay.show(src, data)
                if not data.get("_cached") or not data.get("_logged"):
                    self.log(src, data)
                    self.cache_mark_logged(norm_key(src))
                if data.get("_cached"):
                    self.bar.set_status("缓存命中")
                else:
                    self.bar.set_status("监听中")
            elif kind == "error":
                self.overlay.show_error(str(payload))
                self.bar.set_status("模型错误")
            elif kind == "status":
                self.bar.set_status(str(payload))
            elif kind == "pre_progress":
                if self.pre is not None:
                    self.pre.set_progress(*payload)
            elif kind == "pre_done":
                if self.pre is not None:
                    self.pre.finished(*payload)
                    self.paused = self.pre.was_paused
        self.root.after(120, self.drain_ui)

    # ---------- 生词本 ----------
    def log(self, src, data):
        try:
            os.makedirs(LOG_DIR, exist_ok=True)
            day = datetime.now().strftime("%Y-%m-%d")
            path = os.path.join(LOG_DIR, f"{day}.md")
            first = not os.path.exists(path)
            with open(path, "a", encoding="utf-8") as f:
                if first:
                    f.write(f"# 游戏字幕生词本 {day}\n\n")
                f.write(f"## {datetime.now().strftime('%H:%M:%S')}\n")
                f.write(f"**原文**：{src}\n\n")
                f.write(f"**英文**：{data.get('en', '')}\n\n")
                if data.get("flags"):
                    f.write(f"**可疑**：{'；'.join(data['flags'])}\n\n")
                analysis = data.get("analysis") or {}
                if analysis.get("tense"):
                    f.write(f"**时态**：{analysis['tense']}\n\n")
                if analysis.get("verbs"):
                    f.write(f"**动词**：{'；'.join(analysis['verbs'])}\n\n")
                f.write("**解析**：\n")
                for n in (data.get("notes") or []):
                    f.write(f"- {n}\n")
                for item in (data.get("cet6") or [])[:5]:
                    pos = item.get("pos") or word_pos(item.get("meaning", ""))
                    meaning = vocab_meaning(item.get("meaning", ""), limit=40)
                    line = f"- 词汇：{item.get('word', '')} {item.get('phonetic', '')}".strip()
                    if pos:
                        line += f" ({pos})"
                    if meaning:
                        line += f" {meaning}"
                    f.write(line + "\n")
                for t in (data.get("terms") or []):
                    if isinstance(t, dict) and t.get("cn"):
                        f.write(f"- 术语：{t.get('cn')} = {t.get('en', '')}\n")
                    elif isinstance(t, str) and t.strip():
                        f.write(f"- 术语：{t}\n")
                f.write("\n")
        except Exception:
            pass

    def open_log(self):
        try:
            os.makedirs(LOG_DIR, exist_ok=True)
            os.startfile(LOG_DIR)
        except Exception:
            pass

    # ---------- 控件 ----------
    def toggle_pause(self):
        self.paused = not self.paused
        self.bar.set_status("已暂停" if self.paused else "监听中")

    def retranslate(self):
        if not self.region:
            self.bar.set_status("请先框选字幕区域")
            return
        self.bar.set_status("重新识别…")

        def run():
            try:
                x, y, w, h = self.region
                with mss.mss() as sct:
                    frame = np.asarray(
                        sct.grab({"left": int(x), "top": int(y),
                                  "width": int(w), "height": int(h)})
                    )[:, :, :3]
                text = self.ocr.read(frame)
                if text and self.is_dialogue(text):
                    self.last_norm = ""
                    self.submit(text, force=True)
                else:
                    self.ui_q.put(("status", "没识别到字幕"))
            except Exception as e:
                self.ui_q.put(("error", str(e)))

        threading.Thread(target=run, daemon=True).start()

    def cycle_anchor(self):
        order = ["above", "below", "right", "cover"]
        labels = {
            "above": "字幕上方", "below": "字幕下方",
            "right": "字幕右侧", "cover": "覆盖原字幕",
        }
        cur = self.cfg.get("anchor", "above")
        self.cfg["anchor"] = order[(order.index(cur) + 1) % len(order)] if cur in order else "above"
        save_cfg(self.cfg)
        if getattr(self.overlay, "drag_enabled", False):
            self.overlay.set_drag(False)
            try:
                self.bar.drag_btn.configure(text="移动")
            except Exception:
                pass
        self.bar.set_status("位置：" + labels[self.cfg["anchor"]])
        self.overlay.place()

    def toggle_drag(self):
        cur = not getattr(self.overlay, "drag_enabled", False)
        self.overlay.set_drag(cur)
        self.overlay.win.deiconify()
        if cur:
            if not self.overlay.lbl_en.cget("text"):
                self.overlay.show_status("拖动我到想要的位置")
            self.bar.set_status("拖动译文框，放好后点“锁定”")
            try:
                self.bar.drag_btn.configure(text="锁定")
            except Exception:
                pass
        else:
            self.bar.set_status("位置已锁定")
            try:
                self.bar.drag_btn.configure(text="移动")
            except Exception:
                pass
            self.overlay.place()

    def move_to_next_monitor(self):
        try:
            with mss.mss() as sct:
                mons = list(sct.monitors[1:])
        except Exception:
            mons = []
        if len(mons) < 2:
            self.bar.set_status("只检测到一块屏")
            return
        ow = max(560, self.overlay.win.winfo_width())
        oh = max(120, self.overlay.win.winfo_height())
        cur = self.overlay.win.winfo_x() + ow // 2
        idx = 0
        for i, m in enumerate(mons):
            if m["left"] <= cur < m["left"] + m["width"]:
                idx = i
                break
        target = mons[(idx + 1) % len(mons)]
        px = target["left"] + (target["width"] - ow) // 2
        py = target["top"] + 80
        self.cfg["anchor"] = "free"
        self.cfg["free_x"] = int(px)
        self.cfg["free_y"] = int(py)
        save_cfg(self.cfg)
        self.overlay.set_drag(False)
        self.overlay.win.deiconify()
        try:
            self.bar.drag_btn.configure(text="移动")
        except Exception:
            pass
        self.overlay.place()
        self.bar.set_status(f"已移到另一块屏（{target['width']}x{target['height']}）")

    def open_review(self):
        try:
            if self.review is not None and self.review.win.winfo_exists():
                self.review.win.deiconify()
                self.review.win.lift()
                self.review.refresh()
                return
        except Exception:
            pass
        self.review = ReviewWindow(self.root, self)

    def quit(self):
        self.running = False
        try:
            self.root.destroy()
        except Exception:
            pass
        os._exit(0)


def main():
    set_dpi_aware()
    set_low_priority()
    root = tk.Tk()
    root.withdraw()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
