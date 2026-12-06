# Game Subtitle Tutor

> 把游戏里的中文字幕实时翻成英文，并标出**时态、动词原形、分词形态和中英片段对照**。
> 面向英语基础薄弱、想边玩边学的人；全程本机运行，不需要任何在线翻译 API Key。

一个 Windows 上的实时字幕学习工具：框选游戏字幕区域 → OCR 识别中文 → 本地大模型翻译 → 规则引擎标注语法 → 悬浮窗显示 → 自动记进生词本 → 随时复习。

> 这是通用工具，不绑定任何游戏。仓库不包含游戏素材、剧情文本或模型权重。

## 功能

- **实时字幕翻译**：截屏 OCR + 本地 Ollama 模型，字幕出现后几秒内出英文。
- **语法标注**：时态、语态、动词原形 → 句中形式，例如 `drench → drenched（过去分词·作定语）`、`advance → advancing（现在分词）`。
- **片段识别**：旁白式的「介词短语 + 名词 + 分词」不会被硬说成过去时，会标「无明显谓语（句子片段）」。
- **悬浮窗**：置顶、鼠标穿透；可自由拖动、跨副屏、覆盖在原字幕上。
- **生词本**：每句写入 `notes/YYYY-MM-DD.md`，包含原文、英文、时态、动词、对照。
- **复习模式**：先看中文回忆英文，按空格显示答案；支持日期筛选、只看没掌握、随机、标记掌握。
- **零 API Key**：只访问本机 `127.0.0.1:11434` 的 Ollama；截图和生词本都不上传。

## 工作原理

```text
┌──────────────┐   ┌──────────────┐   ┌─────────────────────┐
│  mss 截屏     │ → │ RapidOCR     │ → │ Ollama / Qwen2.5-7B │
│  区域 + 帧差  │   │ PP-OCRv4 ONNX│   │ JSON: en/notes/verbs│
└──────────────┘   └──────────────┘   └──────────┬──────────┘
                                                 │
┌──────────────┐   ┌──────────────┐   ┌──────────▼──────────┐
│ 生词本/复习   │ ← │ tkinter 悬浮窗│ ← │ 规则语法引擎         │
│ Markdown/JSON│   │ 置顶/穿透/拖动│   │ 时态/语态/动词原形   │
└──────────────┘   └──────────────┘   └─────────────────────┘
```

1. **截屏**：`mss` 按框选区域抓屏，先做帧差；字幕动画稳定 3 帧后再 OCR，并隔 0.3 秒补读一次，减少打字机效果漏字。
2. **OCR**：`RapidOCR`（PaddleOCR 的 PP-OCRv4 ONNX 模型），CPU 运行，按坐标排序合并。
3. **翻译**：把中文发给本机 Ollama 的 `qwen2.5:7b-instruct`，要求返回 `en`（译文）、`notes`（中英片段对照）、`verbs`（句中动词）、`terms`（术语）。
4. **语法**：不依赖模型。自写规则引擎维护助动词、情态动词、不规则动词表，按词尾推断原形和形态，判断进行时、完成时、被动、一般过去时，并识别句子片段。
5. **显示/记录**：`tkinter` 无边框置顶窗口；Markdown 生词本；复习窗读取生词本并记录掌握状态。

> 为什么语法不交给模型：7B 模型讲语法经常自信地讲错。翻译和词汇对照交给模型，时态和动词形态交给可测试的规则，准确率更高。

## 环境要求

- Windows 10/11（当前版本依赖 Win32 置顶/穿透和 DPI API）
- Python 3.10–3.12
- [Ollama](https://ollama.com/) 已安装并运行
- 模型：`qwen2.5:7b-instruct`（约 4.7 GB 显存；8 GB 显存较稳）
- 首次安装依赖需要能访问 PyPI；日常运行不需要外网

## 快速开始

### 1. 安装并拉取模型

安装 Ollama 后，在命令行执行：

```bat
ollama pull qwen2.5:7b-instruct
```

确认服务在跑：浏览器打开 <http://127.0.0.1:11434> 能看到 `Ollama is running`。

### 2. 安装本项目

双击 `setup.bat`。它会：

- 创建 `.venv`
- 安装 `requirements.txt`
- 如果没有 `config.json`，从 `config.example.json` 复制
- 如果没有 `glossary.json`，从 `glossary.example.json` 复制

也可以手动：

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy config.example.json config.json
copy glossary.example.json glossary.json
python app.py
```

### 3. 启动

双击 `run.vbs`（推荐，无黑框），或 `run.bat`。

第一次启动会全屏变暗，用鼠标**框住游戏字幕出现的那一条区域**，松开即开始。

## 使用

最短上手：

1. 双击 `run.vbs` 启动，框住游戏字幕那一条。
2. 正常玩，译文框会跟着字幕更新。
3. 要挪译文框：点「移动」，拖到位置，再点「锁定」。
4. 要挪工具条：拖最左边的 `⠿`，位置会自动记住。

控制栏：

| 按钮 | 作用 |
|---|---|
| `⠿` | 拖动控制条，位置自动保存 |
| 框选 | 重新划定字幕区域 |
| 暂停 | 暂停/继续识别 |
| 重译 | 当前这句重新 OCR + 翻译 |
| 位置 | 字幕上方 → 下方 → 右侧 → 覆盖原字幕 |
| 移动 | 译文框变蓝边，可拖动到任意位置/副屏；再点「锁定」恢复穿透 |
| 副屏 | 一键移到另一块屏幕上方居中（需扩展显示模式） |
| 复习 | 打开复习窗 |
| 词本 | 打开 `notes/` |
| × | 退出 |

悬浮窗从上到下：

```text
原文（灰色小字）
英文（白色大字）
时态：现在进行时（are + 现在分词）
动词：be → are（助动词）；advance → advancing（现在分词）
· 中文片段 → 英文对照
```

复习窗快捷键：`空格` 显示答案/下一句，`←` `→` 翻句，`M` 标记掌握，`Esc` 关闭。

## 配置

`config.json` 常用字段：

| 字段 | 说明 |
|---|---|
| `region` | 字幕区域 `[x, y, w, h]`，首次框选后自动写入 |
| `model` | Ollama 模型名，默认 `qwen2.5:7b-instruct` |
| `ollama` | 本地服务地址，默认 `http://127.0.0.1:11434` |
| `font_size` / `note_size` | 英文/解析字号 |
| `opacity` | 悬浮窗不透明度 |
| `anchor` | `above` / `below` / `right` / `cover` / `free` |
| `free_x` / `free_y` | 自由拖动后的位置 |
| `bar_x` / `bar_y` | 控制条位置 |
| `interval` | 截屏间隔（秒） |

## 术语表

编辑 `glossary.json`，键是中文，值是英文：

```json
{
  "指挥官": "Commander",
  "感染体": "the Infected",
  "保育区": "Nurture Zone"
}
```

术语会进入翻译提示词，并只让模型返回表内术语。游戏专有名词建议自己补；不补也能用。

## 隐私

- 截图只在内存中处理，不落盘、不上传。
- 唯一网络请求是 `127.0.0.1:11434` 的本地 Ollama。
- 生词本和复习记录只写在本机项目目录。
- 没有遥测、没有账号、没有云同步。

## 已知限制

- Windows-only：置顶/穿透/DPI 用了 Win32 API；跨平台需要重写 overlay 层。
- 7B 模型每句约 2–5 秒（视 GPU 而定）；剧情点一下才继续，通常来得及。
- OCR 对生僻字/艺术字可能认成形近字；译文一般仍可读，可用「重译」。
- 规则语法引擎覆盖常见时态和分词，不保证覆盖所有从句；复杂句建议结合生词本复盘。
- 字幕必须可见；模拟器被完全遮挡时截不到。

## 相关开源项目

- [Translumo](https://github.com/ramjke/Translumo)：C# 实时屏幕翻译，游戏/硬字幕，Apache-2.0，最接近的参考。
- [Pot](https://github.com/pot-app/pot-desktop)：跨平台划词/OCR 翻译，插件化，GPL-3.0。
- [LunaTranslator](https://github.com/HIllya51/LunaTranslator)：视觉小说文本 hook + OCR + 翻译，GPL-3.0。

本项目的差异点是「学习向」：不只给译文，还把时态、动词原形、分词作定语、片段判断和复习流程做进实时浮窗。

## 开发

```bat
.venv\Scripts\activate
python -m unittest discover -s tests -v
```

当前 `app.py` 是单文件原型，便于直接运行；后续计划拆成 `capture / ocr / translate / grammar / overlay / review` 模块，并补更多语法测试。

## License

MIT。第三方依赖和模型的许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 免责声明

本项目是非官方工具，与 Kuro Games 及任何游戏发行商无关；不包含游戏代码、美术、剧情文本或模型权重。
仅通过屏幕像素做 OCR，不读取游戏内存、不注入进程、不绕过反作弊。请在遵守游戏用户协议的前提下用于个人语言学习。
