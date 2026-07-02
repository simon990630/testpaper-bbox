"""Prompt templates for the testpaper-bbox-mcq-driven workflow.

The bbox pipeline is now OCR-driven (GLM-OCR `layout_parsing` proposes real
layout blocks, deterministic geometry groups them into per-question candidate
boxes). The only model prompts we still need are:

  * VERIFY   — glm-5v-turbo judges a candidate box on a zoomed overlay.
  * INTENT   — map a free-form user question to target question numbers when
               the regex fast-path can't find explicit numbers.
  * ANSWER   — feed cropped question images + user question back to the model.

`.format(...)` is used to fill placeholders, so any literal curly braces in
the prompt text are escaped as `{{` / `}}`.
"""

# ---------------------------------------------------------------------------
# Intent — map a free-form user question to target objective-question numbers.
# Used only when regex fast-path fails to find explicit numbers.
# ---------------------------------------------------------------------------
INTENT = """用户针对这张试卷图片提了一个问题。请判断这个问题涉及试卷上的哪些客观题题号。

用户的问题：「{question}」

规则：
- 如果问题明确或隐含指向某几道题，列出这些题号。
- 如果问题是关于整张卷子/全部题目，输出 "all"。
- 如果完全无法判断涉及哪些题，也输出 "all"。

只输出 JSON（二选一）：
{{"target": [1, 4, 9]}}
或
{{"target": "all"}}"""

# ---------------------------------------------------------------------------
# Verify — judge a candidate question box drawn on a zoomed context crop.
# Ported verbatim from .claude/skills/testpaper-bbox-mcq/scripts/bbox_mcq.py.
# ---------------------------------------------------------------------------
VERIFY = """这是一张试卷的【局部放大图】，我用【红框】标出了第 {q} 题（客观选择题）的候选区域。
红框四周留了一圈边距，边距里可能露出【相邻内容】，请据此判断红框是否【完整且仅仅】框住了第 {q} 题。

OCR 读到第 {q} 题应包含的文字（供核对，可能有个别识别误差）：
{expected}

检查要点：
1. 有没有属于第 {q} 题的内容落在【红框外】被切掉？在哪条边（top/bottom/left/right），具体文字是什么？
   题干 + 全部选项（A/B/C/D，或每个选项是图/表）都要在框内。
2. 红框内有没有【混入】不属于第 {q} 题的内容（上一题/下一题/别栏/页眉页脚）？具体文字是什么？

只输出 JSON：
{{"q": {q}, "complete": true 或 false,
  "cut_off": [{{"edge": "bottom", "text": "被切掉的那段原文"}}],
  "extra": [{{"text": "混入的那段原文"}}],
  "notes": "简述"}}
如果完整且干净，complete=true 且 cut_off/extra 为空数组。"""

# ---------------------------------------------------------------------------
# Final answer — feed cropped question images + user question back to model.
# ---------------------------------------------------------------------------
ANSWER = """The images below are objective questions cropped from a test paper (each image is one question; see the labels for the question numbers).
Crop order / question labels: {q_labels}

Using these cropped question images, answer the user's question. Requirements:
- Answer only from what is actually visible in the images; if something cannot be read, say so — do not fabricate content.
- For multiple-choice questions, give the answer you judge to be correct (the letter + the option content) and briefly explain the reasoning.
- Answer in English, clearly and well-organized, broken down point by point by question number.

The user's question: "{question}"""
