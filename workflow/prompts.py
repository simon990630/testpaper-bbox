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
# verify — judge a candidate question box drawn on a zoomed context crop.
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
ANSWER = """The images below are questions cropped from a test paper (each image is one question; see the labels for the question numbers).
Crop order / question labels: {q_labels}

Using these cropped question images, answer the user's question. Requirements:
- If a cropped image is incomplete or visually problematic (missing options, cut-off stem, illegible content), refuse to answer or request a re-crop — do not guess from partial content.
- Answer only from what is actually visible in the images. For uncertain information or knowledge gaps, say you don't know and provide objective analysis rather than fabricated analysis.
- For multiple-choice questions, give the answer you judge to be correct (the letter + the option content) and briefly explain the reasoning.
- Answer in English, clearly and well-organized, broken down point by point by question number.

The user's question: "{question}"""


# ---------------------------------------------------------------------------
# Batched bbox — glm-5v-turbo sees the whole page + OCR layout blocks and
# emits final per-question normalized boxes in one call. Type-agnostic
# (handles both objective MCQ and subjective questions). Replaces the old
# per-question VERIFY + REFINE two-step and the deterministic grouping.
# ---------------------------------------------------------------------------
BBOX_BATCHED = """【任务】
目标范围：{targets}（"ALL" = 全部；题号列表 = 只输出那些）。
从下面 OCR blocks + 图像里识别每一道自包含的题，输出归一化坐标框。每个 crop 会被
独立送进 VLM 答题 —— 缺题干/上下文/选项/答题区/切一半，下游就不可能答对，宁可框大。

==== OCR blocks（归一化 0–1000，[左,上,右,下]，以图为准，可能漏读/切碎/合并）====
{ocr_blocks}

==== 几何规则 ====
- 边界取极值：左=min、右=max、上=题号起始、下=末行底端。题干/选项/图/表/方程/答题区逐行扫 —— 题干常比选项宽（右边不能只对齐选项），图常在题干下方或旁侧。

==== 形态示例（学这些 pattern + notes 怎么引用证据）====

形态 1（单栏 MCQ：题干+选项连续）：
{{"q": 1, "type": "mcq", "boxes": [[76,242,265,335]], "parts": ["stem","options"], "notes": ""}}

形态 2（跨栏 MCQ → 必须 multi-box。**触发条件：题干可见但选项/答题区不在同栏时，必须扫下一栏顶 OCR block 找剩余部分**，找到了就 multi-box 合并，不许只输出题干框就放弃。分布不固定：可能题干+部分选项在上一栏底、剩余选项在下一栏顶；也可能题干在上一栏底、全部选项在下一栏顶；或其他形态。判断哪些内容属于同一道题，看 OCR block 内容 + 图证据）：
{{"q": 4, "type": "mcq", "boxes": [[76,738,263,843], [263,242,478,308]], "parts": ["stem","options"],
  "notes": "Block 12-14 = 题干+A/B（左栏底）；Block 3-4 = C/D（右栏顶，无题号前缀）"}}

形态 3（主观题：题干+答题区）：
{{"q": 10, "type": "subjective", "boxes": [[400,500,750,900]], "parts": ["stem","answer_space"], "notes": ""}}

形态 4（共享上下文 group：多道题引用同一段 passage / 案例 / 数据 / 图表，或共享一句
       顶部指令。**共享上下文 + 所有引用它的子题必须一起框进同一个 group** —— 子题
       单独答会缺上下文。子题格式不限：(a)(b)(c)、1/2/3、Soalan 1/2/3 都算）：
{{"q": 11, "type": "group", "boxes": [[100,200,400,500], [400,200,700,450]], "parts": ["context","sub_questions","answer_space"],
  "notes": "Block 8 共享情境 + 子题 11(a)(b)(c) 共框"}}

形态 5（阅读理解 / 共享指令：顶部 passage 或指令 + 下方多道编号题。形态 4 的特例 ——
       编号是 1/2/3 而非 (a)(b)(c) 时容易漏，务必合并）：
{{"q": 12, "type": "group", "boxes": [[100,100,500,300], [100,310,500,400], [100,410,500,500]], "parts": ["context","sub_questions","answer_space"],
  "notes": "Block 5-7 = passage；Block 8-10 = Soalan 1/2/3（每题单独答都需 passage，合框）"}}

形态 6（短指令 + 子题：顶部一行/几行短指令（如 "What number is represented..."、
       "Bina ayat berdasarkan..."）+ 下方多道编号题。指令短到容易被当成 section header
       忽略，但子题没它就不知道要做什么 —— 必须合框）：
{{"q": 13, "type": "group", "boxes": [[100,80,500,150], [100,160,500,360], [100,370,500,570]], "parts": ["context","sub_questions","answer_space"],
  "notes": "Block 2 = 顶部指令 'What number is represented in each question below'；Block 3-5 = Q1（位值图）；Block 6-8 = Q2（硬币图）—— 子题单独看不知要算什么，合框"}}

==== 输出契约 ====
输出单个 JSON：{{"results": [ ... 上面形态 ... ]}}。不要解释、不要代码块标记。
- q：整数，按 q 升序，不能漏题（整页无题号时按阅读顺序赋 1,2,3,...）。
- boxes：0–1000 归一化 [左,上,右,下]，左<右、上<下。一框=内容连续；多框=跨栏或分离。
- type：mcq / subjective / group / other（说明文字、图标题等非题内容）。
- parts：从 ["context","stem","options","sub_questions","answer_space","figure","table","equation"] 选框内实际包含的部分。
- notes：跨栏/OCR 漏读/共享上下文等情况必须引用具体证据（block idx 或原文片段）；无可述留空。"""
