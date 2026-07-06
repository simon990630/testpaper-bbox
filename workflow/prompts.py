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


# ---------------------------------------------------------------------------
# Batched bbox — glm-5v-turbo sees the whole page + OCR layout blocks and
# emits final per-question normalized boxes in one call. Type-agnostic
# (handles both objective MCQ and subjective questions). Replaces the old
# per-question VERIFY + REFINE two-step and the deterministic grouping.
# ---------------------------------------------------------------------------
BBOX_BATCHED = """这是一张试卷的整页图片。GLM-OCR 已经把版面切成了若干 layout block
（见下方列表，含每个 block 的文字摘要和归一化坐标）。你的任务：在图上识别【每一道题】，
判断哪些 block 属于该题，然后输出该题的最终归一化坐标框。

⚠️ 题型不限：可能是客观选择题（MCQ，含 A/B/C/D 选项），也可能是主观题
   （问答题、计算题、作文题等，含答题空间）。你需要自己判断每道题的题型。
⚠️ OCR 只是参考：它的 block 划分基本准但会有偏差 —— 有的题内容被切碎、
   有的内容 OCR 漏读了、甚至整道题 OCR 没识别到。你必须以图为准，发现
   OCR 漏的内容就按图框出来，发现 OCR 漏的题就自己补上。
⚠️ 目标题号范围：{targets}。如写 "ALL"，框出图上所有题；如是题号列表，
   只输出那些题。

==== 全部 OCR layout block（归一化 0–1000，[左,上,右,下]）====
{ocr_blocks}

==== 工作步骤 ====
1. 在图上逐栏扫描，找到每道题的题号（如 "8." "10." "16."）。⚠️ 只认以题号
   格式开头的行（数字 + 点号/空格 + 题干文字）；页眉页脚、章节标题、说明文字
   【不是题目】。
2. 对每道题，确定它的【全部内容范围】：
   - 题干（题号起到问号或句号止，含中间的图/表/方程）
   - 客观题：4 个选项 A/B/C/D（可能在题干下方同栏，也可能跨栏到下一栏顶部 ——
     必须按下面的"客观题选项搜寻顺序"找）
   - 主观题：答题空间（横线、方框、空白区）
   - 题干里引用的图（Rajah / Diagram）+ 图例 caption
3. 对照 OCR block 列表，确认你的框涵盖了相关 block；如果图上有内容但 OCR 列表
   里没对应 block，说明 OCR 漏读 —— 仍按图框，notes 里注明 "OCR 漏读"。
4. 如果整道题在 OCR 列表里完全没有 block，但你图上能看到 —— 补出来，notes 注明。

==== 未标号 block 的归属（关键，必须先判断）====
OCR 列表里可能有些 block 内容像题目（题干 / 选项 / 问句）但【没有题号前缀】。
遇到这种 block，【绝对不要凭内容像题目就直接编造题号】。按下面的位置 + 上下文
规则判断归属：

A. 位置分类：
   - 位置①：【整页最顶】（第一栏顶部，y < 整页高度 15%）—— 可能是上页接续的题或
     首页首题。
   - 位置②：【后续栏顶部】（第 2/3/4 栏的最顶）—— 这是跨栏延续的高风险位置。

B. 归属判断：
   - 位置① + 内容完整（题干 + 4 选项 / 答题空间）：按独立题处理，给一个与已有
     题号相邻的合理编号（前可见题号 +1 或 -1）。
   - 位置② → 必须先去 OCR 列表里找【上一栏底部最后一道有题号的题】，检查它是否
     完整：
       * 该题题干是否以问号 "?" / 句号结尾？
       * 该题下方同栏内能否找到 4 个选项 A/B/C/D？
       * 该题是否含 Rajah/Diagram 图但没有 "Cari/Hitung/Calculate..." 这类问题行？
     只要任一信号显示该题【没完整结束】，当前无题号 block 就是它的跨栏延续：
       → 归到那道题
       → 该题输出为【多框】（第一个框 = 上一栏的题干，第二个框 = 这个延续 block）
     只有当上一栏底那道题【已完整结束】时，位置②的 block 才考虑作为独立新题。

C. 例（仅示意规则，不要套题号）：
   - 上一栏底有 "10 Dalam Rajah 5, PQR ialah tangen kepada bulatan..." + Rajah 5 图
     但没看到 "Cari nilai x" / 选项 → 该题不完整
   - 下一栏顶部出现 "Cari nilai x. A 15° C 35° / B 22° D 70°" → 这是该题的延续
   - 该题输出：boxes=[[题干框], [选项框]]，type=mcq，notes="跨栏：题干在上一栏底部，
     选项 + 问句延续到本栏顶部"

==== 出框规则 ====
1. 上边界：落在题号【上方一行高的空白缝】里（上一题内容与本题题号之间）。
2. 下边界：落在下一题题号【上方】的空白缝里 —— 不要紧贴选项 D 或末行，
   留一点缓冲。最后一题的下边界落在页脚空白处。
3. 左右边界：扫描这道题【所有内容行】（题干 / 选项 / 图 / 表 / 方程）各自的最左、
   最右像素位置。右边界 = 所有这些行右端的【max】，左边界 = 所有这些行左端的【min】，
   左右各留 ~1 字符宽缓冲。
   ⚠️ 题干和选项谁更宽【不固定】—— 多行折行的长题干常常比单行选项宽，此时若
   只按选项定右边界，题干右半会被切掉；反之长选项（含图/方程）也可能比题干宽，
   只按题干定右边界会切掉选项。必须逐行扫描后取极值，不能只看一类行。
4. 跨栏题：输出多个框 —— 第一个框是题干（本栏底部），后续框是选项/答题区
   （下一栏顶部，紧贴下一题题号【正上方】的 4 行/相关内容）。⚠️ 是题号
   【上方】那几行，不是题号【下方】（下方是下一题自己的选项）。
5. 【客观题选项搜寻顺序，必须按此找】：
   a. 先看题干下方同栏：能否找到 4 个 A/B/C/D 选项？
   b. 同栏找不到（下方是空白/页脚/下一题题号）→ 必须去【下一栏顶部】找：
      紧贴下一题题号【正上方】的那 4 行通常就是本题跨栏过来的选项。
   c. 下一栏顶部也找不到 → 才考虑"选项在下一页"或"题目本身残缺"，
      notes 里说明。
   ⚠️ 不要在 b 步骤就放弃并臆测"选项可能跨页"——只要页面上有下一栏，
      先去那里找。大多数 SPM 试卷的跨栏题选项都在下一栏顶部。
6. 【题号识别】只把以题号格式开头的（如 "8." "10." "16."）当作题目。
   页眉、页脚、章节标题（如 "Kertas Model SPM"、"Section A"）【不算题目】。
   如果某段文字没有题号、也不像题干延续，就不要为它生成结果。
7. 框宁大勿小：宁可多框一点空白，也不能切掉任何内容。

==== 输出契约 ====
只输出一个 JSON，不要任何解释、不要代码块标记：
{{"results": [
  {{ "q": 1, "type": "mcq", "boxes": [[76,242,265,335]],
    "parts": ["stem","options"], "notes": ""}},
  {{ "q": 4, "type": "mcq", "boxes": [[76,738,263,843], [263,242,478,308]],
    "parts": ["stem","options"], "notes": "跨栏：题干在左栏底，选项跨到右栏顶"}},
  {{ "q": 10, "type": "subjective", "boxes": [[400,500,750,900]],
    "parts": ["stem","answer_space"], "notes": ""}},
  {{ "q": 16, "type": "mcq", "boxes": [[100,200,400,500]],
    "parts": ["stem","options","figure"], "notes": "OCR 漏读 Rajah 图，已按图补框"}}
]}}

字段约束：
- boxes 为 0–1000 归一化 [左,上,右,下]，左<右、上<下。
- 单框=内容连续；多框=跨栏或内容分散（如题干 + 选项分离、题干 + 图分离）。
- type：mcq（选择题）/ subjective（主观题）/ other（其它，notes 说明）。
- parts：列出框内包含的内容部分，从 ["stem","options","answer_space","figure","table","equation"] 里选。
- notes：自由文本，简短说明值得注意的点（跨栏、OCR 漏读、题型判断理由等）；
  无可述时留空字符串。
- 题目按题号升序排列；不能漏题（除非该题号确实不在目标范围内）。"""


