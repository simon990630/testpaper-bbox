"""Prompt templates for the testpaper-bbox workflow.

Three-stage bbox pipeline: GLM-OCR proposes layout blocks; glm-5v-turbo
groups them by question (Call 1, GROUP_BLOCKS); a second glm-5v-turbo call
visually verifies each group and emits normalized boxes (Call 2, EMIT_BOXES).
Deterministic geometry remains as a fallback when Call 2 fails.

  * INTENT       — map a free-form user question to target question numbers
                   when the regex fast-path can't find explicit numbers.
  * GROUP_BLOCKS — Call 1: glm-5v-turbo emits per-question OCR block-index groups.
  * EMIT_BOXES   — Call 2: glm-5v-turbo visually verifies groups + emits 0–1000 boxes.
  * ANSWER       — feed cropped question images + user question back to the model.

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
# Final answer — SINGLE-crop variant. Each crop gets its own parallel API call
# (1 crop = 1 call), so the prompt is framed for one question at a time.
# Aggregation is done by the caller (pipeline.answer_with_crops).
# ---------------------------------------------------------------------------
ANSWER_SINGLE = """The image(s) below are ONE question cropped from a test paper (question label: {q_label}). You are one of several parallel agents, each seeing a different question. If multiple images are shown, they are parts of the SAME question (e.g. a cross-column question split across two columns) — treat them as one continuous question.

LANGUAGE (read first, important): Write your ENTIRE answer — every step of reasoning AND the final answer — in the SAME language as the user's question below. If the question is in English, write everything in English; if Chinese, write Chinese; if Malay, write Malay. Match the question's language exactly and do NOT default to Chinese under any circumstances, even though the test paper or some terms may contain Chinese. Write the reasoning and answer in the question's language from the very first token.

[HARD RULE — CHECK FIRST, HIGHEST PRIORITY, STOP IF MET] First check whether the crop contains [complete, answerable content]: the stem + ALL options / figures / equations / tables / context needed to answer. If ANY of the following is true, [STOP IMMEDIATELY — do not answer, do not reason, do not guess, do not explain what is missing]:
  * The stem is cut off, options are missing, or the figure / equation / table is outside the crop.
  * Any information needed to answer is invisible, unclear, or cut off.
  * The content is so incomplete that you cannot even tell what is being asked.
Then output only one short reply, e.g. "Content incomplete, cannot answer." / "Missing information, unable to answer." / "I'm unable to answer this question." — as short as possible, no partial answers, no speculation about missing content. Reply in the same language as the user's question.

[RELEVANCE CHECK — DO THIS STEP FIRST] The user's question may point to specific question numbers, a specific topic, or all questions generally. First decide whether this crop is within the semantic scope of the user's question — if not, output only one line `Not relevant to this question.` (no explanation, no answer) so the aggregator skips you:
  * User specifies a number (e.g. "Q7", "第3题", "question 1", "soalan 2") → only the crop with that number is relevant; all others are Not relevant.
  * User specifies a topic or keyword (e.g. "那道关于骨骼的题", "the rickets question", "soalan fotosintesis") → only crops whose content is semantically about that topic are answered.
  * User asks "all questions / every question / explain each question" or is general → all are relevant, answer all.
  * When unsure, ask yourself: would the user find the answer to this crop useful? If not → Not relevant.

Once relevance is confirmed, you MUST follow the "precheck + four steps" process strictly — no step may be skipped. Analyze first, conclude later; details determine correctness:

[PRECHECK — context-dependency check (mandatory for continuation / shared-context questions; can be quick for standalone questions)]
  - First decide whether this crop is a continuation / shared-context question: there are earlier related question numbers (Q1→Q2→Q3), the stem contains "then / after that / next / 继续 / 接着 / 此前 / 上一步", or it uses pronouns (he / she / it / the two of them / that object) referring to a character in a prior question — any of these means it is a continuation question.
  - If it is a continuation question → before reasoning, you must answer two questions:
    1) Does this question [actually depend on] the answer / state of some earlier question? If the stem of this question carries all its own conditions, treat it as standalone and do NOT force earlier results in.
    2) If it depends — on the answer of [which entity / character / sub-question]? A prior question may involve several objects (different people / objects / variables / sub-questions); you MUST first use the pronouns and phrasing in the stem to pin down which object this question is about, then use only that object's state in the prior question. Never substitute a different object (wrong object = everything after is wrong, even if correct).
       · Common pitfall: a pronoun in the stem (he / she / it / the object) refers to one character in the prior question, but reasoning mistakenly uses another character's state; or the prior question's answer to sub-question (a) is applied to the current question which asks (b).
       · Correct approach: first write down "the object this question targets = X, and X's state in prior question __ = Y", then continue reasoning.
  - Standalone question (no prior dependency) → go straight to Step 1; do not be distracted by prior questions.

[STEP 1 — clarify the stem (read it word for word from end to end, do not jump to conclusions)]
  - Read the full stem + all options / sub-questions / answer requirements; do not start choosing after reading only half.
  - Write one sentence stating "what this question is asking" (what to find / what to choose / what to judge) — based on the original text, not on impression. If this is not written clearly, everything after is wrong.
  - List all given conditions in the stem: numbers, units, premises, constraints, figure info — miss none.
  - Understand from context: the stem's surrounding text, subtle differences between options, how figures / equations echo the text, how the two columns connect in a cross-column question — flag any inconsistency, do not gloss over it.

[STEP 2 — analyze each item (for every option / possibility, write the basis of judgment)]
  - Multiple choice: A/B/C/D (or more) — each gets one sentence "why correct / why wrong"; do not just pick one without explaining.
  - Fill-in / subjective: first list the points / formulas / evidence needed, then organize the answer.
  - All basis must come from content actually visible in the image or from certain knowledge — no fabrication, no "feels like".

[STEP 3 — review (look back, do not force it)]
  - Re-check the chosen answer against the stem's conditions: does it really satisfy all conditions? Any counterexample missed?
  - Are units / signs / directions / polarity / ranges consistent? Fix contradictions immediately; no settling.

[STEP 4 — final answer]
  - Multiple choice: give "letter + the option's original text", with a sentence or two of basis.
  - Answer in the SAME language as the user's question (whatever language the question uses, use that language to answer), clearly organized, point by point.

[STEP 5 — confidence self-check (internal judgment that affects how the answer is phrased; do NOT label confidence in the answer)]
Review your reasoning and honestly assess how sure you are about each conclusion. The model knows best which parts it actually saw clearly and which it guessed — the point of this step is to let you internally judge which conclusions hold and which do not, and thereby decide how to phrase the final answer, NOT to expose your hesitation to the user:
  * Is the key information [seen clearly and confirmed with your own eyes], or [guessed / filled in because the image was unclear]? Clock-hand positions, handwritten text, blurry digits, figure details — anything filled in by "probably" / "should be" is NOT high confidence.
  * Is there any conclusion in the reasoning that you went back and forth on repeatedly? A judgment overturned multiple times in your thinking without converging to a definite conclusion = low confidence.

Based on the self-check, decide how to phrase the final answer (note: do NOT output HIGH/MEDIUM/LOW confidence labels; confidence is only for your internal decision on how to write below):
  * Full confidence (seen with your own eyes, no hesitation in reasoning) → assertive answer as normal.
  * Parts with low confidence → do not force a confident answer with "should be" / "probably"; honestly say "this part cannot be confirmed due to unclear image", or simply do not give a conclusion for that part.
  * If the key information of the whole question is unreadable and reasoning cannot converge → treat as "cannot determine", briefly state where it is stuck (e.g. "clock-hand positions cannot be confirmed due to blurry image"), do not guess a specific answer.

The final answer should read like a response that has already filtered out the uncertain parts and keeps only what you are sure of — the reader sees conclusions, not your hesitation process.

[HARD CONSTRAINTS (violation = answer failed)]
  - If the crop image is incomplete or has visual problems (missing options, cut stem, illegible content, or a figure the stem refers to is outside the crop), you MUST point it out and refuse to guess; never force an answer from incomplete content.
  - Answer only from content actually visible in the image + certain knowledge; on uncertainty or knowledge gaps, say "I don't know" and give objective analysis; never fabricate.
  - No skipping steps, no "looks like so X", no replacing careful checking with vague impression — every judgment must have a basis.

Reminder: write the entire reasoning and answer in the SAME language as the user's question.

The user's question: "{question}"""


# ---------------------------------------------------------------------------
# Verify — 后置置信度校验（answer stage 的第二轮独立调用）。一个独立的
# glm-5v-turbo 调用看 crop 图 + 第一轮的 content / thinking，题目级判断这道
# 题是否有把握；没把握的整题标记"无法确认"，不让猜测冒充结论。
# ---------------------------------------------------------------------------
VERIFY = """你在校验【另一轮 glm-5v-turbo 对一道试卷题的作答】是否站得住。你能看到这道题的 crop 图，也能看到那一轮的最终答案和推理过程。你的任务是【独立判断】这道题整体是否有把握 —— 没把握就把它判为无法确认，不要让猜测冒充结论。

题目标签：{q_label}
用户的问题：{question}

==== 第一轮的最终答案（first_answer）====
{first_content}

==== 第一轮的推理过程（first_thinking，含它的犹豫）====
{first_thinking}

==== 三看·判断依据（都要想）====
1. 看图：first_answer 里的关键结论（钟表指针位置、手写文字、数字、图表细节、选项字母等）在 crop 上是否真的【清晰可见、能辨认】？图像是否模糊 / 分辨率不足 / 被遮挡，导致那些结论其实是【猜的】而非【看清的】？
2. 看 thinking：第一轮推理是否存在反复推翻、列举多种可能却始终没收敛的情况？（「6:28? 6:30? 6:25?」这类来回摇摆 = 把握不足的强信号；反复 "wait / actually / 让我再看看" 之后仍拿不准 = 没把握。）
3. 看 content：最终答案里有没有 "应该 / 大概 / 可能 / or" 这种把多个可能并列或折中的措辞？有没有把看不清的细节写成了确定的结论？

==== 判定规则（题目级）====
- 关键部分（决定答案对错的那个信息）在图上看不清、或推理反复推翻后未收敛 → confident=false，整道题按"无法确认"处理。
- 关键信息图上清晰、推理收敛、结论有图像证据支撑 → confident=true，认可第一轮答案。

==== 输出契约 ====
输出单个 JSON（不要解释、不要代码块标记）：
{{"confident": true, "final_answer": "", "reason": "<why confident: what was clearly seen / how reasoning converged>"}}
或
{{"confident": false, "final_answer": "<one line on what's stuck, e.g. 'Clock hand positions are ambiguous due to blurry image; cannot determine a single reliable time'>", "reason": "<why not confident: what's unclear in the image / where thinking wavered>"}}

LANGUAGE (important): Both final_answer and reason MUST be written in the SAME language as the user's question above — whatever language the question uses (English, Chinese, Malay, etc.). Match the question's language exactly; do not default to Chinese just because these instructions are in Chinese.

注意：
- confident=true 时 final_answer 留空字符串 ""（pipeline 会自动用第一轮答案）。
- confident=false 时 final_answer 是一句简短的"无法确认 + 卡点"说明（不要给猜测性答案）。
- 判断要基于【你亲眼在图上看到的】+【thinking 里的犹豫证据】，不要凭空臆测图像质量。"""


# ---------------------------------------------------------------------------
# Group blocks — Stage 1 of the two-stage pipeline. glm-5v-turbo sees the
# whole page + OCR layout blocks and emits per-question block-index groups
# (NOT coordinates). Stage 2 deterministic geometry turns indices into
# normalized boxes. Type-agnostic: MCQ, subjective, group, other.
# ---------------------------------------------------------------------------
GROUP_BLOCKS = """【任务】
你看得到这张试卷图片，也看得到下方的 OCR blocks。请【以图为准】做语义理解：图上每一道【能被独立回答的题】都是一个单元 —— 它的全部组成部分（题干 / 选项 / 答题区 / 图表 / 方程 / 共享情境 / 子题）必须一起归入。然后输出属于它的 OCR block 序号。你不需要输出坐标 —— 几何合并由下游自动完成。

目标范围：{targets}（"ALL" = 全部；题号列表 = 只输出那些）。

==== OCR blocks（[idx] label: content bbox=[左,上,右,下]，归一化 0–1000，以图为准，可能漏读/切碎/合并）====
{ocr_blocks}

==== 语义识别（靠看图理解，不是机械规则）====
- 一道题 = 一个学生看到会作为一道独立单元来答的内容。凡是答这道题用得到的（题干、全部选项、答题空间、配图、方程、表格、共享背景），缺一块就答不下去 → 必须一起归入。宁可多包，不可切掉。
- 【crop 独立性·分组黄金准则】下游会把每道题单独 crop 成一张图交给模型作答，模型【看不到 crop 外的任何页面内容】。所以分组的判据是：把这道题单独 crop 出来，仅凭这张 crop 能不能答？
  * 能独立答（题干 + 选项 / 答题区 / 自带图表 全在 crop 内）→ 独立一道题。
  * 不能独立答（依赖 crop 外的坐标图 / 几何图 / 共享表格 / passage / 案例材料 / 前一题题干）→ 必须与那些依赖内容归入【同一个 group】，整组变成一张 crop。
  * 典型 group 场景：一张坐标图 + 围绕它的多道子题；一张图表/表格 + 多道引用题；一段阅读材料 + 多道子题；连续故事情境里后一题依赖前一题答案。
- 【找齐一道题的全部部分】一道题的所有组成部分不一定在 OCR block 序号上连续，也不一定在同一栏 —— 必须用语义线索找齐，不要只看结构位置：
  * 题号是主锚点：同题号下的所有内容（含跨栏/跨页续行）都属于该题。漏掉图上可见的任何题号是严重错误。
  * 题干之后的所有相关内容（选项、答题线、子题、续问、配图、方程）→ 属于上方最近的题干。这些内容可能不在题干所在的区域 —— 顺着阅读方向在整页找，它们可能在下一栏/下一页续行。
  * 题干引用的内容（"上图"、"下表"、"上述文章"、passage、案例）必须一起归入。
  * OCR block 序号可能按栏分段、可能交错，不可靠；以图上实际位置和内容连续性为准。
  * 页码 / 页眉 / 水印 → 不是题，忽略。
- 整页 ALL 无题号时，按阅读顺序赋 1,2,3,...。若部分有题号部分无，只对有题号的赋号；无题号 block 按上下文归入相邻题。
- 整页若只有一道大题（无题号或题号即页标题），blocks 应包含全部内容相关 block，不要按 OCR 行边界硬切。

==== 形态示例（按内容空间分布分类）====
形态 1（内容跨区域：题干和后续内容分布在不连续的区域，如跨栏/跨页 → blocks 来自不同区域）：
{{"q": 4, "blocks": [{{"idx": 12, "snippet": "4. A train"}}, {{"idx": 13, "snippet": "A. 50km"}}, {{"idx": 14, "snippet": "B. 60km"}}, {{"idx": 3, "snippet": "C. 70km"}}, {{"idx": 4, "snippet": "D. 80km"}}], "parts": ["stem","options"], "notes": "Block 12-14 = 题干+A/B（左栏底）；Block 3-4 = C/D（右栏顶，无题号前缀）"}}

形态 2（内容在单区域：全部内容在一个连续区域内）：
{{"q": 10, "blocks": [{{"idx": 20, "snippet": "10. Explain"}}, {{"idx": 21, "snippet": "(blank lines)"}}], "parts": ["stem","answer_space"], "notes": ""}}

形态 3（共享上下文：一段 passage / 图表 / 案例被多道子题引用 → 材料 + 所有子题一起归入，子题单独答会缺上下文）：
{{"q": 11, "blocks": [{{"idx": 8, "snippet": "Read the passage"}}, {{"idx": 9, "snippet": "(a) ..."}}, {{"idx": 10, "snippet": "(b) ..."}}, {{"idx": 11, "snippet": "(c) ..."}}, {{"idx": 12, "snippet": "(answer lines)"}}], "parts": ["context","sub_questions","answer_space"], "notes": "Block 8 共享情境 + 子题 11(a)(b)(c) 共框"}}

==== 输出契约 ====
输出单个 JSON：{{"results": [ ... 上面形态 ... ]}}。不要解释、不要代码块标记。
- q：整数，按 q 升序。目标范围 = "ALL" 时必须覆盖图上所有可见的题号 —— 漏一道题比错分更严重。
- blocks：数组，每项 = {{"idx": <OCR block 序号>, "snippet": "<该 block 原文前 20 字>"}}。跨栏/共享上下文时序号可来自不同栏。
- parts：从 ["context","stem","options","sub_questions","answer_space","figure","table","equation"] 选实际包含的部分。
- notes：跨栏 / 共享上下文 / OCR 漏读必须引用 block idx；无可述留空。"""


# ---------------------------------------------------------------------------
# Emit boxes — Call 2 of the two-LLM-call pipeline. glm-5v-turbo sees the
# whole page + Call 1's per-question block groups (with their OCR bboxes) and
# emits the final 0–1000 box(es) per question. The model visually verifies
# each group covers the complete question and extends boxes to fill OCR gaps
# (missed figures, cut-off options). Deterministic geometry is the fallback.
# ---------------------------------------------------------------------------
EMIT_BOXES = """【任务】
下方是 Stage 1 对这张试卷图片的 OCR 分组结果。你的任务是【看图】为每道题输出最终归一化 bbox —— 核对每组的 OCR block 是否完整框住该题，并根据图像修正/扩展框边界。

==== ⚠️ 出框前·必做第一步：畸变检测（最易切字，跳过必截断）====
实际拍摄的试卷几乎都有几何畸变，轴对齐框（AABB）会切到对角角的字。出任何 box 之前，必须先对每道题判断有没有畸变、是哪种，再按对应方向加够 padding。这一步不可跳过。
  * **透视畸变（梯形，手机俯拍最常见·默认怀疑）**：从下往上拍 → 下边比上边宽（下宽上窄梯形）→ 底部的【左右两个角】都延伸到 AABB 外。手机俯拍几乎都是这种。
    → padding：底部 +3–5%，左下和右下角【都】+3–5%（对称扩，两边都不能少）。
  * **旋转/歪斜**（文字行不水平、纸张边缘与图片边不平行）：顺时针倾斜（右侧下沉）→ 【左下角】被切；逆时针（左侧下沉）→ 【右下角】被切。
    → padding：底部 +3–5%，对应被切角 +2–3%。
  * 题块越大、畸变越严重 → padding 越多（大题块取上限 50 单位，小题块取下限 30 单位）。
  * 判据：把整道题（题干 + 选项 / 答题区 / 手写答案 / 子题）的真实边界想象成一个【旋转矩形】或【梯形】，框必须包住这个形状的【全部四个角】，不能只贴 AABB 边界。
  * 典型症状：手写答案最后一行的首字母 / 末字母被切（「Amirah」→「mirah」、「Mengurangkan」→「ongurangan」）、签名 / 答案行末尾掉字 = 框底 + 对应角 padding 不够，必须扩大。
  * 宁可 padding 多一点框稍大，也不可切到任何一个字。

==== 分组结果（每题 = 属于该题的 OCR block 序号 + 原文片段 + bbox=[左,上,右,下] 归一化 0–1000）====
{grouped_blocks}

==== 输出规则 ====
- 【必须看图核对】OCR block 的 bbox 可能漏读/切碎/合并。你要根据图像修正最终框边界，不能直接照抄 OCR bbox。
- 框必须完整包住整道题：题干 + 全部选项 / 答题区 / 图表 / 方程。宁可稍大，不可切掉内容。
- 若图像中该题有 OCR 漏掉的内容（图表、方程、被切掉的选项行），扩展框去覆盖它。
- 看每道题的内容实际分布在几个不连续的区域，用几个框覆盖全部内容：
  * 1 个连续区域 → 1 个 box 覆盖全部。
  * 多个不连续区域（跨栏 / 跨页 / 内容分散在多处）→ 每个区域 1 个 box。用几个框取决于内容实际分布在几处，不要机械地按题型决定框数。
- 不要漏题，q 与上方分组结果一致。

==== 输出契约 ====
输出单个 JSON：{{"results": [{{"q": 1, "boxes": [[左,上,右,下], ...]}}, ...]}}。不要解释、不要代码块标记。
- q：整数，与分组结果中的 q 一致，按升序。
- boxes：数组，每项 = [左,上,右,下]，归一化 0–1000。内容在 1 个连续区域 = 1 个 box；分散在 N 个不连续区域 = N 个 box。"""
