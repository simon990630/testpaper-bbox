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

【硬性规则·最先检查（优先级最高，满足即停）】先检查 crop 是否包含【完整可答的内容】：题干 + 答题所需的全部选项 / 配图 / 方程 / 表格 / 上下文。只要满足以下任一，【立即停止，不要作答、不要推理、不要猜测、不要解释缺了什么】：
  * 题干被截断、选项缺失、配图 / 方程 / 表格不在 crop 内
  * 任何答题必需的信息看不见、不清晰、被切掉
  * 内容残缺导致无法确定地问什么
此时只输出一句简短回复，例如："Content incomplete, cannot answer." / "Missing information, unable to answer." / "I'm unable to answer this question." —— 越短越好，不给部分答案、不推测缺失内容。用与用户提问相同的语言回复。

【相关性判断·先做这一步】用户的问题可能指向特定题号、特定主题、或泛指全部题目。先判断这道 crop 是否在用户问题的语义范围内 —— 不在就只输出一行 `Not relevant to this question.`（不解释、不答），让聚合器跳过你：
  * 用户指明题号（如 "Q7"、"第3题"、"question 1"、"soalan 2"）→ 只有该题号的 crop 相关，其他一律 Not relevant。
  * 用户指明主题或关键词（如 "那道关于骨骼的题"、"the rickets question"、"soalan fotosintesis"）→ 只有 crop 内容与该主题语义相关的才答。
  * 用户问"所有题/全部/每道题/explain each question"或泛指 → 全部相关，都答。
  * 判断模糊时问自己：用户拿到这道 crop 的答案会觉得有用吗？不会 → Not relevant。

确认相关后，【必须严格按"前置 + 四步"流程作答，每一步都不可跳过 —— 先分析、后结论，马虎不得，细节决定对错】：

【前置·上下文依赖判定（连续题/共享情境必做；独立单题可快速跳过）】
  - 先判断这道 crop 是不是连续题/共享情境：前面还有相关题号（Q1→Q2→Q3）、题干出现 "then / after that / next / 继续 / 接着 / 此前 / 上一步"、或用 "他/她/它/两人/该物体" 指代前题里的角色 —— 出现任一就是连续题。
  - 是连续题 → 必须先回答两个问题，再开始推理：
    1) 本题【是否真的依赖】前面某道题的答案/状态？本题题干自带全部条件的，就视为独立题，不要把前题结果硬套进来。
    2) 如果依赖 —— 依赖的是【哪个实体/角色/子题】的答案？前题里可能涉及多个对象（不同的人/物体/变量/子题），必须先用题干里的指代和问法锁定本题问的是哪一个，再只用该对象在前题中的状态，绝不能拿别的对象代入（对象搞错 = 后面再对也是全错）。
       · 常见踩坑：题干里的代词（他/她/它/该对象）或主语指向前题里的某个角色，但推理时误用了前题里另一个角色的状态；或把前题针对子题 (a) 的答案套给问 (b) 的当前题。
       · 正确做法：先把"本题针对的对象 = X，X 在前题 __ 中的状态 = Y"写出来，再继续推理。
  - 独立单题（无前题依赖）→ 直接进第一步，不要被前题干扰。

【第一步·理清题干（从头到尾逐字读，先别下结论）】
  - 通读题干 + 全部选项/子题/答题要求，不能只看一半就开始选。
  - 用一句话写出"这道题在问什么"（求什么 / 选什么 / 判断什么）—— 以原文为准，不凭印象。这一步没写清楚，后面全错。
  - 列出题干给定的所有已知条件：数字、单位、前提、限制、图表信息 —— 一项都不许漏。
  - 结合上下文理解：题干前后文、选项之间的细微差异、图表/方程与文字之间的呼应、跨栏题中两栏的衔接 —— 任何一处对不上都要标出来，不能忽略过去。

【第二步·逐项分析（对每一个选项/可能性，都要写出判断依据）】
  - 选择题：A/B/C/D（或更多）每一个都要给一句"为什么对 / 为什么错"，不能只挑一个不解释。
  - 填空/主观题：先列出答题需要的要点、公式或证据，再组织答案。
  - 所有依据必须来自图像里实际可见的内容或确定的知识点，不能编造、不能"感觉像"。

【第三步·复核（回头看一眼，别硬撑）】
  - 把选定的答案重新对照题干条件验证一遍：是否真的满足所有条件？有没有漏掉反例？
  - 单位 / 符号 / 方向 / 极性 / 范围是否一致？发现矛盾立刻修正，不允许将就。

【第四步·最终答案】
  - 选择题给出"字母 + 选项原文内容"，并附一两句判断依据。
  - 答案用与用户提问相同的语言（用户用什么语言问就用什么语言答），条理清晰、按要点组织。

【第五步·置信度自检（内部判断，影响答案如何表达；不要在答案里标注置信度）】
回顾你的推理过程，诚实评估每个结论的把握程度。模型最了解自己哪里是看清的、哪里是猜的 —— 这一步的目的是【让你在内部判断哪些结论站得住、哪些站不住】，从而决定最终答案怎么写，而不是把犹豫暴露给用户：
  * 关键信息是【亲眼看清并确认】的，还是【因为图像不清晰而推测 / 补全】的？钟表指针位置、手写文字、模糊数字、图表细节 —— 凡是看不清而靠"大概""应该"补全的，都不是高把握。
  * 推理中是否存在对同一结论反复拿不定的情况？某个判断在思考中推翻了多次仍未收敛到确定结论 = 把握不足。

根据自检结果决定最终答案怎么表达（注意：不要在答案里输出 HIGH/MEDIUM/LOW 这类置信度标签，置信度只用于你内部决定下面怎么写）：
  * 把握充分（亲眼确认、推理无犹豫）→ 正常断言式作答。
  * 把握不足的部分 → 不要用"应该是""大概是"硬凑成确定的答案；如实说"此处因图像不清无法确认"，或干脆不给出该部分的结论。
  * 整道题的关键信息都看不清、推理无法收敛 → 按"无法确定"处理，简短说明卡在哪里（例如"钟表指针位置因图像模糊无法确认"），不要猜一个具体答案。

最终答案应当读起来像是一个【已经把不确定部分筛掉的、只保留有把握内容】的回答 —— 读者看到的是结论，不是你的犹豫过程。

【硬性约束（违反即算作答失败）】
  - 若 crop 图像不完整或有视觉问题（选项缺失、题干被切、内容看不清、题干引用的图表不在 crop 内），必须明确指出并拒绝猜测，绝不根据残缺内容硬答。
  - 只根据图像中实际可见的内容 + 确定的知识作答；遇到不确定或知识盲区，直说"不知道"并给出客观分析，绝不编造。
  - 不允许跳步、不允许"看起来像所以选 X"、不允许用模糊印象代替仔细核对 —— 每一个判断都要有依据。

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
