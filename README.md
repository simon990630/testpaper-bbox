# Testpaper BBox Q&A — hardcoded workflow + demo site

A code implementation of the `testpaper-bbox-objective` skill, wrapped in a web
demo. The entire engine is **glm-5v-turbo**. When a user asks a question about
an uploaded test paper, the backend **first crops the relevant objective
questions, then answers using those crops**.

## What's inside

```
workflow/
├── workflow/               # the hardcoded pipeline (no agent in the loop)
│   ├── glm_client.py       # glm-5v-turbo API wrapper (thinking ON)
│   ├── prompts.py          # the skill's prompts, ported verbatim as templates
│   ├── parsing.py          # lenient JSON extraction from model output
│   ├── crop.py             # crop normalized (0–1000) boxes -> PNG files
│   └── pipeline.py         # intent → classify → OCR → route+generate → answer
├── server/
│   ├── app.py              # FastAPI backend (upload + ask)
│   └── static/index.html   # single-page frontend (chat + crop gallery)
├── requirements.txt
└── run.sh
```

## The pipeline (mirrors the skill exactly)

1. **Parse intent** — regex fast-path pulls question numbers from text like
   `分析第 1、4、9 题`; falls back to a model call, or enumerates the whole
   paper for `整张卷子 / all`.
2. **Step 1 — Classify** (1 batched call, `--no-thinking`): `single` vs
   `cross-column` per question.
3. **Step 2 — OCR ground truth** (1 batched call, thinking ON): text facts
   only (stem first/last line, options A–D, line below). Cross-checked against
   Step 1; Step 2 wins on disagreement.
4. **Step 3 — Generate boxes** (one call per question, **fired in parallel**):
   routed to the single-box or cross-column prompt, anchored to Step 2 facts.
5. **Crop** each box to a PNG (2× upscale for clarity).
6. **Answer** — the cropped question images + the user's question go back to
   glm-5v-turbo for the final answer.

## Run it

```bash
cd workflow
./run.sh                      # installs deps, serves http://127.0.0.1:8000
# or:
python3 -m pip install -r requirements.txt
python3 -m uvicorn server.app:app --reload
```

Open <http://127.0.0.1:8000>, upload a paper (samples in `../testpaper_data/`),
and ask e.g. `分析第 1、4、9 题` or `第 3 题的答案是什么`. Cropped images
render inline — click to **preview** (lightbox) or **download**.

## API

| Method | Path          | Body                              | Returns |
|--------|---------------|-----------------------------------|---------|
| POST   | `/api/upload` | multipart `image`                 | `{session_id, image_url, size}` |
| POST   | `/api/ask`    | form `session_id`, `question`     | `{answer, crops[], targets, notes, log}` |
| GET    | `/uploads/*`  | —                                 | uploaded paper image |
| GET    | `/crops/*`    | —                                 | cropped question images |

## Use the pipeline directly (no server)

```python
from workflow import run_bbox_pipeline, answer_with_crops
from workflow.crop import crop_boxes

res = run_bbox_pipeline("paper.png", "分析第 1、4、9 题", log=print)
for q in res.questions:
    print(q.q, q.type, q.boxes)
    crop_boxes("paper.png", q.boxes, "out", f"q{q.q}")
```

## API key

Reuses `ZHIPU_API_KEY` from the `glm-vision` skill's `.env` (auto-discovered),
or set it in the environment / a `.env` next to `workflow/`. A project fallback
key is baked in as a last resort.
