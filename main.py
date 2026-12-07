import math
import os
import sqlite3
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from peft import PeftModel
from pydantic import BaseModel, Field
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# ==============================================================================
# Configuration
# ==============================================================================
BASE_MODEL_NAME = os.getenv("BASE_MODEL_NAME", "facebook/nllb-200-distilled-600M")
ADAPTER_DIR = os.getenv("ADAPTER_DIR", "./nllb_bato_bikol_lora_adapter")
DB_PATH = os.getenv("FEEDBACK_DB_PATH", "./feedback.db")
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "128"))
NUM_BEAMS = int(os.getenv("NUM_BEAMS", "1"))  # 1 = greedy decoding (<300 ms GPU target)

# Map project dialect codes to NLLB-200 language tokens
LANG_CODE_MAP = {
    "bcl_South": "bcl_Latn",  # Bato Bikol (Southern Catanduanes Bikol)
    "bcl_Latn": "bcl_Latn",   # Central Bikol
    "tgl_Latn": "tgl_Latn",   # Tagalog
    "eng_Latn": "eng_Latn",   # English (supported natively by NLLB-200)
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
state = {"model": None, "tokenizer": None}


# ==============================================================================
# SQLite Database Setup (Task 3.2 Feedback Logging)
# ==============================================================================
def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS translation_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source_lang TEXT NOT NULL,
                target_lang TEXT NOT NULL,
                source_text TEXT NOT NULL,
                translated_text TEXT NOT NULL,
                suggested_translation TEXT,
                issue_note TEXT,
                confidence_score REAL,
                inference_latency_ms INTEGER
            )
            """
        )
        conn.commit()


# ==============================================================================
# Model Loader & Inference
# ==============================================================================
def load_nmt_pipeline() -> None:
    if not os.path.isdir(ADAPTER_DIR):
        raise FileNotFoundError(
            f"LoRA adapter folder not found at '{ADAPTER_DIR}'. "
            "Extract nllb_bato_bikol_lora_adapter/ from your Phase 2 ZIP into this directory."
        )

    print(f"Loading tokenizer & base model ({BASE_MODEL_NAME}) on {DEVICE}...")
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
    load_dtype = torch.float16 if DEVICE == "cuda" else torch.float32
    try:
        base_model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL_NAME, dtype=load_dtype)
    except TypeError:
        base_model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL_NAME, torch_dtype=load_dtype)

    print(f"Attaching and merging LoRA adapter from {ADAPTER_DIR}...")
    peft_model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    merged_model = peft_model.merge_and_unload()
    merged_model.to(DEVICE)
    merged_model.eval()

    state["tokenizer"] = tokenizer
    state["model"] = merged_model

    # Warmup inference so the first API request is fast
    _ = run_translation("Magandang umaga.", "tgl_Latn", "bcl_South")
    print(f"NMT pipeline ready on {DEVICE} (FP16={DEVICE == 'cuda'}, beams={NUM_BEAMS}).")


def run_translation(source_text: str, source_lang: str, target_lang: str) -> tuple[str, float, int]:
    model = state["model"]
    tokenizer = state["tokenizer"]
    if model is None or tokenizer is None:
        raise RuntimeError("Model pipeline is not loaded.")

    nllb_src = LANG_CODE_MAP[source_lang]
    nllb_tgt = LANG_CODE_MAP[target_lang]

    tokenizer.src_lang = nllb_src
    inputs = tokenizer(
        source_text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
    ).to(DEVICE)
    forced_bos_token_id = tokenizer.convert_tokens_to_ids(nllb_tgt)

    if DEVICE == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_token_id,
            max_new_tokens=MAX_LENGTH,
            num_beams=NUM_BEAMS,
            return_dict_in_generate=True,
            output_scores=True,
        )

    if DEVICE == "cuda":
        torch.cuda.synchronize()
    latency_ms = int(round((time.perf_counter() - start_time) * 1000))

    translated_text = tokenizer.decode(outputs.sequences[0], skip_special_tokens=True).strip()

    # Geometric mean of chosen token probabilities as confidence score (0.00 - 1.00)
    step_probs = []
    for step_logits in outputs.scores:
        probs = torch.softmax(step_logits[0].float(), dim=-1)
        step_probs.append(max(probs.max().item(), 1e-9))

    if step_probs:
        confidence_score = round(math.exp(sum(math.log(p) for p in step_probs) / len(step_probs)), 4)
    else:
        confidence_score = 0.0

    return translated_text, confidence_score, latency_ms


# ==============================================================================
# FastAPI App Lifecycle & Schemas
# ==============================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    load_nmt_pipeline()
    yield


app = FastAPI(
    title="Bato Bikol Low-Resource NMT API",
    description="FastAPI middleware wrapping NLLB-200 + LoRA for Tagalog <-> Bato Bikol translation.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).parent / "static"
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class TranslateRequest(BaseModel):
    source_text: str = Field(..., min_length=1, max_length=1000)
    source_lang: str = Field(..., examples=["tgl_Latn", "bcl_South"])
    target_lang: str = Field(..., examples=["bcl_South", "tgl_Latn"])


class TranslateResponse(BaseModel):
    status: str
    translated_text: str
    confidence_score: float
    inference_latency_ms: int


class FeedbackRequest(BaseModel):
    source_lang: str
    target_lang: str
    source_text: str = Field(..., min_length=1)
    translated_text: str = Field(..., min_length=1)
    suggested_translation: Optional[str] = ""
    issue_note: Optional[str] = ""
    confidence_score: Optional[float] = None
    inference_latency_ms: Optional[int] = None


# ==============================================================================
# API Routes
# ==============================================================================
@app.get("/", include_in_schema=False)
def serve_frontend():
    index_file = STATIC_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="static/index.html not found.")
    return FileResponse(str(index_file))


@app.get("/api/v1/health")
def health_check():
    return {
        "status": "ok",
        "device": DEVICE,
        "base_model": BASE_MODEL_NAME,
        "adapter_dir": ADAPTER_DIR,
        "supported_languages": list(LANG_CODE_MAP.keys()),
    }


@app.post("/api/v1/translate", response_model=TranslateResponse)
def translate_endpoint(payload: TranslateRequest):
    text = payload.source_text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="source_text cannot be blank.")
    if payload.source_lang not in LANG_CODE_MAP:
        raise HTTPException(status_code=400, detail=f"Unsupported source_lang: {payload.source_lang}")
    if payload.target_lang not in LANG_CODE_MAP:
        raise HTTPException(status_code=400, detail=f"Unsupported target_lang: {payload.target_lang}")
    if payload.source_lang == payload.target_lang:
        return TranslateResponse(
            status="success",
            translated_text=text,
            confidence_score=1.0,
            inference_latency_ms=0,
        )

    translated_text, confidence_score, latency_ms = run_translation(
        source_text=text,
        source_lang=payload.source_lang,
        target_lang=payload.target_lang,
    )
    return TranslateResponse(
        status="success",
        translated_text=translated_text,
        confidence_score=confidence_score,
        inference_latency_ms=latency_ms,
    )


@app.post("/api/v1/feedback")
def log_feedback(payload: FeedbackRequest):
    created_at = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            """
            INSERT INTO translation_feedback (
                created_at, source_lang, target_lang, source_text,
                translated_text, suggested_translation, issue_note,
                confidence_score, inference_latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                payload.source_lang,
                payload.target_lang,
                payload.source_text.strip(),
                payload.translated_text.strip(),
                (payload.suggested_translation or "").strip(),
                (payload.issue_note or "").strip(),
                payload.confidence_score,
                payload.inference_latency_ms,
            ),
        )
        conn.commit()
        feedback_id = cursor.lastrowid

    return {
        "status": "success",
        "feedback_id": feedback_id,
        "message": "Feedback logged to SQLite for future retraining.",
    }


@app.get("/api/v1/feedback")
def list_feedback(limit: int = 20):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM translation_feedback ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return {"status": "success", "count": len(rows), "records": [dict(r) for r in rows]}