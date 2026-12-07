# bato-bikol-nmt
## Low-Resource Neural Machine Translation: Tagalog ↔ Southern Catanduanes (Bato) Bikol

A Parameter-Efficient Fine-Tuning (PEFT/LoRA) Neural Machine Translation (NMT) system built on Meta's `facebook/nllb-200-distilled-600M` targeting **Tagalog (`tgl_Latn`) ↔ Southern Catanduanes Bato Bikol (`bcl_South`)**, deployed via a FastAPI REST API and Bootstrap 5 web application with SQLite user-feedback logging.

**Author(s):** `[FILL IN: Your Full Name(s)]`  
**LoRA Adapter Weights:** `[FILL IN: Hugging Face Hub or GitHub Release URL]`

![Phase 4 Evaluation Dashboard](results/phase4_evaluation_dashboard.png)

---

## 1. System Pipeline

```text
[Input Text (Tagalog / Bato Bikol)]
                │
                ▼
  Bootstrap 5 Side-by-Side Web UI (static/index.html)
                │  POST /api/v1/translate
                ▼
   FastAPI Middleware (main.py) ──► SQLite Feedback Log (feedback.db)
                │
                ▼
  NLLB-200-distilled-600M + Merged LoRA Adapter
                │
                ▼
[Translated Text + Confidence Score + Latency (ms)]
```

---

## 2. Phase 1 — Cleaned Parallel Corpus

* **Language Pair:** Tagalog (`tgl_Latn`) ↔ Southern Catanduanes Bato Bikol (`bcl_South`, routed internally via `bcl_Latn`).
* **Sourcing:** `[FILL IN: e.g., Curated daily expressions and native Bato Bikol translations across 16 everyday domains]`.
* **Cleaning & Normalization:** Removed HTML/control characters, standardized Unicode, punctuation, and spoken Bato Bikol spelling, and removed duplicates (logged in `data/removed_rows_audit.csv`).
* **Zero-Leakage Splits (70% / 15% / 15%):**
  * **Full Corpus (`data/cleaned_corpus.csv` / `.json`):** `[FILL IN: total pairs]` pairs across 16 domains
  * **Train (`data/train.csv`):** `[FILL IN: train count]` pairs
  * **Validation (`data/validation.csv`):** `[FILL IN: val count]` pairs
  * **Held-Out Test (`data/test.csv`):** `228` pairs (`0` source overlap with train/validation)
* **Baseline Vocabulary Analysis:** `[FILL IN: Distinct word types, TTR, and FLORES-200 overlap from data/phase1_flores200_analysis.json]`.

---

## 3. Phase 2 — LoRA Fine-Tuning

* **Base Model:** `facebook/nllb-200-distilled-600M` (base weights frozen)
* **LoRA Configuration:** `r = [FILL IN]`, `lora_alpha = [FILL IN]`, `dropout = 0.05`, target modules `[FILL IN: e.g., q_proj, v_proj]`
* **Optimization:** `AdamW`, learning rate `3e-4`, linear decay with warmup, `[FILL IN: epochs]` epochs on Google Colab NVIDIA T4 GPU (best validation loss `[FILL IN]` at epoch `[FILL IN]`)
* **Hosted Adapter Weights:** Download `nllb_bato_bikol_lora_adapter/` from `[FILL IN: Hugging Face Hub / GitHub Release URL]`.

---

## 4. Setup & Running the Web App Locally

1. **Clone the repository and create a virtual environment (Python 3.10+):**
   ```bash
   git clone [FILL IN: YOUR_GITHUB_REPO_URL]
   cd bato-bikol-nmt
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Add the LoRA adapter weights:**
   Download `nllb_bato_bikol_lora_adapter/` from `[FILL IN: Hugging Face Hub / GitHub Release URL]` and place the extracted folder in the repository root alongside `main.py`.
3. **Start the FastAPI server:**
   ```bash
   uvicorn main:app --host 127.0.0.1 --port 8000 --reload
   ```
4. **Open in your browser:**
   * **Web Translation UI:** `http://127.0.0.1:8000`
   * **Interactive API Docs (Swagger):** `http://127.0.0.1:8000/docs`

### REST API Example (`POST /api/v1/translate`)

**Request:**
```json
{
  "source_text": "Anong araw ngayon.",
  "source_lang": "tgl_Latn",
  "target_lang": "bcl_South"
}
```

**Response (`200 OK`):**
```json
{
  "status": "success",
  "translated_text": "Anong aldaw ngunyan.",
  "confidence_score": 0.92,
  "inference_latency_ms": 148
}
```

Users can also flag mistranslations via **"Report Inaccurate Translation"**, saving corrections to `feedback.db` (`13` edge cases logged during Phase 3 verification for future retraining).

---

## 5. Phase 4 — Empirical Evaluation & Error Analysis

Evaluated on the `228` untouched held-out test sentences across 16 domains using `sacrebleu` (`BLEU`, `chrF++` with `word_order=2`, and `TER`).

### Benchmark Comparison Matrix

| Model | Direction | Decoding | BLEU (↑) | chrF++ (↑) | TER (↓) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Zero-Shot Baseline (NLLB-200-600M) | Tagalog → Bato Bikol | Beam=4 | 0.33 | 7.04 | 103.77 |
| **Fine-Tuned LoRA Model** | **Tagalog → Bato Bikol** | **Beam=4** | **42.94** | **64.82** | **36.90** |
| *Improvement (LoRA − Zero-Shot)* | *Tagalog → Bato Bikol* | *Beam=4* | *+42.61* | *+57.78* | *−66.87* |
| Zero-Shot Baseline (API Greedy) | Tagalog → Bato Bikol | Greedy=1 | 0.37 | 7.85 | 103.27 |
| Fine-Tuned LoRA (API Greedy) | Tagalog → Bato Bikol | Greedy=1 | 40.73 | 63.38 | 39.18 |
| Zero-Shot Baseline (Reverse) | Bato Bikol → Tagalog | Beam=4 | 12.07 | 40.40 | 87.31 |
| **Fine-Tuned LoRA (Reverse)** | **Bato Bikol → Tagalog** | **Beam=4** | **46.62** | **65.82** | **35.01** |
| *Improvement Reverse (LoRA − ZS)* | *Bato Bikol → Tagalog* | *Beam=4* | *+34.55* | *+25.42* | *−52.30* |

### Latency Analysis (NVIDIA T4 GPU, FP16, `< 300 ms` Target)

| Token Length Bucket | Samples | Avg Output Tokens | Greedy Avg (ms) | Greedy P95 (ms) | Greedy ms/Token | Beam=4 Avg (ms) | Target (< 300 ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Short (1–8 tokens) | 23 | 9.2 | 124.70 | 161.77 | 13.57 | 141.14 | **PASS** |
| Medium (9–14 tokens) | 109 | 14.5 | 193.03 | 255.93 | 13.28 | 225.18 | **PASS** |
| Long (15+
