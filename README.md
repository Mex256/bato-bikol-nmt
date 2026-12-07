# Low-Resource Neural Machine Translation: Tagalog ↔ Southern Catanduanes (Bato) Bikol

A Parameter-Efficient Fine-Tuning (PEFT/LoRA) Neural Machine Translation (NMT) system built on Meta's `facebook/nllb-200-distilled-600M` targeting **Tagalog (`tgl_Latn`) ↔ Southern Catanduanes Bato Bikol (`bcl_South`)**, deployed via a FastAPI REST API (`main.py`) and Bootstrap 5 web application (`static/index.html`) with SQLite user-feedback logging (`feedback.db`).

**Team:** Dan Max Lenard T. Paramio · Jessica Dela Cruz · Lance David C. de Torres · Jeric B. Bas  
**Code Repository:** https://github.com/Mex256/bato-bikol-nmt  
**Fine-Tuned LoRA Adapter (9.02 MiB):** https://github.com/Mex256/bato-bikol-nmt/releases/tag/v1.0-lora-adapter  
**Colab Notebooks:** [Phase 1](https://colab.research.google.com/drive/12YTwu-XxSUIWMF3uYsqpuMpHGSNKkXZP?usp=sharing) · [Phase 2](https://colab.research.google.com/drive/1dP15AxBa43zf09_y8NuSrb_j9iQZO9gu?usp=sharing) · [Phase 4](https://colab.research.google.com/drive/1mkKGwtVa_hQAVV0yLkB1Ce21WXIAG6k5?usp=sharing)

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
  NLLB-200-distilled-600M + Merged LoRA Adapter (r=16, α=32)
                │
                ▼
[Translated Text + Confidence Score + Latency (ms)]
```

---

## 2. Phase 1 — Parallel Corpus & Baseline Vocabulary Analysis

* **Source Dataset:** `DATA_expanded.xlsx` (`1,673` raw rows across 17 everyday domain categories).
* **Cleaning & Normalization (Task 1.2):** Removed `148` blank/untranslated rows, `5` corrupted or source-identical rows, and `3` duplicate sources (`data/removed_rows_audit.csv`); normalized `194` Tagalog and `1,486` Bato Bikol rows.
* **Final Zero-Leakage Splits (70% / 15% / 15%):**
  * **Full Cleaned Corpus (`data/cleaned_corpus.csv` / `.json`):** `1,517` unique aligned pairs
  * **Train (`data/train.csv`):** `1,061` pairs (70.0%)
  * **Validation (`data/validation.csv`):** `228` pairs (15.0%)
  * **Held-Out Test (`data/test.csv`):** `228` pairs (15.0%, verified zero train–test overlap)
* **Baseline Vocabulary Statistics (Task 1.4):**
  * **Bato Bikol:** `11,873` tokens, `2,946` unique word types (`+8.03%` larger vocabulary), `24.81%` TTR, `7.83` avg words/sentence
  * **Tagalog:** `11,446` tokens, `2,727` unique word types, `23.82%` TTR, `7.55` avg words/sentence
  * **FLORES-200 Tagalog Divergence:** `73.42%` (`2,163 / 2,946`) of Bato Bikol word types do not appear in FLORES-200 Tagalog (`26.58%` shared, Jaccard `6.66%`; internal Tagalog overlap `47.35%`, Jaccard `32.61%`).

---

## 3. Phase 2 — Bidirectional LoRA Fine-Tuning

* **Base Model:** `facebook/nllb-200-distilled-600M` (frozen base weights; `bcl_South` mapped internally to `bcl_Latn`)
* **LoRA Setup:** `r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05`, target modules `q_proj`, `v_proj` (`2,359,296` trainable parameters = `0.38%` of `617.4M`)
* **Training:** `20` bidirectional epochs (`2,122` train / `456` validation examples), `AdamW`, `lr = 3e-4`, linear decay with `266` warmup steps, effective batch size `16`, FP16 on Google Colab Tesla T4 GPU (`15.23` minutes)
* **Convergence:** Training loss `9.2557 → 2.5566`; best validation loss **`1.5111` at Epoch 19** (checkpoint kept)
* **Export & Merge Speedup:** `9.02 MiB` (`9.46 MB`) `adapter_model.safetensors` hosted at [Release v1.0-lora-adapter](https://github.com/Mex256/bato-bikol-nmt/releases/tag/v1.0-lora-adapter); merging via `merge_and_unload()` reduced T4 FP16 Greedy latency by `45.9%` (`381.78 ms → 206.67 ms`).

---

## 4. Setup & Running Locally (Phase 3)

```bash
git clone https://github.com/Mex256/bato-bikol-nmt.git
cd bato-bikol-nmt
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

1. Download and extract `nllb_bato_bikol_lora_adapter/` from [Release v1.0-lora-adapter](https://github.com/Mex256/bato-bikol-nmt/releases/tag/v1.0-lora-adapter) into the repository root folder alongside `main.py`.
2. Start the FastAPI server:
   ```bash
   uvicorn main:app --host 127.0.0.1 --port 8000 --reload
   ```
3. Open **Web UI** at `http://127.0.0.1:8000` or **Swagger Docs** at `http://127.0.0.1:8000/docs`.

### REST API Endpoints (`main.py`)
* `GET /api/v1/health` — Readiness check
* `POST /api/v1/translate` — Returns `status`, `translated_text`, `confidence_score`, `inference_latency_ms`
* `POST /api/v1/feedback` & `GET /api/v1/feedback` — Logs and retrieves user-flagged edge cases in SQLite (`feedback.db`, `13` edge cases logged)

---

## 5. Phase 4 — Empirical Evaluation & Human-Verified Error Analysis (`n = 228` Held-Out Test Set)

### Benchmark Comparison Matrix (SacreBLEU, Paired Bootstrap `p < 0.001`)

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

* **95% Bootstrap CIs (Tagalog → Bato Bikol, Beam=4):** BLEU `[+38.69, +46.75]`, chrF++ `[+55.02, +60.62]`, TER `[−70.01, −63.66]` (`p < 0.001`).

### Latency Analysis (NVIDIA T4 GPU, FP16, `< 300 ms` Target)

| Token Length Bucket | Samples | Avg Output Tokens | Greedy Avg (ms) | Greedy P95 (ms) | Greedy ms/Token | Beam=4 Avg (ms) | Target (< 300 ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Short (1–8 tokens) | 23 | 9.2 | 124.70 | 161.77 | 13.57 | 141.14 | **PASS** |
| Medium (9–14 tokens) | 109 | 14.5 | 193.03 | 255.93 | 13.28 | 225.18 | **PASS** |
| Long (15+ tokens) | 96 | 18.3 | 240.75 | 318.04 | 13.16 | 280.13 | **PASS** |
| **Overall Test Set** | **228** | **15.6** | **206.23** | **284.73** | **13.26** | **239.84** | **PASS** |

* `96.9%` (`221/228`) of single-sentence Greedy requests complete under `300 ms`.

### Human-Verified Linguistic Error Analysis (`n = 45` Lowest-Scoring Test Cases)

| Human-Verified Category | Count (`n = 45`) | % of All 45 | % of Actual Errors (`n = 37`) |
| :--- | :---: | :---: | :---: |
| **Untranslated Tokens (OOV)** | 33 | 73.33% | 89.19% |
| **Morphological / Prefix Errors** | 2 | 4.44% | 5.41% |
| **Word Order / Syntactic Discrepancies** | 2 | 4.44% | 5.41% |
| *Acceptable Paraphrase / Synonym (Not an Error)* | *8* | *17.78%* | *—* |
| **Total Audited** | **45** | **100.00%** | **100.00%** |
