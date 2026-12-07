# Reproducible Phase 4 Evaluation Script (Zero-Shot vs. Fine-Tuned LoRA on test.csv)
import json
import pandas as pd
import sacrebleu
import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_NAME = "facebook/nllb-200-distilled-600M"
ADAPTER_DIR = "./nllb_bato_bikol_lora_adapter"
SRC_LANG = "tgl_Latn"
TGT_LANG = "bcl_Latn"
MAX_NEW_TOKENS = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

def translate_batch(model, tokenizer, texts, src_lang, tgt_lang, batch_size=16, num_beams=4):
    preds = []
    tokenizer.src_lang = src_lang
    bos_id = tokenizer.convert_tokens_to_ids(tgt_lang)
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i:i+batch_size], return_tensors='pt', padding=True, truncation=True, max_length=MAX_NEW_TOKENS).to(DEVICE)
        with torch.inference_mode():
            out = model.generate(**enc, forced_bos_token_id=bos_id, max_new_tokens=MAX_NEW_TOKENS, num_beams=num_beams)
        preds.extend(tokenizer.batch_decode(out, skip_special_tokens=True))
    return [p.strip() for p in preds]

def score_all(hyps, refs):
    return {
        "BLEU": round(float(sacrebleu.corpus_bleu(hyps, [refs]).score), 2),
        "chrF++": round(float(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score), 2),
        "TER": round(float(sacrebleu.corpus_ter(hyps, [refs]).score), 2),
    }

def main(test_csv="test.csv"):
    df = pd.read_csv(test_csv).dropna(subset=["source_tagalog", "target_bikol"])
    src = df["source_tagalog"].astype(str).tolist()
    ref = df["target_bikol"].astype(str).tolist()

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    try:
        base = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, dtype=DTYPE).to(DEVICE).eval()
    except TypeError:
        base = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, torch_dtype=DTYPE).to(DEVICE).eval()
    zs_preds = translate_batch(base, tok, src, SRC_LANG, TGT_LANG, num_beams=4)
    zs_scores = score_all(zs_preds, ref)

    lora = PeftModel.from_pretrained(base, ADAPTER_DIR).merge_and_unload().to(DEVICE).eval()
    lo_preds = translate_batch(lora, tok, src, SRC_LANG, TGT_LANG, num_beams=4)
    lo_scores = score_all(lo_preds, ref)

    report = {"zero_shot": zs_scores, "fine_tuned_lora": lo_scores}
    print(json.dumps(report, indent=2))
    with open("phase4_eval_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

if __name__ == "__main__":
    main()
