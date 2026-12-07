# Reproducible Phase 2 LoRA Fine-Tuning Script (Tagalog <-> Bato Bikol)
import inspect, math, os
import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

MODEL_NAME = "facebook/nllb-200-distilled-600M"
SRC_LANG = "tgl_Latn"
TGT_LANG = "bcl_Latn"
BIDIRECTIONAL = True
MAX_LENGTH = 128
EPOCHS = 20
LEARNING_RATE = 0.0003
BATCH_SIZE = 8
GRAD_ACCUM = 2
OUTPUT_DIR = "./nllb_bato_bikol_lora_adapter"

def main(train_csv="train.csv", val_csv="validation.csv"):
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    def build_ds(df):
        rows = []
        tokenizer.src_lang, tokenizer.tgt_lang = SRC_LANG, TGT_LANG
        s = tokenizer(df["source_tagalog"].astype(str).tolist(), max_length=MAX_LENGTH, truncation=True)
        t = tokenizer(text_target=df["target_bikol"].astype(str).tolist(), max_length=MAX_LENGTH, truncation=True)
        for i in range(len(df)):
            rows.append({"input_ids": s["input_ids"][i], "attention_mask": s["attention_mask"][i], "labels": t["input_ids"][i]})
        if BIDIRECTIONAL:
            tokenizer.src_lang, tokenizer.tgt_lang = TGT_LANG, SRC_LANG
            sr = tokenizer(df["target_bikol"].astype(str).tolist(), max_length=MAX_LENGTH, truncation=True)
            tr = tokenizer(text_target=df["source_tagalog"].astype(str).tolist(), max_length=MAX_LENGTH, truncation=True)
            for i in range(len(df)):
                rows.append({"input_ids": sr["input_ids"][i], "attention_mask": sr["attention_mask"][i], "labels": tr["input_ids"][i]})
        return Dataset.from_list(rows)

    train_ds = build_ds(train_df).shuffle(seed=42)
    val_ds = build_ds(val_df)

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=['q_proj', 'v_proj'],
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    steps_per_epoch = math.ceil(len(train_ds) / (BATCH_SIZE * GRAD_ACCUM))
    warmup_steps = max(1, int(steps_per_epoch * EPOCHS * 0.1))

    arg_sig = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    eval_kw = "eval_strategy" if "eval_strategy" in arg_sig else "evaluation_strategy"
    extra_kwargs = {eval_kw: "epoch"}
    if "save_safetensors" in arg_sig:
        extra_kwargs["save_safetensors"] = True

    args = Seq2SeqTrainingArguments(
        output_dir="./checkpoints",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        optim="adamw_torch",
        lr_scheduler_type="linear",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        max_grad_norm=1.0,
        fp16=torch.cuda.is_available(),
        logging_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=42,
        **extra_kwargs,
    )

    trainer_sig = inspect.signature(Seq2SeqTrainer.__init__).parameters
    tok_kw = "processing_class" if "processing_class" in trainer_sig else "tokenizer"
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, label_pad_token_id=-100),
        **{tok_kw: tokenizer},
    )
    trainer.train()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Saved LoRA adapter to:", OUTPUT_DIR)

if __name__ == "__main__":
    main()
