"""
Evaluate a model checkpoint on a given CSV dataset (dev or test).
Outputs metrics and saves detailed predictions.

Speedups vs original:
  - Batched generation (BATCH_SIZE examples per forward pass)
  - device_map="auto" (no redundant .to("cuda") copy)
  - torch.compile (optional, ~10-20% further gain on repeated runs)
  - padding_side="left" for correct batched decoder-only generation

Usage:
    python evaluate.py \
        --base-model mistralai/Mistral-Nemo-Instruct-2407 \
        --adapter predictions/instruct/mistral_nemo_rejudged_sonnet/final_model \
        --csv data-public/test/eng.csv \
        --output predictions/eval/results.json
"""

import argparse
import gc
import json
import os
import re
from typing import Optional

import pandas as pd
import torch
from peft import PeftModel
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Config ───────────────────────────────────────────────────────────────────────
BATCH_SIZE     = 16      # Reduce to 4 if OOM on longer sequences
USE_COMPILE    = False  # Set True for repeated large-scale evals (first batch slower)

FINAL_ANSWER_RE = re.compile(r"Final\s+Answer[^01]*?([01])", re.IGNORECASE | re.DOTALL)


# ── Label extraction ─────────────────────────────────────────────────────────────
def extract_label(text: str) -> Optional[int]:
    m = FINAL_ANSWER_RE.search(text)
    if m:
        return int(m.group(1))
    m = re.search(r"\b([01])\b\s*$", text.strip())
    if m:
        return int(m.group(1))
    return None


# ── Model loading ────────────────────────────────────────────────────────────────
def load_model(base_model: str, adapter_path: str):
    print(f"Loading tokenizer: {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(
        base_model,
        use_fast=True,
        fix_mistral_regex=True,
        trust_remote_code=True,
    )
    tokenizer.pad_token  = tokenizer.eos_token
    tokenizer.bos_token  = tokenizer.eos_token
    # Left-padding for correct batched decoder-only generation
    tokenizer.padding_side = "left"

    print(f"Loading base model: {base_model}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",          # No redundant .to("cuda") needed
        trust_remote_code=True,
    )

    current_emb = model.get_input_embeddings().weight.shape[0]
    if len(tokenizer) != current_emb:
        print(f"Resizing embeddings {current_emb} -> {len(tokenizer)}")
        model.resize_token_embeddings(len(tokenizer))

    print(f"Loading adapter: {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.eos_token_id = tokenizer.eos_token_id

    if USE_COMPILE:
        print("Compiling model (first batch will be slow)...")
        model = torch.compile(model)

    return model, tokenizer


# ── Batched generation ───────────────────────────────────────────────────────────
def run_inference(
    model,
    tokenizer,
    texts: list[str],
    max_new_tokens: int,
) -> tuple[list[int], list[str], int]:
    predictions = []
    raw_outputs = []
    none_count  = 0

    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Generating"):
        batch_texts = texts[i : i + BATCH_SIZE]
        prompts = [f"Input:\n{t}\n\nReasoning:\n" for t in batch_texts]

        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        # Decode only newly generated tokens for each item in batch
        input_length = enc["input_ids"].shape[1]
        for output in outputs:
            generated = tokenizer.decode(
                output[input_length:], skip_special_tokens=True
            )
            label = extract_label(generated)
            if label is None:
                none_count += 1
                label = 0
            predictions.append(label)
            raw_outputs.append(generated)

    return predictions, raw_outputs, none_count


# ── Metrics ──────────────────────────────────────────────────────────────────────
def compute_metrics(true_labels: list[int], predictions: list[int]) -> dict:
    cm = confusion_matrix(true_labels, predictions)
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy":  float(accuracy_score(true_labels, predictions)),
        "precision": float(precision_score(true_labels, predictions, zero_division=0)),
        "recall":    float(recall_score(true_labels, predictions, zero_division=0)),
        "f1":        float(f1_score(true_labels, predictions, zero_division=0)),
        "macro_f1":  float(f1_score(true_labels, predictions, average="macro", zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


# ── Main evaluate ────────────────────────────────────────────────────────────────
def evaluate(
    base_model: str,
    adapter_path: str,
    csv_path: str,
    output_path: Optional[str] = None,
    max_new_tokens: int = 256,
) -> dict:
    model, tokenizer = load_model(base_model, adapter_path)

    df = pd.read_csv(csv_path)
    texts       = df["text"].tolist()
    true_labels = df["polarization"].astype(int).tolist()

    predictions, raw_outputs, none_count = run_inference(
        model, tokenizer, texts, max_new_tokens
    )

    metrics = compute_metrics(true_labels, predictions)
    metrics["none_count"] = none_count
    metrics["total"]      = len(true_labels)

    report = classification_report(true_labels, predictions, zero_division=0)

    print(f"\n{'='*60}")
    print(f"Results for {adapter_path}")
    print(f"{'='*60}")
    print(f"Macro F1:   {metrics['macro_f1']:.4f}")
    print(f"Accuracy:   {metrics['accuracy']:.4f}")
    print(f"Precision:  {metrics['precision']:.4f}")
    print(f"Recall:     {metrics['recall']:.4f}")
    print(f"TN={metrics['tn']} FP={metrics['fp']} FN={metrics['fn']} TP={metrics['tp']}")
    print(f"None preds: {none_count}")
    print(report)

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        out_data = {"metrics": metrics}
        for i, (text, pred, gold, gen) in enumerate(
            zip(texts, predictions, true_labels, raw_outputs)
        ):
            out_data[f"sample_{i}"] = {
                "text":      text[:200],
                "pred":      pred,
                "gold":      gold,
                "generated": gen[:500],
            }
        with open(output_path, "w") as f:
            json.dump(out_data, f, indent=2)
        print(f"Saved results to {output_path}")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return metrics


# ── Entry point ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a LoRA adapter on a CSV dataset")
    parser.add_argument("--base-model",      required=True,           help="HuggingFace model name or path")
    parser.add_argument("--adapter",         required=True,           help="Path to LoRA adapter directory")
    parser.add_argument("--csv",             required=True,           help="CSV file with 'text' and 'polarization' columns")
    parser.add_argument("--output",          default=None,            help="Path to save JSON results")
    parser.add_argument("--max-new-tokens",  type=int, default=768,   help="Max tokens to generate per sample")
    parser.add_argument("--batch-size",      type=int, default=BATCH_SIZE, help="Inference batch size")
    parser.add_argument("--compile",         action="store_true",     help="Enable torch.compile")
    args = parser.parse_args()

    # Allow CLI overrides of module-level config
    BATCH_SIZE  = args.batch_size
    USE_COMPILE = args.compile

    evaluate(args.base_model, args.adapter, args.csv, args.output, args.max_new_tokens)