"""
End-to-end pipeline:
1. Train DPO on SFT Rejudged Sonnet error pairs
2. Evaluate each checkpoint on dev set
3. Select best checkpoint
4. Evaluate best checkpoint on test set

Usage:
  python -m src.semevalpolar.finetuning.rlhf.run_dpo_with_dev_eval \
    --preference-data src/semevalpolar/finetuning/rlhf/sonnet_error_pairs/preference_pairs_sonnet_errors.json \
    --dpo-beta 0.3 \
    --dpo-epochs 2
"""

import argparse
import json
import os
import glob
import gc
import re
import shutil
from typing import Optional

import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
from sklearn.metrics import f1_score, confusion_matrix

from semevalpolar.finetuning.rlhf.dpo_train import (
    DPOTrainingConfig,
    load_preference_dataset,
    load_model_and_tokenizer,
    setup_dpo_trainer,
)
from semevalpolar.utils import get_project_root


BASE_MODEL = "mistralai/Mistral-Nemo-Instruct-2407"
DEV_CSV = os.path.join(get_project_root(), "data-public", "dev", "eng.csv")
TEST_CSV = os.path.join(get_project_root(), "data-public", "test", "eng.csv")
SFT_ADAPTER = os.path.join(
    get_project_root(),
    "predictions",
    "instruct",
    "mistral_nemo_2407_sft_rejudged_sonnet",
    "final_model",
)

FINAL_ANSWER_RE = re.compile(r"Final\s+Answer[^01]*?([01])", re.IGNORECASE | re.DOTALL)


def extract_label(text: str) -> Optional[int]:
    m = FINAL_ANSWER_RE.search(text)
    if m:
        return int(m.group(1))
    m = re.search(r"\b([01])\b\s*$", text.strip())
    if m:
        return int(m.group(1))
    return None


def evaluate_on_dataset(adapter_path, csv_path, max_new_tokens=256):
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL, use_fast=True, fix_mistral_regex=True, trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.bos_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.chat_template = None

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    current_emb = model.get_input_embeddings().weight.shape[0]
    if len(tokenizer) != current_emb:
        model.resize_token_embeddings(len(tokenizer))

    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    model.to("cuda")
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.eos_token_id = tokenizer.eos_token_id

    df = pd.read_csv(csv_path)
    texts = df["text"].tolist()
    true_labels = df["polarization"].astype(int).tolist()

    predictions = []
    none_count = 0
    for text in tqdm(texts, desc=f"Eval {os.path.basename(csv_path)}"):
        prompt = f"Input:\n{text}\n\nReasoning:\n"
        enc = tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            outputs = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        input_length = enc["input_ids"].shape[1]
        generated = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
        label = extract_label(generated)
        if label is None:
            none_count += 1
            label = 0
        predictions.append(label)

    f1_macro = f1_score(true_labels, predictions, average="macro", zero_division=0)
    cm = confusion_matrix(true_labels, predictions)
    tn, fp, fn, tp = cm.ravel()

    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    return {
        "macro_f1": float(f1_macro),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "none_count": none_count,
    }


def train_dpo(config: DPOTrainingConfig):
    print(f"\n{'='*60}")
    print("Training DPO")
    print(f"{'='*60}")

    train_dataset = load_preference_dataset(config)
    model, tokenizer = load_model_and_tokenizer(config)
    trainer = setup_dpo_trainer(model, None, tokenizer, train_dataset, config)

    print(f"\nTraining on {len(train_dataset)} pairs for {config.num_train_epochs} epochs")
    trainer.train()

    print("\nSaving final model...")
    os.makedirs(config.output_dir, exist_ok=True)

    adapter_config_path = os.path.join(config.output_dir, "adapter_config.json")
    if not os.path.exists(adapter_config_path):
        checkpoint_dirs = sorted(
            glob.glob(os.path.join(config.output_dir, "checkpoint-*")),
            key=lambda x: int(x.split("-")[-1]) if x.split("-")[-1].isdigit() else 0,
            reverse=True,
        )
        if checkpoint_dirs:
            latest = checkpoint_dirs[0]
            print(f"Copying checkpoint: {latest}")
            for item in os.listdir(latest):
                src = os.path.join(latest, item)
                dst = os.path.join(config.output_dir, item)
                if os.path.isdir(src):
                    if os.path.exists(dst):
                        shutil.rmtree(dst)
                    shutil.copytree(src, dst)
                else:
                    shutil.copy2(src, dst)
        else:
            model.save_pretrained(config.output_dir)
            tokenizer.save_pretrained(config.output_dir)

    config_dict = {
        "base_model_name": config.base_model_name,
        "sft_adapter_path": config.sft_adapter_path,
        "beta": config.beta,
        "learning_rate": config.learning_rate,
        "num_train_epochs": config.num_train_epochs,
        "preference_data_path": config.preference_data_path,
    }
    with open(os.path.join(config.output_dir, "dpo_config.json"), "w") as f:
        json.dump(config_dict, f, indent=2)

    return config.output_dir


def find_all_checkpoints(output_dir):
    checkpoints = []
    if os.path.isdir(output_dir):
        for d in os.listdir(output_dir):
            if d.startswith("checkpoint-"):
                full_path = os.path.join(output_dir, d)
                if os.path.exists(os.path.join(full_path, "adapter_config.json")):
                    checkpoints.append(full_path)
        checkpoints.sort(key=lambda x: int(x.split("-")[-1]))
    return checkpoints


def evaluate_checkpoints_on_dev(checkpoints, dev_csv):
    print(f"\n{'='*60}")
    print(f"Evaluating {len(checkpoints)} checkpoints on dev set")
    print(f"{'='*60}")

    results = {}
    for ckpt in checkpoints:
        ckpt_name = os.path.basename(ckpt)
        print(f"\nEvaluating {ckpt_name}...")
        try:
            metrics = evaluate_on_dataset(ckpt, dev_csv)
            results[ckpt_name] = metrics
            print(f"  {ckpt_name}: Macro F1={metrics['macro_f1']:.4f} "
                  f"TN={metrics['tn']} FP={metrics['fp']} FN={metrics['fn']} TP={metrics['tp']}")
        except Exception as e:
            print(f"  {ckpt_name}: FAILED - {e}")
            results[ckpt_name] = {"macro_f1": -1.0, "error": str(e)}

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preference-data", required=True)
    parser.add_argument("--dpo-beta", type=float, default=0.3)
    parser.add_argument("--dpo-epochs", type=int, default=2)
    parser.add_argument("--dpo-lr", type=float, default=5e-6)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    output_dir = args.output_dir or os.path.join(
        get_project_root(),
        "predictions",
        "dpo-pipeline",
        f"dpo_sonnet_errors_beta{args.dpo_beta}_ep{args.dpo_epochs}",
    )

    config = DPOTrainingConfig(
        base_model_name=BASE_MODEL,
        sft_adapter_path=SFT_ADAPTER,
        preference_data_path=args.preference_data,
        output_dir=output_dir,
        beta=args.dpo_beta,
        learning_rate=args.dpo_lr,
        num_train_epochs=args.dpo_epochs,
        save_steps=50,
        save_total_limit=10,
    )

    train_dpo(config)

    checkpoints = find_all_checkpoints(output_dir)
    if not checkpoints:
        checkpoints = [output_dir]

    print(f"\nFound {len(checkpoints)} checkpoint(s): {[os.path.basename(c) for c in checkpoints]}")

    dev_results = evaluate_checkpoints_on_dev(checkpoints, DEV_CSV)

    dev_results_path = os.path.join(output_dir, "dev_evaluation.json")
    with open(dev_results_path, "w") as f:
        json.dump(dev_results, f, indent=2)
    print(f"\nDev results saved to {dev_results_path}")

    best_ckpt_name = max(dev_results, key=lambda k: dev_results[k].get("macro_f1", -1))
    best_ckpt = os.path.join(output_dir, best_ckpt_name) if best_ckpt_name != "adapter_config.json" else output_dir

    if not os.path.exists(os.path.join(best_ckpt, "adapter_config.json")):
        best_ckpt = output_dir

    print(f"\n{'='*60}")
    print(f"Best checkpoint: {best_ckpt_name} (dev Macro F1: {dev_results[best_ckpt_name]['macro_f1']:.4f})")
    print(f"{'='*60}")

    print(f"\nEvaluating best checkpoint on TEST set...")
    test_metrics = evaluate_on_dataset(best_ckpt, TEST_CSV)

    print(f"\n{'='*60}")
    print("FINAL TEST RESULTS")
    print(f"{'='*60}")
    print(f"Best checkpoint: {best_ckpt_name}")
    print(f"Dev Macro F1:    {dev_results[best_ckpt_name]['macro_f1']:.4f}")
    print(f"Test Macro F1:   {test_metrics['macro_f1']:.4f}")
    print(f"TN={test_metrics['tn']} FP={test_metrics['fp']} FN={test_metrics['fn']} TP={test_metrics['tp']}")
    print(f"SFT Baseline:    0.8097 Macro F1")

    final_results = {
        "best_checkpoint": best_ckpt_name,
        "dev_metrics": dev_results[best_ckpt_name],
        "test_metrics": test_metrics,
        "all_dev_results": dev_results,
    }
    final_path = os.path.join(output_dir, "final_results.json")
    with open(final_path, "w") as f:
        json.dump(final_results, f, indent=2)
    print(f"\nFinal results saved to {final_path}")


if __name__ == "__main__":
    main()
