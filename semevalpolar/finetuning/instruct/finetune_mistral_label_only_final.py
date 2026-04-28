"""
Label-only SFT training for Mistral Nemo with Weighted Loss.

Trains Mistral Nemo with label-only format (no reasoning):
  Input:
  <text>

  Final Answer:
  <label>

Uses weighted loss to handle class imbalance (1.0 for class 0, 1.5 for class 1).

Usage:
    python finetune_mistral_label_only_final.py
"""

import json
import os
import re
import torch
from typing import Union, Any, Optional, Dict
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, TaskType


BASE_MODEL = "mistralai/Mistral-Nemo-Instruct-2407"
TRAIN_DATA = "/home/shashank/projects/polar-semeval/analysis/src/semevalpolar/finetuning/instruct/dataset_label_only.jsonl"
OUTPUT_DIR = "/home/shashank/projects/polar-semeval/analysis/predictions/instruct/mistral_nemo_label_only"


def extract_label(text: str):
    """Extract label from text."""
    m = re.search(r"Final Answer[^01]*([01])", text, re.DOTALL)
    if m:
        return int(m.group(1))
    return None


class LabelDataset(torch.utils.data.Dataset):
    """Dataset for label-only training with polar labels."""
    
    def __init__(self, jsonl_path: str, tokenizer, max_length: int = 256):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        
        with open(jsonl_path, 'r') as f:
            for line in f:
                data = json.loads(line.strip())
                label = extract_label(data["text"])
                if label is not None:
                    self.samples.append({
                        "text": data["text"],
                        "polar_label": label
                    })
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        text = sample["text"]
        polar_label = sample["polar_label"]
        
        # Tokenize
        enc = self.tokenizer(
            text=text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
        )
        
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": enc["input_ids"].copy(),  # Copy for labels
            "polar_label": polar_label,  # Keep as int, will be converted in collator
        }


class WeightedDataCollator:
    """Data collator that preserves polar_label for weighted loss."""
    
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.pad_token_id
    
    def __call__(self, batch):
        # Extract polar labels
        polar_labels = [item["polar_label"] for item in batch]
        
        # Get max length in batch
        max_len = max(len(item["input_ids"]) for item in batch)
        
        # Pad sequences
        input_ids = []
        attention_mask = []
        labels = []
        
        for item in batch:
            ids = item["input_ids"]
            mask = item["attention_mask"]
            label = item["labels"]
            
            # Pad to max_len
            padding_length = max_len - len(ids)
            
            # Pad input_ids
            padded_ids = ids + [self.pad_token_id] * padding_length
            input_ids.append(torch.tensor(padded_ids))
            
            # Pad attention_mask
            padded_mask = mask + [0] * padding_length
            attention_mask.append(torch.tensor(padded_mask))
            
            # Pad labels (use -100 for padding tokens)
            padded_labels = label + [-100] * padding_length
            labels.append(torch.tensor(padded_labels))
        
        return {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attention_mask),
            "labels": torch.stack(labels),
            "polar_label": torch.tensor(polar_labels, dtype=torch.long),
        }


class WeightedTrainer(Trainer):
    """Trainer with weighted cross-entropy loss for class imbalance."""
    
    def __init__(self, *, class_weights, **kwargs):
        super().__init__(**kwargs)
        self.class_weights = torch.tensor(class_weights, dtype=torch.float32)

    def compute_loss(
            self,
            model: nn.Module,
            inputs: Dict[str, Union[torch.Tensor, Any]],
            return_outputs: bool = False,
            num_items_in_batch: Optional[int] = None,
            **kwargs
    ):
        # Extract polar labels
        polar_labels = inputs.pop("polar_label")
        
        # Forward pass
        outputs = model(**inputs)
        logits = outputs.logits
        labels = inputs["labels"]

        # Shift for causal LM
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        # Compute token-level loss
        loss_fct = nn.CrossEntropyLoss(
            reduction="none",
            ignore_index=-100
        )

        token_loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        ).view(shift_labels.size())

        # Compute sample-level loss
        valid_tokens = (shift_labels != -100).float()
        sample_loss = (token_loss * valid_tokens).sum(dim=1) / (valid_tokens.sum(dim=1) + 1e-8)

        # Apply class weights
        if self.class_weights.device != sample_loss.device:
            self.class_weights = self.class_weights.to(sample_loss.device)

        batch_weights = self.class_weights[polar_labels]
        loss = (sample_loss * batch_weights).mean()

        return (loss, outputs) if return_outputs else loss


def main():
    print("=" * 70)
    print("MISTRAL NEMO LABEL-ONLY SFT TRAINING (Weighted Loss)")
    print("=" * 70)
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load model and tokenizer
    print(f"\nLoading model: {BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        trust_remote_code=True,
        use_fast=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    
    # Setup LoRA
    print("Setting up LoRA...")
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )
    model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()  # Required for gradient checkpointing
    model.print_trainable_parameters()
    
    # Load dataset
    print(f"\nLoading training data from {TRAIN_DATA}")
    print("Using max_length=256 (label-only format is much shorter than reasoning format)")
    dataset = LabelDataset(TRAIN_DATA, tokenizer, max_length=256)
    print(f"Loaded {len(dataset)} samples")
    
    # Count class distribution
    class_0 = sum(1 for s in dataset.samples if s["polar_label"] == 0)
    class_1 = sum(1 for s in dataset.samples if s["polar_label"] == 1)
    print(f"Class distribution: 0={class_0}, 1={class_1} (ratio {class_0/class_1:.2f}:1)")
    
    # Training arguments - optimized for speed and memory
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=1,  # Keep at 1 due to memory constraints
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=8,  # Effective batch = 8
        learning_rate=5e-5,
        save_strategy="epoch",
        save_total_limit=1,
        logging_steps=10,
        warmup_steps=100,
        gradient_checkpointing=True,  # Required for memory
        bf16=True,
        dataloader_pin_memory=True,
        remove_unused_columns=False,  # Important: keep polar_label
    )
    
    # Create trainer with weighted loss
    print("\nTraining configuration:")
    print("  - Batch size: 1, gradient accumulation: 8 (effective batch = 8)")
    print("  - Max length: 256 (reduced from 1024 - main speedup)")
    print("  - Gradient checkpointing: ON (for memory)")
    print("  - Weighted loss: [1.0, 1.5] (upweight positive class)")
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=WeightedDataCollator(tokenizer),
        class_weights=[1.0, 1.5],  # Upweight positive class
    )
    
    print("\n" + "=" * 70)
    print("STARTING TRAINING")
    print("=" * 70 + "\n")
    
    trainer.train()
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    
    # Save final model
    final_model_dir = os.path.join(OUTPUT_DIR, "final_model")
    os.makedirs(final_model_dir, exist_ok=True)
    
    print(f"\nSaving final model to {final_model_dir}")
    model.save_pretrained(final_model_dir)
    tokenizer.save_pretrained(final_model_dir)
    
    print("✓ Training complete!")
    print(f"✓ Model saved to {final_model_dir}")


if __name__ == "__main__":
    main()
