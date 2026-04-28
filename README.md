# Polar-SemEval DPO: Detecting Political Polarization via Direct Preference Optimization

## Overview

This repository contains code for training and evaluating models for political polarization detection using **Supervised Fine-Tuning (SFT)** and **Direct Preference Optimization (DPO)** on the [SemEval-2026 Polar Shared Task](https://semeval.github.io/SemEval2026/tasks/task12-polar).

**Key Results:**
- Best Model: Mistral Nemo (12B) with DPO
- Macro F1: 0.816
- Accuracy: 0.826

## Installation

### Requirements
- Python 3.12+
- GPU with 24GB+ VRAM (for training)
- ~50 MB disk space

### Setup

```bash
# Clone repository
git clone https://github.com/yourusername/polar-semeval-dpo.git
cd polar-semeval-dpo

# Create virtual environment
python3.12 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Train SFT (Supervised Fine-Tuning)

```bash
python -m semevalpolar.pipelines.sft_pipeline \
    --base-model mistralai/Mistral-Nemo-Instruct-2407 \
    --train-csv data-public/train/eng.csv \
    --output-dir predictions/sft_model
```

### 2. Train DPO (Direct Preference Optimization)

```bash
python -m semevalpolar.pipelines.dpo_pipeline \
    --base-model mistralai/Mistral-Nemo-Instruct-2407 \
    --sft-adapter predictions/sft_model \
    --preference-data src/semevalpolar/finetuning/rlhf/preference_pairs_precision_317.json \
    --output-dir predictions/dpo_model
```

### 3. Evaluate

```bash
python -m semevalpolar.finetuning.rlhf.evaluate_checkpoint \
    --base-model mistralai/Mistral-Nemo-Instruct-2407 \
    --adapter predictions/dpo_model \
    --csv data-public/test/eng.csv \
    --output results.json
```

## Project Structure

### `src/semevalpolar/`

| Module | Purpose |
|--------|---------|
| **llm/** | Baseline LLM inference (zero-shot, few-shot) |
| **finetuning/instruct/** | SFT training for instruction-following |
| **finetuning/rlhf/** | DPO training for preference alignment |
| **evaluation/** | Metrics and evaluation utilities |
| **ensemble/** | Multi-model ensemble voting |
| **pipelines/** | End-to-end training orchestration |
| **utils.py** | Shared utilities (tokenization, data loading) |

### Key Files

```
src/semevalpolar/finetuning/instruct/
├── finetune_sft.py              # Main SFT training script
├── eval_sft.py                  # SFT model evaluation
└── dataset_utils.py             # Data loading & preprocessing

src/semevalpolar/finetuning/rlhf/
├── dpo_train.py                 # Main DPO training script
├── evaluate_checkpoint.py       # Model evaluation
├── generate_preference_pairs.py # Create preference data
└── dataset_utils.py             # RLHF data utilities

src/semevalpolar/pipelines/
├── sft_pipeline.py              # End-to-end SFT training
└── dpo_pipeline.py              # End-to-end DPO training
```

## Data

### SemEval-Polar 2026 Dataset

Located in `data-public/`:

```
data-public/
├── train/eng.csv       # 3,222 training samples
├── test/eng.csv        # 1,452 test samples
└── dev/eng.csv         # 160 dev samples
```

**Format:** CSV with columns:
- `text`: Input text
- `polarization`: Binary label (0=not polarized, 1=polarized)

### Preference Pairs

For DPO training, we use preference pairs generated from SFT model errors:

```
src/semevalpolar/finetuning/rlhf/
└── preference_pairs_precision_317.json   # 317 preference pairs
```

## Base Model

This project uses **Mistral Nemo Instruct 2407** as the base model:

- **Hugging Face:** [mistralai/Mistral-Nemo-Instruct-2407](https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407)
- **Architecture:** 12B parameters
- **Context Length:** 128K tokens
- **License:** Apache 2.0

Download via:
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "mistralai/Mistral-Nemo-Instruct-2407"
model = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)
```

## Usage Examples

### Load Pre-trained Model

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base_model_name = "mistralai/Mistral-Nemo-Instruct-2407"
adapter_path = "predictions/dpo_model"

tokenizer = AutoTokenizer.from_pretrained(base_model_name)
base_model = AutoModelForCausalLM.from_pretrained(base_model_name, device_map="auto")
model = PeftModel.from_pretrained(base_model, adapter_path)
```

### Run Inference

```python
text = "Your sample text here"
prompt = f"Input:\n{text}\n\nReasoning:\n"

inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=256)
response = tokenizer.decode(outputs[0])
```

## Results

### Main Results (Test Set)

| Model | Type | Macro F1 | Accuracy | Precision | Recall |
|-------|------|----------|----------|-----------|--------|
| Mistral Nemo SFT | SFT | 0.8097 | 0.8182 | 0.7194 | 0.8274 |
| Mistral Nemo DPO (317 pairs) | DPO | **0.8162** | 0.8258 | 0.7373 | 0.8161 |

### Details

See the paper for:
- Full experimental results
- Ablation studies
- Error analysis
- Comparison with baselines

## Citation

If you use this code, please cite the paper:

```bibtex
@inproceedings{...,
  title={Detecting Political Polarization via Direct Preference Optimization},
  author={...},
  booktitle={SemEval-2026},
  year={2026}
}
```

## License

MIT License - See LICENSE file for details.

## Contact

[Contact information]