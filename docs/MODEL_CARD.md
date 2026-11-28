# Model Card — CareAuth PEFT LoRA Prior-Auth Triage Transformer

## 1. Overview
- **Task**: 6-class clinical prior-authorization determination & denial root-cause classification (`MEDICAL_NECESSITY_MET`, `STEP_THERAPY_REQUIRED`, `DIAGNOSTIC_MISSING`, `EXPERIMENTAL_EXCLUDED`, `PRIOR_AUTH_EXPIRED`, `OUT_OF_NETWORK_EXCEPTION`).
- **Base Encoder**: `sentence-transformers/all-MiniLM-L6-v2` (`BertForSequenceClassification`, 6 labels).
- **Adapter Configuration**: PEFT LoRA (`r=8`, `lora_alpha=16`, `lora_dropout=0.1`, target modules `["query", "value"]`).
- **Parameter Efficiency**: **`76,038`** trainable parameters out of **`22,791,564`** total (**`0.3336%`**).

## 2. Dataset & Zero-Leakage Partitioning
Generated via `data/generate_clinical_dataset.py` with disjoint framing templates, split-disjoint context modifiers, and `verify_zero_leakage()` checks:
- **Train**: `1,140` records (`190` per class)
- **Validation**: `240` records (`40` per class)
- **Holdout Test**: `300` records (`50` per class, 50% with masked policy ID tags)
- **Cross-Split Normalized Overlap**: `0` (`train-val=0`, `train-test=0`, `val-test=0`)

## 3. Observed Holdout Test Benchmark (`artifacts/lora_metrics.json`)
Trained for `8` epochs in `77.4s` on `mps`:

| Metric | Zero-Shot Base Head | Fine-Tuned PEFT LoRA | Uplift |
| :--- | :---: | :---: | :---: |
| **Holdout Accuracy** | `0.1767` (`17.67%`) | **`0.9867` (`98.67%`)** | **`+0.8100`** |
| **Holdout Macro-F1** | `0.1144` (`11.44%`) | **`0.9867` (`98.67%`)** | **`+0.8723`** |

### Per-Class Holdout Test Performance
| Class | Precision | Recall | F1 | Support |
| :--- | :---: | :---: | :---: | :---: |
| `MEDICAL_NECESSITY_MET` | `1.0000` | `1.0000` | `1.0000` | `50` |
| `STEP_THERAPY_REQUIRED` | `0.9434` | `1.0000` | `0.9709` | `50` |
| `DIAGNOSTIC_MISSING` | `0.9804` | `1.0000` | `0.9901` | `50` |
| `EXPERIMENTAL_EXCLUDED` | `1.0000` | `0.9400` | `0.9691` | `50` |
| `PRIOR_AUTH_EXPIRED` | `1.0000` | `0.9800` | `0.9899` | `50` |
| `OUT_OF_NETWORK_EXCEPTION` | `1.0000` | `1.0000` | `1.0000` | `50` |
