"""PEFT LoRA fine-tuning pipeline and inference service for clinical prior-auth triage."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.ml.dataset import (
    ID_TO_LABEL,
    LABEL_RECOMMENDATIONS,
    LABEL_TO_ID,
    LABELS,
    build_clinical_dataset,
    save_dataset_jsonl,
)
from app.schemas import ClassifyResponse, ClassProbability


class PriorAuthTorchDataset(Dataset):
    """Tokenized PyTorch dataset for sequence classification."""

    def __init__(self, texts: list[str], label_ids: list[int], tokenizer, max_length: int = 160) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(label_ids, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def _load_or_generate_splits(data_dir: Path) -> tuple[dict[str, list[dict]], dict]:
    """Load split JSONL files if present; otherwise generate zero-leakage splits."""
    train_p = data_dir / "clinical_prior_auth_train.jsonl"
    val_p = data_dir / "clinical_prior_auth_val.jsonl"
    test_p = data_dir / "clinical_prior_auth_test.jsonl"
    manifest_p = data_dir / "dataset_manifest.json"
    if train_p.exists() and val_p.exists() and test_p.exists() and manifest_p.exists():
        splits: dict[str, list[dict]] = {}
        for split, path in (("train", train_p), ("val", val_p), ("test", test_p)):
            splits[split] = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        return splits, manifest

    manifest = save_dataset_jsonl(data_dir, seed=42)
    splits = {}
    for split in ("train", "val", "test"):
        p = data_dir / f"clinical_prior_auth_{split}.jsonl"
        splits[split] = [
            json.loads(line)
            for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    return splits, manifest


def _evaluate_model(model, loader: DataLoader, device: torch.device) -> tuple[float, float, list[int], list[int]]:
    model.eval()
    preds: list[int] = []
    targets: list[int] = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].cpu().numpy().tolist()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            batch_preds = outputs.logits.argmax(dim=-1).cpu().numpy().tolist()
            preds.extend(batch_preds)
            targets.extend(labels)
    acc = float(accuracy_score(targets, preds))
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    return acc, macro_f1, preds, targets


def _load_hf_tokenizer_and_model(base_model: str):
    """Load tokenizer and sequence classification model, preferring local HF cache."""
    local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
    for try_local in ([True] if local_only else [True, False]):
        try:
            try:
                tok = AutoTokenizer.from_pretrained(base_model, local_files_only=try_local)
            except ValueError:
                tok = AutoTokenizer.from_pretrained(base_model, use_fast=False, local_files_only=try_local)
            mdl = AutoModelForSequenceClassification.from_pretrained(
                base_model,
                num_labels=len(LABELS),
                id2label=ID_TO_LABEL,
                label2id=LABEL_TO_ID,
                local_files_only=try_local,
            )
            return tok, mdl
        except Exception:
            if try_local and not local_only:
                continue
            raise
    raise RuntimeError(f"Unable to load base model {base_model}")


def train_peft_lora(
    data_dir: Path,
    artifacts_dir: Path,
    base_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    lora_rank: int = 8,
) -> dict:
    """Fine-tune HuggingFace encoder with PEFT LoRA and benchmark zero-shot vs fine-tuned."""
    torch.manual_seed(42)
    np.random.seed(42)

    splits, manifest = _load_or_generate_splits(data_dir)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    tokenizer, base_clf = _load_hf_tokenizer_and_model(base_model)
    train_ds = PriorAuthTorchDataset(
        [r["text"] for r in splits["train"]],
        [r["label_id"] for r in splits["train"]],
        tokenizer,
    )
    val_ds = PriorAuthTorchDataset(
        [r["text"] for r in splits["val"]],
        [r["label_id"] for r in splits["val"]],
        tokenizer,
    )
    test_ds = PriorAuthTorchDataset(
        [r["text"] for r in splits["test"]],
        [r["label_id"] for r in splits["test"]],
        tokenizer,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    # Zero-shot baseline before LoRA fine-tuning
    base_clf.to(device)
    zs_acc, zs_f1, _, _ = _evaluate_model(base_clf, test_loader, device)

    # Attach PEFT LoRA adapters onto attention query/value projections + classification head
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_rank,
        lora_alpha=lora_rank * 2,
        lora_dropout=0.1,
        target_modules=["query", "value"],
    )
    peft_model = get_peft_model(base_clf, lora_cfg)
    peft_model.to(device)

    total_params = sum(p.numel() for p in peft_model.parameters())
    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    trainable_pct = round((trainable_params / total_params) * 100.0, 4)

    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )

    history: list[dict[str, float]] = []
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        peft_model.train()
        running_loss = 0.0
        steps = 0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = peft_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            steps += 1

        val_acc, val_f1, _, _ = _evaluate_model(peft_model, val_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(running_loss / max(steps, 1), 4),
                "val_accuracy": round(val_acc, 4),
                "val_macro_f1": round(val_f1, 4),
            }
        )

    train_seconds = round(time.perf_counter() - t_start, 2)
    ft_acc, ft_f1, preds, targets = _evaluate_model(peft_model, test_loader, device)

    prec, rec, f1_arr, support = precision_recall_fscore_support(
        targets, preds, labels=list(range(len(LABELS))), zero_division=0
    )
    per_class = {
        LABELS[i]: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1_arr[i]), 4),
            "support": int(support[i]),
        }
        for i in range(len(LABELS))
    }
    cm = confusion_matrix(targets, preds, labels=list(range(len(LABELS)))).tolist()

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = artifacts_dir / "lora_adapter"
    peft_model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    metrics = {
        "base_model": base_model,
        "device": str(device),
        "lora_config": {
            "r": lora_rank,
            "lora_alpha": lora_rank * 2,
            "lora_dropout": 0.1,
            "target_modules": ["query", "value"],
        },
        "total_parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "trainable_pct": trainable_pct,
        "dataset_splits": manifest["leakage_check"],
        "epochs": epochs,
        "training_seconds": train_seconds,
        "zero_shot_holdout": {
            "accuracy": round(zs_acc, 4),
            "macro_f1": round(zs_f1, 4),
        },
        "fine_tuned_holdout": {
            "accuracy": round(ft_acc, 4),
            "macro_f1": round(ft_f1, 4),
        },
        "accuracy_gain": round(ft_acc - zs_acc, 4),
        "per_class_metrics": per_class,
        "confusion_matrix": cm,
        "labels": LABELS,
        "epoch_history": history,
    }
    (artifacts_dir / "lora_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


class PriorAuthClassifier:
    """Loads saved PEFT LoRA adapter for inference, with TF-IDF fallback in lightweight test mode."""

    def __init__(self, base_model: str, adapter_dir: Path, lightweight_fallback: bool = False) -> None:
        self.base_model = base_model
        self.adapter_dir = adapter_dir
        self._tokenizer = None
        self._model = None
        self._fallback_vec = None
        self._fallback_clf = None
        self.model_source = "uninitialized"

        if not lightweight_fallback and (adapter_dir / "adapter_config.json").exists():
            try:
                self._load_lora_adapter()
                return
            except Exception:
                pass
        self._init_lightweight_fallback()

    def _load_lora_adapter(self) -> None:
        self._tokenizer = AutoTokenizer.from_pretrained(str(self.adapter_dir), local_files_only=True)
        base_clf = AutoModelForSequenceClassification.from_pretrained(
            self.base_model,
            num_labels=len(LABELS),
            id2label=ID_TO_LABEL,
            label2id=LABEL_TO_ID,
            local_files_only=True,
        )
        self._model = PeftModel.from_pretrained(base_clf, str(self.adapter_dir))
        self._model.eval()
        self.model_source = f"peft-lora:{self.base_model}"

    def _init_lightweight_fallback(self) -> None:
        ds = build_clinical_dataset(seed=42, train_per_class=40, val_per_class=6, test_per_class=6)
        texts = [r["text"] for r in ds["train"]]
        labels = [r["label_id"] for r in ds["train"]]
        self._fallback_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
        x_mat = self._fallback_vec.fit_transform(texts)
        self._fallback_clf = LogisticRegression(max_iter=500, C=2.0)
        self._fallback_clf.fit(x_mat, labels)
        self.model_source = "tfidf-logistic-fallback"

    def classify(self, clinical_text: str) -> ClassifyResponse:
        """Predict prior-auth denial / necessity class and probabilities."""
        if self._model is not None and self._tokenizer is not None:
            encoded = self._tokenizer(
                clinical_text,
                truncation=True,
                padding=True,
                max_length=160,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = self._model(**encoded).logits
                probs = torch.softmax(logits, dim=-1)[0].cpu().numpy().tolist()
        else:
            assert self._fallback_vec is not None and self._fallback_clf is not None
            x_vec = self._fallback_vec.transform([clinical_text])
            probs = self._fallback_clf.predict_proba(x_vec)[0].tolist()

        ranked = sorted(
            [(LABELS[idx], float(p)) for idx, p in enumerate(probs)],
            key=lambda x: x[1],
            reverse=True,
        )
        top_label, top_conf = ranked[0]
        return ClassifyResponse(
            predicted_label=top_label,
            confidence=round(top_conf, 4),
            probabilities=[ClassProbability(label=lbl, probability=round(prob, 4)) for lbl, prob in ranked],
            model_source=self.model_source,
            recommended_action=LABEL_RECOMMENDATIONS[top_label],
        )


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    metrics = train_peft_lora(data_dir=root / "data", artifacts_dir=root / "artifacts")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
