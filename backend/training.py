"""Myanmar fine-tuning: LoRA training and ONNX export for SAR and STS.

Stage 2 of the Phase 10 plan. Everything in this module is importable and
testable without PyTorch: torch/transformers/peft are imported lazily inside
the training/export functions, which raise a clear error when the training
requirements (``requirements-train.txt`` plus CUDA PyTorch) are not
installed. Dataset loading, hyper-parameter validation, dry-run plans, and
export verification are pure Python and covered by offline tests.
"""

from __future__ import annotations

import importlib
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.training_data import load_jsonl

logger = logging.getLogger("nara_hy.training")

DEFAULT_SAR_MODEL_ID = "facebook/mms-300m"
DEFAULT_STS_MODEL_ID = "intfloat/multilingual-e5-small"
SAR_TARGET_MODULES = ["q_proj", "v_proj", "k_proj", "out_proj", "fc1", "fc2"]
STS_TARGET_MODULES = ["query", "key", "value", "dense"]


class TrainingDepsMissing(RuntimeError):
    """Raised when the optional training dependencies are not installed."""


def _require_training_deps() -> dict[str, Any]:
    """Import the training stack or raise an actionable error."""
    modules: dict[str, Any] = {}
    for name in ("torch", "transformers", "peft", "datasets"):
        try:
            modules[name] = importlib.import_module(name)
        except ImportError as exc:
            raise TrainingDepsMissing(
                "Training dependencies are not installed. Install CUDA "
                "PyTorch first (pip install torch --index-url "
                "https://download.pytorch.org/whl/cu128), then: "
                "pip install -r requirements-train.txt"
            ) from exc
    return modules


# ------------------------------------------------------------------ config


@dataclass(frozen=True)
class SarTrainConfig:
    """Hyper-parameters for Burmese CTC (SAR) LoRA fine-tuning."""

    model_id: str = DEFAULT_SAR_MODEL_ID
    data_dir: Path = Path("data")
    output_dir: Path = Path("models/nara-sar-finetuned")
    epochs: float = 3.0
    learning_rate: float = 1e-4
    batch_size: int = 8
    lora_rank: int = 16
    lora_alpha: int = 32
    eval_split: float = 0.1
    seed: int = 42

    @property
    def adapter_dir(self) -> Path:
        return Path(self.output_dir) / "adapter"

    @property
    def export_dir(self) -> Path:
        return Path(self.output_dir)

    def validate(self) -> None:
        if self.epochs <= 0:
            raise ValueError("epochs must be > 0")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.lora_rank < 1 or self.lora_alpha < 1:
            raise ValueError("lora_rank and lora_alpha must be >= 1")
        if not 0.0 <= self.eval_split < 0.5:
            raise ValueError("eval_split must be in [0, 0.5)")

    def lora_config_dict(self) -> dict[str, Any]:
        return {
            "r": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": 0.05,
            "target_modules": list(SAR_TARGET_MODULES),
            "task_type": "SEQ_CLS",
        }

    def plan(self, example_count: int) -> dict[str, Any]:
        return {
            "task": "sar",
            "model_id": self.model_id,
            "examples": example_count,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "lora": self.lora_config_dict(),
            "adapter_dir": str(self.adapter_dir),
            "export_dir": str(self.export_dir),
        }


@dataclass(frozen=True)
class StsTrainConfig:
    """Hyper-parameters for Burmese sentence-embedding (STS) LoRA tuning."""

    model_id: str = DEFAULT_STS_MODEL_ID
    data_dir: Path = Path("data")
    output_dir: Path = Path("models/sts-myanmar")
    epochs: float = 3.0
    learning_rate: float = 2e-5
    batch_size: int = 32
    lora_rank: int = 16
    lora_alpha: int = 32
    max_length: int = 128
    temperature: float = 0.05
    seed: int = 42

    @property
    def adapter_dir(self) -> Path:
        return Path(self.output_dir) / "adapter"

    @property
    def export_dir(self) -> Path:
        return Path(self.output_dir)

    def validate(self) -> None:
        if self.epochs <= 0:
            raise ValueError("epochs must be > 0")
        if self.batch_size < 2:
            raise ValueError("batch_size must be >= 2 for contrastive training")
        if self.lora_rank < 1 or self.lora_alpha < 1:
            raise ValueError("lora_rank and lora_alpha must be >= 1")
        if self.max_length < 8:
            raise ValueError("max_length must be >= 8")
        if self.temperature <= 0:
            raise ValueError("temperature must be > 0")

    def lora_config_dict(self) -> dict[str, Any]:
        return {
            "r": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": 0.05,
            "target_modules": list(STS_TARGET_MODULES),
            "task_type": "FEATURE_EXTRACTION",
        }

    def plan(self, example_count: int) -> dict[str, Any]:
        return {
            "task": "sts",
            "model_id": self.model_id,
            "examples": example_count,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "max_length": self.max_length,
            "temperature": self.temperature,
            "lora": self.lora_config_dict(),
            "adapter_dir": str(self.adapter_dir),
            "export_dir": str(self.export_dir),
        }


# ---------------------------------------------------------------- datasets


@dataclass(frozen=True)
class SarExample:
    audio: Path
    text: str


@dataclass(frozen=True)
class StsExample:
    anchor: str
    positive: str


def load_sar_dataset(data_dir: Path) -> list[SarExample]:
    """Load (audio, transcript) rows prepared by scripts/prep_myanmar_data.py."""
    task_dir = Path(data_dir) / "myanmar_sar"
    examples: list[SarExample] = []
    for row in load_jsonl(task_dir / "transcripts.jsonl"):
        audio_name = str(row.get("audio", "")).strip()
        text = str(row.get("source", "")).strip()
        if not audio_name or not text:
            continue
        audio_path = task_dir / "audio" / audio_name
        if audio_path.is_file():
            examples.append(SarExample(audio=audio_path, text=text))
    return examples


def load_sts_dataset(data_dir: Path) -> list[StsExample]:
    """Load (Burmese, English) pairs prepared by scripts/prep_myanmar_data.py."""
    pairs_path = Path(data_dir) / "myanmar_sts" / "pairs.jsonl"
    examples: list[StsExample] = []
    seen: set[tuple[str, str]] = set()
    for row in load_jsonl(pairs_path):
        anchor = str(row.get("source", "")).strip()
        positive = str(row.get("target", "")).strip()
        if not anchor or not positive or anchor == positive:
            continue
        key = (anchor, positive)
        if key in seen:
            continue
        seen.add(key)
        examples.append(StsExample(anchor=anchor, positive=positive))
    return examples


# ---------------------------------------------------------------- training


def train_sar(config: SarTrainConfig) -> dict[str, Any]:
    """Fine-tune the SAR base model with LoRA; saves the adapter."""
    config.validate()
    deps = _require_training_deps()
    torch = deps["torch"]
    transformers = deps["transformers"]
    peft = deps["peft"]
    datasets = deps["datasets"]

    examples = load_sar_dataset(config.data_dir)
    if len(examples) < 4:
        raise ValueError(
            f"Need at least 4 SAR examples to train; found {len(examples)} "
            f"in {config.data_dir}. Run scripts/prep_myanmar_data.py first."
        )
    processor = transformers.Wav2Vec2Processor.from_pretrained(config.model_id)
    tokenizer = processor.tokenizer

    def to_features(batch: dict[str, Any]) -> dict[str, Any]:
        import soundfile as sf

        audios = []
        for audio_path in batch["audio"]:
            audio, _rate = sf.read(audio_path, dtype="float32")
            audios.append(audio)
        features = processor(audios, sampling_rate=16000, return_tensors="pt")
        labels = tokenizer(batch["text"], padding=True).input_ids
        return {"input_values": features.input_values, "labels": labels}

    dataset = datasets.Dataset.from_list(
        [{"audio": str(e.audio), "text": e.text} for e in examples]
    ).map(to_features, batched=True, remove_columns=["audio", "text"])
    if config.eval_split > 0:
        split = dataset.train_test_split(
            test_size=config.eval_split, seed=config.seed
        )
        train_dataset, eval_dataset = split["train"], split["test"]
    else:
        train_dataset, eval_dataset = dataset, None

    model = transformers.Wav2Vec2ForCTC.from_pretrained(
        config.model_id,
        ctc_loss_reduction="mean",
        pad_token_id=tokenizer.pad_token_id,
        vocab_size=len(tokenizer),
    )
    model.freeze_feature_encoder()
    lora = peft.LoraConfig(
        **config.lora_config_dict(), modules_to_save=["lm_head"]
    )
    peft_model = peft.get_peft_model(model, lora)
    collator = transformers.DataCollatorCTCWithPadding(
        processor=processor, padding=True
    )
    args = transformers.TrainingArguments(
        output_dir=str(config.adapter_dir),
        per_device_train_batch_size=config.batch_size,
        num_train_epochs=config.epochs,
        learning_rate=config.learning_rate,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=50 if eval_dataset is not None else 500,
        report_to=[],
        seed=config.seed,
        bf16=torch.cuda.is_available(),
    )
    trainer = transformers.Trainer(
        model=peft_model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        processing_class=processor,
    )
    trainer.train()
    peft_model.save_pretrained(str(config.adapter_dir))
    processor.save_pretrained(str(config.adapter_dir))
    logger.info("SAR adapter saved to %s", config.adapter_dir)
    return {"adapter_dir": str(config.adapter_dir), "examples": len(examples)}


def _mean_pool_torch(embeddings: Any, mask: Any) -> Any:
    weights = mask.unsqueeze(-1).to(embeddings.dtype)
    summed = (embeddings * weights).sum(dim=1)
    counts = weights.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def train_sts(config: StsTrainConfig) -> dict[str, Any]:
    """Fine-tune the STS encoder with LoRA + in-batch contrastive loss."""
    config.validate()
    deps = _require_training_deps()
    torch = deps["torch"]
    transformers = deps["transformers"]
    peft = deps["peft"]

    examples = load_sts_dataset(config.data_dir)
    if len(examples) < config.batch_size:
        raise ValueError(
            f"Need at least batch_size ({config.batch_size}) STS pairs; "
            f"found {len(examples)} in {config.data_dir}. "
            "Run scripts/prep_myanmar_data.py first or lower --batch-size."
        )
    tokenizer = transformers.AutoTokenizer.from_pretrained(config.model_id)
    base = transformers.AutoModel.from_pretrained(config.model_id)
    lora = peft.LoraConfig(**config.lora_config_dict())
    model = peft.get_peft_model(base, lora)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    rng = random.Random(config.seed)
    steps_per_epoch = len(examples) // config.batch_size
    total_steps = max(1, int(steps_per_epoch * config.epochs))

    def encode(texts: list[str]) -> Any:
        batch = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=config.max_length,
            return_tensors="pt",
        ).to(device)
        outputs = model(**batch)
        pooled = _mean_pool_torch(outputs.last_hidden_state, batch["attention_mask"])
        return torch.nn.functional.normalize(pooled, p=2, dim=1)

    step = 0
    for _epoch in range(int(config.epochs) + 1):
        if step >= total_steps:
            break
        shuffled = examples[:]
        rng.shuffle(shuffled)
        for start in range(0, len(shuffled) - config.batch_size + 1, config.batch_size):
            if step >= total_steps:
                break
            chunk = shuffled[start : start + config.batch_size]
            anchors = encode([e.anchor for e in chunk])
            positives = encode([e.positive for e in chunk])
            logits = anchors @ positives.T / config.temperature
            labels = torch.arange(len(chunk), device=device)
            loss = (
                torch.nn.functional.cross_entropy(logits, labels)
                + torch.nn.functional.cross_entropy(logits.T, labels)
            ) / 2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += 1
            if step % 10 == 0:
                logger.info("STS step %d/%d loss=%.4f", step, total_steps, float(loss))
    config.adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(config.adapter_dir))
    tokenizer.save_pretrained(str(config.adapter_dir))
    logger.info("STS adapter saved to %s", config.adapter_dir)
    return {"adapter_dir": str(config.adapter_dir), "examples": len(examples)}


# ------------------------------------------------------------- merge/export


def _gguf_status() -> dict[str, str]:
    return {
        "status": "skipped",
        "reason": (
            "GGUF export requires a causal-LM base model; SAR (CTC) and STS "
            "(encoder) exports use ONNX, which the app runs directly."
        ),
    }


def merge_and_export_sar(
    config: SarTrainConfig, adapter_dir: Path | None = None
) -> dict[str, Any]:
    """Merge the LoRA adapter and export model.onnx + tokenizer files."""
    config.validate()
    deps = _require_training_deps()
    torch = deps["torch"]
    transformers = deps["transformers"]
    peft = deps["peft"]

    adapter = Path(adapter_dir or config.adapter_dir)
    if not adapter.is_dir():
        raise ValueError(f"Adapter directory not found: {adapter}")
    processor = transformers.Wav2Vec2Processor.from_pretrained(str(adapter))
    base = transformers.Wav2Vec2ForCTC.from_pretrained(config.model_id)
    peft_model = peft.PeftModel.from_pretrained(base, str(adapter))
    merged = peft_model.merge_and_unload()
    merged.eval()
    export_dir = config.export_dir
    merged_dir = export_dir / "merged"
    merged.save_pretrained(str(merged_dir))
    processor.save_pretrained(str(export_dir))
    dummy = torch.zeros(1, 16000)
    torch.onnx.export(
        merged,
        (dummy,),
        str(export_dir / "model.onnx"),
        input_names=["input_values"],
        output_names=["logits"],
        dynamic_axes={
            "input_values": {0: "batch", 1: "time"},
            "logits": {0: "batch", 1: "time"},
        },
        opset_version=17,
    )
    checks = verify_export(export_dir, "sar")
    return {
        "task": "sar",
        "export_dir": str(export_dir),
        "merged_dir": str(merged_dir),
        "checks": checks,
        "ok": all(check["ok"] for check in checks),
        "gguf": _gguf_status(),
    }


def merge_and_export_sts(
    config: StsTrainConfig, adapter_dir: Path | None = None
) -> dict[str, Any]:
    """Merge the LoRA adapter and export model.onnx + tokenizer files."""
    config.validate()
    deps = _require_training_deps()
    torch = deps["torch"]
    transformers = deps["transformers"]
    peft = deps["peft"]

    adapter = Path(adapter_dir or config.adapter_dir)
    if not adapter.is_dir():
        raise ValueError(f"Adapter directory not found: {adapter}")
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(adapter))
    base = transformers.AutoModel.from_pretrained(config.model_id)
    peft_model = peft.PeftModel.from_pretrained(base, str(adapter))
    merged = peft_model.merge_and_unload()
    merged.eval()
    export_dir = config.export_dir
    merged_dir = export_dir / "merged"
    merged.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(export_dir))
    dummy_ids = torch.zeros(1, 8, dtype=torch.long)
    dummy_mask = torch.ones(1, 8, dtype=torch.long)
    torch.onnx.export(
        merged,
        (dummy_ids, dummy_mask),
        str(export_dir / "model.onnx"),
        input_names=["input_ids", "attention_mask"],
        output_names=["last_hidden_state"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "last_hidden_state": {0: "batch", 1: "sequence"},
        },
        opset_version=17,
    )
    checks = verify_export(export_dir, "sts")
    return {
        "task": "sts",
        "export_dir": str(export_dir),
        "merged_dir": str(merged_dir),
        "checks": checks,
        "ok": all(check["ok"] for check in checks),
        "gguf": _gguf_status(),
    }


# -------------------------------------------------------------- verification


def verify_export(export_dir: Path, task: str) -> list[dict[str, Any]]:
    """Check an export directory for the files the app engines require."""
    export_dir = Path(export_dir)
    checks: list[dict[str, Any]] = []

    def add(name: str, candidates: list[Path]) -> None:
        found = next((c for c in candidates if c.is_file() and c.stat().st_size > 0), None)
        checks.append(
            {
                "name": name,
                "path": str(found or candidates[0]),
                "ok": found is not None,
            }
        )

    add("model.onnx", [export_dir / "model.onnx"])
    if task == "sar":
        add("tokenizer vocab", [export_dir / "vocab.json", export_dir / "tokenizer.json"])
        add("model config", [export_dir / "config.json", export_dir / "merged" / "config.json"])
    elif task == "sts":
        add("tokenizer", [export_dir / "tokenizer.json", export_dir / "vocab.json"])
        add("tokenizer config", [export_dir / "tokenizer_config.json"])
    else:
        raise ValueError(f"Unknown task {task!r}; expected 'sar' or 'sts'.")
    return checks


def find_trained_models(models_dir: Path) -> dict[str, Path | None]:
    """Locate verified fine-tuned exports under the models directory."""
    models_dir = Path(models_dir)
    found: dict[str, Path | None] = {"sar": None, "sts": None}
    sar_dir = models_dir / "nara-sar-finetuned"
    if sar_dir.is_dir() and all(c["ok"] for c in verify_export(sar_dir, "sar")):
        found["sar"] = sar_dir
    sts_dir = models_dir / "sts-myanmar"
    if sts_dir.is_dir() and all(c["ok"] for c in verify_export(sts_dir, "sts")):
        found["sts"] = sts_dir
    return found


__all__ = [
    "DEFAULT_SAR_MODEL_ID",
    "DEFAULT_STS_MODEL_ID",
    "SarExample",
    "SarTrainConfig",
    "StsExample",
    "StsTrainConfig",
    "TrainingDepsMissing",
    "find_trained_models",
    "load_sar_dataset",
    "load_sts_dataset",
    "merge_and_export_sar",
    "merge_and_export_sts",
    "train_sar",
    "train_sts",
    "verify_export",
]
