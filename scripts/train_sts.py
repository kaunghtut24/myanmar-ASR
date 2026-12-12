"""Fine-tune the STS (sentence embedding) model with LoRA.

Stage 2 of the Phase 10 Myanmar fine-tuning pipeline. Reads the prepared
Burmese/English pairs from ``<data-dir>/myanmar_sts/pairs.jsonl`` (see
scripts/prep_myanmar_data.py), trains a LoRA adapter with an in-batch
contrastive loss, and optionally merges + exports ONNX artifacts.

Examples:
  python scripts/train_sts.py --dry-run
  python scripts/train_sts.py --export
  python scripts/train_sts.py --export-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.training import (
    DEFAULT_STS_MODEL_ID,
    StsTrainConfig,
    TrainingDepsMissing,
    load_sts_dataset,
    merge_and_export_sts,
    train_sts,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LoRA fine-tune the Myanmar STS embedding model."
    )
    parser.add_argument("--model-id", default=DEFAULT_STS_MODEL_ID,
                        help="Multilingual embedding base model (default: %(default)s).")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/sts-myanmar"))
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the training plan and exit.")
    parser.add_argument("--export", action="store_true",
                        help="Merge + ONNX-export after training.")
    parser.add_argument("--export-only", action="store_true",
                        help="Skip training; merge + export the existing adapter.")
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> StsTrainConfig:
    return StsTrainConfig(
        model_id=args.model_id,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        max_length=args.max_length,
        temperature=args.temperature,
        seed=args.seed,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = build_config(args)
    try:
        config.validate()
    except ValueError as exc:
        print(f"Invalid configuration: {exc}", file=sys.stderr)
        return 2
    examples = load_sts_dataset(config.data_dir)
    if args.dry_run:
        print(json.dumps(config.plan(len(examples)), indent=2, ensure_ascii=False))
        return 0
    try:
        if not args.export_only:
            result = train_sts(config)
            print(f"Trained on {result['examples']} pairs.")
            print(f"Adapter: {result['adapter_dir']}")
        if args.export or args.export_only:
            exported = merge_and_export_sts(config)
            print(f"Export: {exported['export_dir']} (ok={exported['ok']})")
            for check in exported["checks"]:
                print(f"  [{'OK' if check['ok'] else 'FAIL'}] {check['name']}")
            print(f"GGUF: {exported['gguf']['status']} ({exported['gguf']['reason']})")
            return 0 if exported["ok"] else 1
    except TrainingDepsMissing as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
