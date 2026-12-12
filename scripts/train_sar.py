"""Fine-tune the SAR (speech recognition) model with LoRA.

Stage 2 of the Phase 10 Myanmar fine-tuning pipeline. Reads the prepared
SAR pairs from ``<data-dir>/myanmar_sar/`` (see scripts/prep_myanmar_data.py),
trains a LoRA adapter, and optionally merges + exports ONNX artifacts that
the app's ONNX CTC engine can run directly.

Examples:
  python scripts/train_sar.py --dry-run
  python scripts/train_sar.py --export
  python scripts/train_sar.py --export-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.training import (
    DEFAULT_SAR_MODEL_ID,
    SarTrainConfig,
    TrainingDepsMissing,
    load_sar_dataset,
    merge_and_export_sar,
    train_sar,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LoRA fine-tune the Myanmar SAR (CTC) model."
    )
    parser.add_argument("--model-id", default=DEFAULT_SAR_MODEL_ID,
                        help="Burmese-capable CTC base model (default: %(default)s).")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/nara-sar-finetuned"))
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--eval-split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the training plan and exit.")
    parser.add_argument("--export", action="store_true",
                        help="Merge + ONNX-export after training.")
    parser.add_argument("--export-only", action="store_true",
                        help="Skip training; merge + export the existing adapter.")
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> SarTrainConfig:
    return SarTrainConfig(
        model_id=args.model_id,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        eval_split=args.eval_split,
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
    examples = load_sar_dataset(config.data_dir)
    if args.dry_run:
        print(json.dumps(config.plan(len(examples)), indent=2, ensure_ascii=False))
        return 0
    try:
        if not args.export_only:
            result = train_sar(config)
            print(f"Trained on {result['examples']} examples.")
            print(f"Adapter: {result['adapter_dir']}")
        if args.export or args.export_only:
            exported = merge_and_export_sar(config)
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
