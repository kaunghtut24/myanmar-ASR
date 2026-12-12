# Training Myanmar models (Phase 10)

Fine-tune Burmese speech recognition (SAR) and sentence embeddings (STS)
with LoRA on a 12 GB GPU, then export ONNX models the app runs directly.
Training is optional: the studio works with the upstream models alone.

## 1. Install training dependencies

Training dependencies are isolated from the inference environment:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-train.txt
```

Without them, the training scripts stop with an install hint instead of a
traceback. Data preparation (below) runs on the base requirements alone.

## 2. Prepare data

```powershell
python scripts/prep_myanmar_data.py --dry-run        # plan only
python scripts/prep_myanmar_data.py                   # slice + transcribe + pairs
```

- Raw audio (MRTV news, radio, custom recordings) goes in `data/raw/`.
- Clips are sliced to 5–15 s and auto-transcribed with Nara SAR into
  `data/myanmar_sar/transcripts.jsonl`.
- Edits saved in the studio (`data/staging/edits.jsonl`) are exported to
  `data/staging/review.jsonl` for manual cleaning; existing review files are
  never overwritten. Final pairs land in `data/myanmar_sts/pairs.jsonl`.

## 3. Train SAR (speech → text)

```powershell
python scripts/train_sar.py --dry-run                 # see the plan + example count
python scripts/train_sar.py                           # LoRA training
python scripts/train_sar.py --export                  # + merge and ONNX export
python scripts/train_sar.py --export-only             # re-export an existing adapter
```

Defaults: `facebook/mms-300m` base, 3 epochs, lr `1e-4`, batch 8, LoRA rank
16. Override with `--model-id`, `--epochs`, `--batch-size`, `--lora-rank`, …

## 4. Train STS (sentence embeddings)

```powershell
python scripts/train_sts.py --dry-run
python scripts/train_sts.py --export
```

Defaults: `intfloat/multilingual-e5-small` base, in-batch contrastive loss,
batch 32, lr `2e-5`, max length 128.

## 5. Where models land

| Task | Adapter | Export |
| --- | --- | --- |
| SAR | `models/nara-sar-finetuned/adapter/` | `models/nara-sar-finetuned/model.onnx` + tokenizer |
| STS | `models/sts-myanmar/adapter/` | `models/sts-myanmar/model.onnx` + tokenizer |

Each run prints per-file verification (`OK`/`FAIL`). GGUF export is reported
as skipped: GGUF targets causal LMs, while SAR (CTC) and STS (encoder)
exports are ONNX, which the app runs directly with ONNX Runtime.

## 6. How the app uses trained models

- **SAR:** when `models/nara-sar-finetuned/model.onnx` exists (and no
  upstream `transcribe.py` is in that directory), ASR automatically uses the
  fine-tuned ONNX CTC engine with greedy decoding. Set `NARA_SAR_DIR` to
  force a directory, or `NARA_SAR_FINETUNED_DIR` to relocate the export.
- **STS:** `backend/engines/sts_engine.py` embeds text with the exported
  model (`STS_MODEL_DIR`). There is no STS endpoint in the UI yet; the
  engine is available to future features and tests.
- If no trained export is found, the app falls back to the upstream models.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| "Training dependencies are not installed" | Install CUDA PyTorch, then `pip install -r requirements-train.txt` |
| "Need at least 4 SAR examples" / STS pair count | Run `scripts/prep_myanmar_data.py` first; check `data/` contents |
| CUDA out of memory | Lower `--batch-size` (SAR 4, STS 16); close other GPU apps |
| Export check FAIL | Re-run with `--export-only`; confirm the adapter dir exists |
| Fine-tuned ASR not picked up | Ensure `model.onnx` + `vocab.json`/`tokenizer.json` are in the export dir and restart the server |

CI never trains: training scripts are validated offline (config parsing,
dataset loading, dry-run plans, export verification with fake files).
