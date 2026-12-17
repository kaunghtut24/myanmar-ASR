# Training Myanmar models (Phase 10)

Fine-tune Burmese speech recognition (SAR) and sentence embeddings (STS)
with LoRA on a 12 GB GPU, then export ONNX models the app runs directly.
Training is optional: the studio works with the upstream models alone.

## 1. Install training dependencies

Use a separate virtual environment so training packages (`torch`, `peft`,
`transformers`, `datasets`) do not conflict with the app's inference
environment:

```powershell
python -m venv .venv-train
.\.venv-train\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-train.txt
```

If you keep the training environment outside the repo (for example a
separate training workspace), activate that environment instead of
`.venv-train`.

Verify GPU access before training:

```powershell
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

Without training dependencies, the training scripts exit cleanly with an
install hint instead of a traceback. Data preparation (below) runs on the
base requirements alone.

## 2. Prepare data

1. Place raw audio (MRTV news, radio, custom recordings — `.wav`, `.mp3`,
   `.m4a`) in `data/raw/`.
2. Run the preparation script:

```powershell
python scripts/prep_myanmar_data.py --dry-run        # plan only
python scripts/prep_myanmar_data.py                  # slice + transcribe + stage pairs
```

What this produces:

* **SAR:** clips are sliced to 5–15 s and auto-transcribed with Nara SAR into
  `data/myanmar_sar/transcripts.jsonl`.
* **STS:** edits saved in the studio (`data/staging/edits.jsonl`) are deduped
  and exported to `data/staging/review.jsonl` for manual cleaning (existing
  review files are never overwritten). Approved pairs land in
  `data/myanmar_sts/pairs.jsonl`.

> **Manual cleanup matters:** review and fix errors in
> `data/myanmar_sar/transcripts.jsonl` and `data/staging/review.jsonl` before
> training — training on uncleaned auto-transcripts reinforces existing
> mistakes. Ensure all Burmese text is **Unicode (UTF-8)**, not Zawgyi.

## 3. Train SAR (speech → text)

```powershell
python scripts/train_sar.py --dry-run                 # see the plan + example count
python scripts/train_sar.py                           # LoRA training
python scripts/train_sar.py --export                  # + merge and ONNX export
python scripts/train_sar.py --export-only             # re-export an existing adapter
```

* **Defaults:** `facebook/mms-300m` (~1.2 GB first-run download), 3 epochs,
  lr `1e-4`, batch 8, LoRA rank 16. Override with `--model-id`, `--epochs`,
  `--batch-size`, `--lora-rank`, etc.
* **Data size:** 4+ clips is enough for a pipeline smoke test; aim for 100+
  cleaned clips (15–30+ minutes) for noticeable accuracy gains.

## 4. Train STS (sentence embeddings)

```powershell
python scripts/train_sts.py --dry-run
python scripts/train_sts.py --export
```

* **Defaults:** `intfloat/multilingual-e5-small` (~470 MB first-run download),
  in-batch contrastive loss, batch 32, lr `2e-5`, max length 128.
* **Data size:** 4+ pairs for a smoke test; 200+ cleaned Burmese↔English pairs
  for meaningful embedding improvements.

## 5. Where models land

| Task | Adapter | Export |
| --- | --- | --- |
| SAR | `models/nara-sar-finetuned/adapter/` | `models/nara-sar-finetuned/model.onnx` + tokenizer |
| STS | `models/sts-myanmar/adapter/` | `models/sts-myanmar/model.onnx` + tokenizer |

Each run prints per-file verification (`OK`/`FAIL`). GGUF export is reported
as skipped: GGUF targets causal LMs, while SAR (CTC) and STS (encoder)
exports are ONNX, which the app runs directly with ONNX Runtime.

## 6. How the app uses trained models

* **SAR:** when `models/nara-sar-finetuned/model.onnx` exists (and no
  upstream `transcribe.py` is in that directory), ASR automatically uses the
  fine-tuned ONNX CTC engine with greedy decoding.
* **STS:** `backend/engines/sts_engine.py` embeds text with the exported
  model (`STS_MODEL_DIR`). There is no STS UI endpoint yet; the engine is
  available to future features and tests.
* **Custom paths (`.env`):**

  ```env
  NARA_SAR_FINETUNED_DIR=models/nara-sar-finetuned
  STS_MODEL_DIR=models/sts-myanmar
  ```

* **Fallback / rollback:** if no trained export is found (or you
  rename/remove the export directory and restart), the app falls back to the
  upstream models.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| "Training dependencies are not installed" | Activate `.venv-train`, install CUDA PyTorch, then `pip install -r requirements-train.txt` |
| `torch.cuda.is_available()` is `False` | Reinstall PyTorch with the CUDA wheel matching your NVIDIA driver (`cu128` / `cu124`) |
| "Need at least 4 SAR examples" / STS pair count | Run `scripts/prep_myanmar_data.py` first; check `data/` contents |
| Audio decode error on `.mp3`/`.m4a` | Convert to 16 kHz mono `.wav` or ensure `ffmpeg` is on your `PATH` |
| CUDA out of memory | Lower `--batch-size` (SAR `4`, STS `16`); close other GPU apps (browsers, LM Studio) |
| Export check FAIL | Re-run with `--export-only`; confirm the adapter dir exists |
| Fine-tuned ASR not picked up | Ensure `model.onnx` + `vocab.json`/`tokenizer.json` are in the export dir and restart the server |

CI never trains: training scripts are validated offline (config parsing,
dataset loading, dry-run plans, export verification with fake files).
