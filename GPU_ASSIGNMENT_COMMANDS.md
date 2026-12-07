# SENTINEL GPU assignment: commands and evidence

Run these commands on your NVIDIA GPU VM, from the repository root, using Bash. This guide records the commands; it does not run training. AWS deployment is not required for this assignment.

Use two SSH terminals connected to the same VM. Run LoRA and QLoRA sequentially on the same GPU with the same training settings. The examples use GPU index `0`.

## 1. Configure the environment and run setup

If `.env` does not exist, copy the template first:

```bash
cp -n .env.example .env
nano .env
```

Fill in the real `SUPABASE_URL`, `SUPABASE_KEY`, and `SUPABASE_BUCKET` from class. Keep `.env` private and never commit it or include its secrets in screenshots.

```bash
bash hyperstack/setup_vm.sh
```

Continue only after setup succeeds. This script expects an Ubuntu VM with working NVIDIA drivers; it installs CUDA-enabled PyTorch, dependencies, data, and cached model weights.

```bash
mkdir -p output/evidence

bash hyperstack/check.sh --full 2>&1 | tee output/evidence/environment-check.txt

nvidia-smi | tee output/evidence/nvidia-smi.txt
```

Take screenshots of the check output and `nvidia-smi`. Confirm:

- GPU detected and PyTorch can use CUDA.
- Required packages, including transformers, are installed.
- 15 training files, 3 validation files, and 3 holdout files.
- Base model cached locally.
- The check ends with `ALL GOOD`.

This repository uses `data/sft/`, rather than `data/SFD/`. The check displays file counts but does not enforce the exact 15/3/3 counts, so inspect them yourself.

## 2. Start GPU monitoring for LoRA

The names `assignment-lora` and `assignment-qlora` must be unused. If rerunning the assignment, choose new run names and update every corresponding path below. Reusing names can overwrite artifacts or cause monitoring to stop immediately because an old completion message exists.

In **terminal 2**, from the repository root, start this before starting training:

```bash
mkdir -p output/evidence

while ! grep -q 'Training done in' output/assignment-lora/train.log 2>/dev/null; do
  nvidia-smi -i 0 \
    --query-gpu=timestamp,memory.used \
    --format=csv,noheader,nounits
  sleep 1
done | tee output/evidence/lora-gpu.csv
```

This samples GPU memory in MiB approximately every second and stops when the training phase finishes. It includes the setup/loading period immediately before training. Avoid other GPU workloads during the measurement. If training fails, stop this loop with `Ctrl+C`.

## 3. Train LoRA

In **terminal 1**:

```bash
bash hyperstack/train.sh \
  --method lora \
  --run-name assignment-lora \
  --max-eval-rows 0

tail -f output/last_train.log
```

`--max-eval-rows 0` evaluates the full validation and holdout datasets. Training runs in tmux and survives an SSH disconnect. The separate GPU monitoring loop should be kept connected while recording.

While training is active, use another terminal to run and screenshot:

```bash
nvidia-smi
```

Wait for the following message before starting QLoRA:

```text
Artifacts in output/assignment-lora
```

Then press `Ctrl+C` to stop following the log. This only stops `tail`. The `Training done in` message occurs before validation and holdout evaluation; wait for `Artifacts in` to confirm the full run finished.

## 4. Monitor and train QLoRA

After LoRA has completely finished, start this in **terminal 2**:

```bash
while ! grep -q 'Training done in' output/assignment-qlora/train.log 2>/dev/null; do
  nvidia-smi -i 0 \
    --query-gpu=timestamp,memory.used \
    --format=csv,noheader,nounits
  sleep 1
done | tee output/evidence/qlora-gpu.csv
```

Then run this in **terminal 1**:

```bash
bash hyperstack/train.sh \
  --method qlora \
  --run-name assignment-qlora \
  --max-eval-rows 0

tail -f output/last_train.log
```

Take another `nvidia-smi` screenshot during training. Wait for:

```text
Artifacts in output/assignment-qlora
```

Then press `Ctrl+C` to stop following the log.

Use `--method qlora`: this repository does not accept the assignment's `--qlora` flag. Do not use quick/demo step limits for the final comparison.

## 5. Generate the comparison table and holdout report

After both runs finish, paste this entire command, including the final `PY` line:

```bash
.venv/bin/python - <<'PY' | tee output/evidence/comparison.txt
import csv
import json
from pathlib import Path

def read(path):
    return json.loads(path.read_text())

print("| Method | Train seconds | Sampled peak GPU MiB | First logged loss | Middle logged loss | Last logged loss | Adapter folder MiB |")
print("|---|---:|---:|---:|---:|---:|---:|")

for method in ("lora", "qlora"):
    run = Path(f"output/assignment-{method}")
    meta = read(run / "sentinel_config.json")
    history = [x for x in read(run / "train_log.json") if "loss" in x]

    memory = []
    with Path(f"output/evidence/{method}-gpu.csv").open() as f:
        for row in csv.reader(f):
            try:
                memory.append(float(row[1]))
            except (IndexError, ValueError):
                pass

    adapter_bytes = sum(
        p.stat().st_size
        for p in (run / "adapter").rglob("*")
        if p.is_file()
    )

    losses = (
        [history[i]["loss"] for i in (0, len(history)//2, len(history)-1)]
        if history else [None, None, None]
    )

    peak = max(memory) if memory else "unavailable"
    print(
        f"| {method.upper()} | {meta['train_runtime_s']} | {peak} | "
        f"{losses[0]} | {losses[1]} | {losses[2]} | "
        f"{adapter_bytes / 2**20:.2f} |"
    )

print("\nHOLDOUT RESULTS")
for method in ("lora", "qlora"):
    run = Path(f"output/assignment-{method}")
    m = read(run / "metrics_holdout.json")["calibrated"]
    print(f"\n{method.upper()}: {m['rows']} transactions, {m['fraud_rows']} frauds")
    for point in ("at_review", "at_block"):
        v = m[point]
        print(
            f"{point}: threshold={v['threshold']:.6f}, "
            f"precision={v['precision']:.4%}, "
            f"recall={v['recall']:.4%}, "
            f"false_positive_rate={v['false_positive_rate']:.4%}"
        )
PY
```

Interpret the report consistently:

- First/middle/last losses are logged samples. Logging occurs every 10 steps; the first logged sample is not the untrained model's exact initial loss. The middle sample is the middle of the available logged samples.
- `train_loss` in `sentinel_config.json` is the training-wide average, rather than the last logged loss.
- Training seconds cover the training phase, excluding initial model/data loading and subsequent evaluation.
- GPU memory is the sampled maximum observed by `nvidia-smi` across the monitored interval. One-second sampling can miss brief spikes.
- `train.log` also records peak PyTorch allocated memory in GiB. This differs from total GPU memory reported by `nvidia-smi`.
- Adapter folder size includes adapter weights, configuration, and tokenizer files. Label this definition in your table.
- Precision, recall, and false positive rate must refer to the same operating threshold. The report prints both REVIEW and BLOCK points; do not combine precision at BLOCK with recall at REVIEW as if they were one operating point.
- Check the actual holdout transaction/fraud counts. Do not assume they match the class's 13,889 transactions and 73 frauds.

To inspect training summaries directly:

```bash
grep 'Training done in' output/assignment-lora/train.log
grep 'Training done in' output/assignment-qlora/train.log
```

## 6. Optional: rerun holdout evaluation separately

The training commands above already evaluate the full holdout. These commands are available if you need a separate evaluation run; they overwrite the corresponding `metrics_holdout.json` using the saved model and frozen validation thresholds.

```bash
.venv/bin/python -m sentinel.evaluate \
  --run output/assignment-lora \
  --split holdout \
  --max-rows 0

.venv/bin/python -m sentinel.evaluate \
  --run output/assignment-qlora \
  --split holdout \
  --max-rows 0
```

## 7. Find the three holdout examples

This searches actual holdout transactions for each model and saves the first example in each category:

- Caught fraud: actual fraud, decision REVIEW or BLOCK.
- Missed fraud: actual fraud, decision ALLOW.
- False alarm: genuine transaction, decision REVIEW or BLOCK.

This definition uses the REVIEW threshold to count transactions as flagged. If you report examples at the BLOCK threshold instead, change the definition consistently and state it in your report.

```bash
for RUN_DIR in output/assignment-lora output/assignment-qlora; do
  .venv/bin/python - "$RUN_DIR" <<'PY'
import json
import sys
from pathlib import Path
from dotenv import load_dotenv
from sentinel.data import load_split
from sentinel.infer import SentinelScorer

load_dotenv(".env")
run = Path(sys.argv[1])
rows = load_split("holdout")
scorer = SentinelScorer(str(run))
found = {}

for start in range(0, len(rows), 32):
    batch = rows[start:start + 32]
    items = [
        {"prompt": r["prompt"], "transaction_id": r["transaction_id"]}
        for r in batch
    ]
    predictions = scorer.score(items)

    for row, result in zip(batch, predictions):
        fraud = row["fraud_label"] == 1
        flagged = result["decision"] != "ALLOW"

        category = (
            "caught_fraud" if fraud and flagged else
            "missed_fraud" if fraud and not flagged else
            "false_alarm" if not fraud and flagged else None
        )

        if category and category not in found:
            found[category] = {
                "actual_fraud_label": row["fraud_label"],
                "prompt": row["prompt"],
                "actual_reason_targets": row["reasons"],
                "model_response": result,
            }

    if len(found) == 3:
        break

for category in ("caught_fraud", "missed_fraud", "false_alarm"):
    if category not in found:
        found[category] = {
            "note": "No example of this category found in the full holdout."
        }

text = json.dumps(found, indent=2)
(run / "holdout_examples.json").write_text(text)
print(f"\nExamples for {run.name}\n{text}")
PY
done
```

Each example contains the input, actual label/reason targets, and model response with decision, fraud probability, reason codes, and explanation. Read these yourself and write whether the risk signals match the transaction. If a category does not occur, report that honestly rather than inventing an example.

This implementation constructs explanation text from predicted reason codes; the explanation is not freely generated by the language model.

## 8. Complete the written requirements

Write these explanations in your own words in your README/submission:

- **LoRA:** pretrained base weights remain frozen while small adapter matrices train. This repository also trains the classification head.
- **Epoch 1.99:** approximately one complete pass plus 99% of another pass through the training dataset.
- **Early stopping:** stops training when a monitored validation metric stops improving. This version disables evaluation during training and has no early-stopping callback, so do not claim early stopping occurred in your runs. Explain the concept and state this implementation limitation.

For the required 3–4-line accuracy explanation, discuss these facts:

- The class holdout has 73 frauds among 13,889 transactions.
- Predicting every transaction as genuine achieves approximately 99.47% accuracy while catching zero frauds.
- Recall measures the fraction of frauds caught; precision measures the fraction of flagged transactions that are fraud.
- False positive rate measures the fraction of genuine transactions incorrectly flagged, which affects customer friction and review workload.

Write the final recommendation in 5–8 lines after measuring both runs:

1. Choose LoRA or QLoRA based on the measured holdout results and available GPU memory.
2. Compare training time and GPU memory use.
3. Explain the relevant precision/recall/FPR tradeoff at a stated operating point.
4. Propose a learning-rate or epoch experiment.
5. Propose class-weight or training-data improvements; choose changes using validation results and keep the holdout for final assessment.
6. State your actual GPU model, provider, hourly configuration price, and the date checked. Get the price from your provider's billing/pricing page.
7. Optionally estimate training compute cost as `training_seconds / 3600 * hourly_price`; actual billed cost also includes setup, evaluation, idle time, billing increments, and any storage charges.

## 9. Save your evidence

Keep the following artifacts and the screenshots you take manually:

```text
GPU_ASSIGNMENT_COMMANDS.md
output/evidence/environment-check.txt
output/evidence/nvidia-smi.txt
output/evidence/lora-gpu.csv
output/evidence/qlora-gpu.csv
output/evidence/comparison.txt
output/assignment-lora/
output/assignment-qlora/
```

The run folders contain the adapters, loss histories, metadata, calibration, metrics, logs, and generated holdout examples. Screenshots must be saved separately by you.

`output/` is Git-ignored, so a Git push alone will not back up these results. Copy them off the VM before deleting it. From your own computer, replace the example IP and remote repository path:

```bash
scp -r ubuntu@VM_IP:~/sentinel/output ./sentinel-assignment-output
```

Keep the output private as appropriate for the class data. Stop or hibernate the VM in the provider console when finished to avoid ongoing GPU charges; confirm any continuing storage charges separately.
