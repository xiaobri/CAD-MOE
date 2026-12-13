# Reproducing the five-hospital benchmark

## Check the release without EEG or PyTorch

Run from the repository root with Python 3.10 or later.

```bash
python3 tools/verify_results.py
python3 tools/transfer.py --write
python3 tools/analyze.py --write
git diff --exit-code -- paper/source_rows.tex paper/transfer_rows.tex paper/choice_rows.tex results/transfer
```

The verifier checks the five-seed benchmark and the earlier six-expert controls separately. It reselects all 210 checkpoints from 6,300 validation summaries, checks the training budget, thresholds and confusion counts, and recomputes the means and sample SDs. It compares the published analyses and numerical table rows with the calculated values. Omit `--write` to check these files in place.

[Table 1](results/transfer/tables.md#source-validation-and-four-site-means) reports source validation and four-site means. [Table 2](results/transfer/tables.md#external-hospitals) reports the four sites separately. Table 4 evaluates the choice of configuration with a held-out seed. See the [data dictionary](results/transfer/README.md) for estimands and exclusions.

## Five-seed study

Use seeds 0, 1, 2, 3 and 42 independently for every configuration. Match the downstream draw counts and objective documented in [training_protocol.csv](results/transfer/training_protocol.csv). At each epoch compute validation AP, AUROC and the F1-maximizing cutoff on the 19-point grid. After 30 epochs select maximum AP, breaking ties toward later epochs. Freeze this checkpoint and its cutoff across all external evaluations. Compute per-site metrics after applying the view masks to the same predictions. Aggregate across hospitals within seed before calculating seed SD.

The [input adapters](paper/adapters.tex) describe the normalization, recovery of two fine-tuned REVE runs and replay of the regional models. All 15 regional checkpoints reproduced the original validation F1 for their selected epochs. The executable training and ablation code in this repository covers the earlier six-expert research study. End-to-end reproduction of the five-seed results also requires the private EEG, manifests, original model implementations and weights. The public files allow independent calculation of count-based metrics, selection, aggregation and descriptive comparisons. Score-based metrics and directory resampling require additional private inputs.

## Historical controls

`python3 tools/benchmark_table.py` checks the archived 16-model comparison. The source records in [benchmark_validation.csv](results/benchmark_validation.csv) use the 19-point grid. The five [historical backbone tests](results/benchmark_external.csv) used batch 32. The [six-expert tests](results/external_sites.csv) used a 99-point grid and all external windows. The five-seed benchmark uses batch 128 and selects every regional checkpoint again by validation AP. The older files remain available to reproduce the original controls. The paired bootstrap intervals in those records condition on the selected epochs and thresholds.

## Run the code tests

The experiment used CPython 3.10.20, PyTorch 2.4.0 and torchvision 0.19.0 with CUDA 12.1 on Linux. The tests below use CPU-sized inputs. The `round3` and `round4*` directories contain original imports required by the strict baseline wrapper. Launch different experiment entry points in separate processes because each selects its own `bootstrap` module.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
PYTHON_BIN=python ./tools/test.sh
```

## Refit the earlier two-seed controls

Training requires access to the original manifest, EEG arrays and five distilled regional source checkpoints. The manifest provides `file_path`, binary `target`, and `mode` (`Train` or `Val`). Place the waveform tree and its original CSV under `$CZB_STORAGE/finetune-xiehe-dataset`. The loader's expected CSV filename is in [data.py](source/I2MOE6_F1/i2moe_eeg/data.py). The five relative checkpoint paths and expected SHA-256 digests are in [protocol.json](results/protocol.json). Keep the manifest's directory structure because it defines training acquisition groups and recording proxies.

Run these commands from the repository root. Set `CZB_STORED_PREFIX` to the common input path prefix already recorded in your authorized copy of the CSV. The storage and run roots can be any writable absolute directories with room for the private artifacts. The default multi-GPU cache preparation scripts use the study's original GPU assignments.

```bash
export PYTHONPATH="$PWD/source${PYTHONPATH:+:$PYTHONPATH}"
export CZB_STORAGE="$PWD/private-data"
export CZB_RUNS="$PWD/private-runs"
export CZB_STORED_PREFIX="/replace/with/prefix/in/manifest"
mkdir -p "$CZB_STORAGE" "$CZB_RUNS"
BASE=source/I2MOE6_F1
EXP=source/I2MOE/test333
ORIGINAL="$CZB_STORAGE/I2MOE6_F1/screen_20261112/baseline"
CONTROL="$CZB_RUNS/I2MOE_test333_strict_baseline_20261115"
STUDY="$CZB_RUNS/I2MOE_test333_fair_refreshed_pairs_20261120"
```

First generate the local reference config and checkpoint used for the trainer's formal configuration guard. The wrappers read the reference config from `best_f1.pt`. The shared trainable parameters of the paired runs start afresh. Pass the threshold options explicitly because this experiment used a finer grid than the trainer's CLI defaults.

```bash
for SEED in 3 42; do
  CUDA_VISIBLE_DEVICES=0 python "$BASE/train_eeg19_i2moe.py" \
    --variant baseline --seed "$SEED" --ratio 30 --batch-size 128 --eval-batch-size 128 \
    --epochs 20 --samples-per-epoch 20000 --lr 0.0005 --num-workers 2 --memory-cap-gib 4 \
    --threshold-start 0.01 --threshold-end 0.99 --threshold-step 0.01 \
    --output-dir "$ORIGINAL/seed$SEED"
  CUDA_VISIBLE_DEVICES=0 python "$EXP/strict_baseline_20261115/train_strict.py" \
    --method baseline --seed "$SEED" --mode formal --output-dir "$CONTROL/formal/baseline/seed$SEED"
done
```

Prepare the original FP32 execution caches. These include separate packets for native partial batches. The original block-cache coordinator waits for the depth-cache job to complete. Existing cache plans contain absolute provenance paths and source hashes, so creating caches from this checkout gives them consistent local identities.

```bash
python "$EXP/fair_cache_20261115/prepare_cache.py"
python "$EXP/fair_moment_cache_20261115/prepare_cache.py"
python "$EXP/fair_raw_cache_20261115/prepare_cache.py"
python "$EXP/fair_time_scores_20261119/prepare.py"
python "$EXP/fair_depth_cache_20261120/prepare.py"
python "$EXP/fair_temporal_blocks_20261120/prepare.py"
```

Run the four learning variants and replay the selected full-model checkpoints from native EEG. Each training process expects one visible CUDA device. The loop shows a serial execution order and its jobs can be assigned to separate GPUs.

```bash
for SEED in 3 42; do
  for METHOD in collection fresh_cases fresh_controls fresh_both; do
    CUDA_VISIBLE_DEVICES=0 python "$EXP/fair_refreshed_pairs_20261120/train_strict.py" \
      --method "$METHOD" --seed "$SEED" --mode formal --output-dir "$STUDY/formal/$METHOD/seed$SEED"
  done
  CUDA_VISIBLE_DEVICES=0 python "$EXP/fair_refreshed_pairs_20261120/replay_raw.py" \
    --run "$STUDY/formal/fresh_both/seed$SEED"
done
python "$EXP/fair_analysis_20261115/check_overlap_sensitivity.py" "$STUDY" fresh_both
python "$EXP/fair_analysis_20261115/check_recording_selection.py" "$STUDY" fresh_both
```

The original comparison used nondeterministic GPU kernels. Shared initialization and identical sampled indices and batch order give a paired training comparison. A new fit may yield different probabilities and F1. The raw replay records describe the archived selected models. The private training inputs and weights are required to repeat that check.

## Recompute the operating-point analysis

The public [threshold counts](results/selected_operating_points.json) contain the TP and FP counts at all 99 original grid thresholds for the selected baseline and full-model checkpoints. The same file gives the number of windows flagged by only one model or both, broken down by true label. For the budget comparison use the first full-model grid threshold with no more false positives than the baseline at its F1-selected threshold. To regenerate the file from authorized prediction archives after the runs above, use the following command. Its output contains only aggregate counts.

```bash
python tools/operating_points.py --baseline "$CONTROL/formal/baseline" \
  --candidate "$STUDY/formal/fresh_both" --output reproduced_operating_points.json
```

## Reproduce the original unfiltered six-expert evaluation and expert activity

The external study evaluates the Qilu, Tiantan, Chifeng and Xi’an manifests. Each is under `$CZB_STORAGE/test-<site>-dataset` and contains the original window paths, binary target and stored mode. The original CSVs use the mode string `Val` even for these external tests. The evaluator uses the site collection prefix in the manifest to locate the waveform tree. It loads the four original best-F1 checkpoints from the private baseline and candidate folders above, validates the five frozen weights and uses the recorded Xiehe thresholds.

The command below reproduces the original eight-way partition. Use the training environment. The output directory is private because it contains window-level scores. All partitions use native 128-window batches except the last batch at a hospital. Each worker evaluates both models and both seeds on exactly the same rows.

```bash
EXT="$CZB_RUNS/four_hospitals"
PIDS=()
for GPU in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES="$GPU" python tools/external_eval.py \
    --baseline "$CONTROL/formal/baseline" --candidate "$STUDY/formal/fresh_both" \
    --storage "$CZB_STORAGE" --output "$EXT" --shard "$GPU" --shards 8 &
  PIDS+=("$!")
done
for PID in "${PIDS[@]}"; do wait "$PID" || exit 1; done
python tools/summarize_external.py --private "$EXT" --baseline "$CONTROL/formal/baseline" \
  --candidate "$STUDY/formal/fresh_both" --output results
```

The public outputs contain aggregate metrics, manifest and checkpoint hashes, and per-class statistics for all six experts. They also cover expert activity on the source validation split using the archived raw-input predictions. To reproduce the separate source-site false-positive-budget sensitivity, run `tools/recording_budget.py` with the original source `--manifest`, the same `--baseline` and `--candidate` directories, and an `--output` JSON path.

## Build the paper

The [preprint](paper/main.pdf) uses the [official ICML 2027 style files](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip) in preprint mode. The title, eight pages of main text, impact statement, AI disclosure, bibliography and appendix are in a single PDF. The released tables and vector figures are included. Compile from the repository root using either of these commands.

```bash
(cd paper && latexmk -pdf main.tex)
(cd paper && tectonic main.tex)
```

For figures, use Python 3.10, NumPy 2.2.6 and Matplotlib 3.10.9. The [benchmark plots](tools/transfer_figures.py) read the public aggregates. They require no private inputs.

```bash
python -m pip install numpy==2.2.6 matplotlib==3.10.9
python tools/transfer_figures.py
```

This produces the five main figures, the [full rank trajectories](paper/site_ranks.pdf) and [shortlist analysis](paper/rank_stability.pdf). Use `python tools/overview.py` to rebuild just [Figure 1](paper/overview.pdf) and its [preview](paper/overview.png). The [paper figure gallery](https://github.com/qwdwqfwq/topconf-paper-figure-gallery) provided layout references, including [rank comparisons](https://github.com/qwdwqfwq/topconf-paper-figure-gallery/blob/main/images/iclr/final/iclr2026-0202.jpg) and [comparison matrices](https://github.com/qwdwqfwq/topconf-paper-figure-gallery/blob/main/images/icml/final/icml2025-1498.jpg). All panels are drawn from the measurements in this repository.

For earlier controls, use `python tools/figure.py` for epoch and operating-point plots and `python tools/study_figures.py` for architecture and expert-activity diagrams.

## Compare window-conditioned and fixed temporal scores

The [control specification](source/I2MOE/test333/fair_static_time_control/PROTOCOL.md) defines the intervention and the two-seed comparison. With the same environment, source checkpoints and caches used above, run fresh fits in separate processes. These commands keep the published full-model runs intact.

```bash
TC="$CZB_RUNS/time_control"
for ARM in dynamic fixed; do
  for SEED in 3 42; do
    CUDA_VISIBLE_DEVICES=0 python "$EXP/fair_static_time_control/train.py" \
      --arm "$ARM" --seed "$SEED" --output-dir "$TC/formal/$ARM/seed$SEED"
  done
done
python tools/time_control_lock.py --runs "$TC/formal" --output "$TC/locked.json"
PIDS=()
for GPU in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES="$GPU" python tools/time_control_eval.py --runs "$TC/formal" \
    --lock "$TC/locked.json" --storage "$CZB_STORAGE" --output "$TC/raw" --shard "$GPU" &
  PIDS+=("$!")
done
for PID in "${PIDS[@]}"; do wait "$PID" || exit 1; done
python tools/time_control_report.py --parts "$TC/raw" --lock "$TC/locked.json"
```

The lock verifies each epoch's draws and batch order against the original baseline and checks equality of the complete trainable initialization within each seed. The evaluator compares source decisions with cached execution and checks the variation in temporal weights across real windows of the first batch in each shard. From a checkout with only aggregate results, `python3 tools/time_control_report.py` verifies the published table against its counts.

## Attribute source F1 to model components

The [component protocol](source/I2MOE/test333/fair_component_attribution/PROTOCOL.md) specifies the ordered stages, factorial loss interventions and information supplied to the first correction head. The eight fresh arms use the same complete initial weights within each seed. The published raw baseline, intermediate architectures and final pair model share their original core initialization and sampled training stream. The historical first-correction fit used a higher GPU allocator ceiling than its fresh replication. The [selection histories](results/component_epochs.csv) include integer validation counts for all epochs, including the four internal heads of the final fits.

From a released checkout, `python3 tools/component_report.py` rechecks the selected epochs, counts and published contrasts. To refit the eight first-stage controls, use the frozen input cache and environment from the training section above.

```bash
CONTROL_RUNS="$CZB_RUNS/first_stage_component_controls"
for ARM in plain rank weight full static_rank scores_only no_moments mean_only; do
  for SEED in 3 42; do
    CUDA_VISIBLE_DEVICES=0 python "$EXP/fair_component_attribution/train.py" --arm "$ARM" \
      --seed "$SEED" --output-dir "$CONTROL_RUNS/$ARM/seed$SEED"
  done
done
```

For the retrospective sequence, the list of required original study folders is in `STAGES` and `PAIR_CONTROLS` in [component_records.py](tools/component_records.py). Place their original seed folders and committed metrics/checkpoints under `$CZB_RUNS/I2MOE_test333_<study>/formal/<method>`. Reading them is necessary to reproduce the historical contrasts. The raw replayer uses four independent, contiguous partitions per seed, preserving the original batch of 128 and the final partial batch.

```bash
ANALYSIS="$CZB_RUNS/component_attribution"
python tools/component_records.py --original "$CZB_RUNS" --controls "$CONTROL_RUNS" --output "$ANALYSIS"
PIDS=()
for GPU in 0 1 2 3 4 5 6 7; do
  SEED=3
  if (( GPU >= 4 )); then SEED=42; fi
  CUDA_VISIBLE_DEVICES="$GPU" python tools/component_replay.py --original "$CZB_RUNS" --controls "$CONTROL_RUNS" \
    --lock "$ANALYSIS/lock.json" --output "$ANALYSIS/raw" --seed "$SEED" --shard "$((GPU%4))" &
  PIDS+=("$!")
done
for PID in "${PIDS[@]}"; do wait "$PID" || exit 1; done
python3 tools/component_report.py --private "$ANALYSIS"
```
