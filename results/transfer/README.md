# Five-hospital aggregate records

[Browse the two benchmark tables](tables.md) · [Read the paper](../../paper/main.pdf) · [Verifier](../../tools/transfer.py)

Seven GPU workers evaluated 198 Xiehe checkpoints on four hospitals, giving 792 new evaluations. The original two six-expert models contributed 16 verified archived evaluations. All 808 use Xiehe-selected thresholds. Recomputing three scoring views changes which predictions enter each metric. Each of the 808 evaluations contributes once per view.

| File | Rows | Unit |
|:--|--:|:--|
| [models.csv](models.csv) | 42 | Configuration key, display label, family and citation key in the [bibliography](../../paper/references.bib) |
| [xiehe_epochs.csv](xiehe_epochs.csv) | 5,970 | Configuration, seed and epoch. Best 19-grid cutoff, true and false positives, F1, AUROC and AP |
| [external.csv](external.csv) | 2,424 | View, configuration, seed and hospital, including selected source metrics, threshold, confusion counts and hospital scores |
| [paired.csv](paired.csv) | 630 | Seeds 3 and 42, each view and each hospital plus the four-site mean |
| [all_seeds.csv](all_seeds.csv) | 630 | Same summaries over all available complete seeds for each configuration |
| [training_overlap.csv](training_overlap.csv) | 202 | Distinct Chifeng matches encountered in downstream training up to the selected epoch |

## Selection and metrics

The positive class is the binary manifest target. Xiehe validation contains 3,471 positives and 162,608 negatives. Subtract TP and FP from those totals to get FN and TN. The score must be strictly greater than the selected cutoff. The grid runs from 0.05 through 0.95 in steps of 0.05, retaining the smaller threshold in a tie. File values use fractions. The manuscript reports percentages.

- **Source comparison.** For the two shared seeds, select highest validation F1 in epochs 1–20, using the earliest tied epoch. Separately, 38 configurations have five complete 30-epoch histories, selected by highest average precision (AP), with later epochs winning ties.
- **External comparison.** `fresh_both` is CAD-MOE, and `baseline` is its strict six-expert control. These two use the first rule. I2MOE9E uses maximum AP over 20 epochs. The other 39 use maximum AP over 30 epochs. Each seed uses its selected epoch's F1 threshold unchanged across hospitals. The source validation scores in the external table can therefore differ from either source-only comparison.
- **Seeds.** The two six-expert arms have seeds 3 and 42. Fine-tuned REVE Base has 1, 3 and 42. All others have 0, 1, 2, 3 and 42. Keys starting with `probe_` denote frozen encoders with independent linear heads. The 42 configurations include multiple adaptations of some architectures.
- **Aggregation.** F1 is 2TP / (2TP + FP + FN). AUROC uses continuous scores. The fields `ap`, `xiehe_ap` and `auprc` refer to average precision. For `macro4`, first average hospital metrics equally within each seed, then average across seeds. The SD is the sample standard deviation over those seed-level values. There is no prediction averaging across seeds.

## Hospital audit

| View | Xi’an | Qilu | Tiantan | Chifeng | Total |
|:--|--:|--:|--:|--:|--:|
| full | 219,711 (504) | 106,983 (4,946) | 325,755 (4,283) | 46,053 (440) | 698,502 (10,173) |
| unique | 219,521 (504) | 106,983 (4,946) | 325,755 (4,283) | 45,827 (351) | 698,086 (10,084) |
| record | 219,521 (504) | 106,983 (4,946) | 325,755 (4,283) | 45,793 (336) | 698,052 (10,069) |

Parentheses give positive windows. The main analysis uses `record`. SHA-256 covered the first 19 channels of each unscaled input in stored order, cropped or zero-padded to 2,000 samples as float32. Direct byte comparisons confirmed 226 Chifeng matches to the Xiehe training manifest. No exact matches were found between external hospitals or against Xiehe validation. The `unique` view omits the matches and retains the first copy of each Xi’an signal. The `record` view additionally excludes the remaining 34 windows from the affected Chifeng recording directory. It includes no patient-level exclusion guarantee. Neither view refits the models or changes the input statistics used during inference.

The sampling check counts distinct matches through each downstream checkpoint. `sampled_external_positives` uses Chifeng labels. `hash_verified` means the downstream sample sequence and batch order also matched the archived per-epoch hashes. `reconstructed` uses the original seeded sampler and training manifest. This audit cannot determine exposure during pretraining or frozen expert fitting.

## Scope of verification

Run `python3 tools/transfer.py` from the repository root. It selects the checkpoints again, checks counts, cutoffs, coverage and seed summaries, and verifies the paper tables and Markdown against the aggregates. Use `--write` to rebuild the table files. Independently recomputing AUROC and AP requires private score vectors. The [original study records](../external_sites.csv) use all windows and the original 99-point source grid. The earlier [batch-32 backbone results](../benchmark_external.csv) are separate from the current batch-128 benchmark.
