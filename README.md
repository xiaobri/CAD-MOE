# Do EEG model rankings transfer across hospitals?

[ICML 2027 preprint](paper/main.pdf) · [All 42 configurations](results/transfer/tables.md) · [Results and protocol](results/transfer/) · [LaTeX](paper/main.tex) · [BibTeX](paper/references.bib) · [Reproduction guide](REPRODUCING.md)

[![Figure 1. A scatter plot compares Xiehe F1 with average F1 across four external hospitals. DenseNet-121 rises from fifth to first among image backbones.](paper/overview.png)](paper/overview.pdf)

**The overall ranking transfers better than some individual choices.** Across 42 configurations the Spearman correlation between Xiehe validation F1 and mean external F1 is 0.98. At Chifeng it falls to 0.63. Among the eleven image backbones, EfficientNetV2-S leads on Xiehe and trails DenseNet-121 by 3.89 points on the four-site average.

## Five seeds per configuration

We evaluated three regional expert models, eleven image backbones, eleven EEG or time-series classifiers trained from scratch, seven fine-tuned encoders and ten frozen probes. Each uses seeds **0, 1, 2, 3 and 42**, 30 epochs and 20,000 training draws per epoch. For each run we selected the checkpoint with the highest Xiehe validation average precision (AP), then fixed its validation F1 threshold across the four hospitals. Xiehe scores reflect model selection on that split.

The table shows six configurations discussed in the paper. Scores are percentages with sample SD across the five runs. Each external mean weights Xi’an, Qilu, Tiantan and Chifeng equally within a seed.

| Configuration | Xiehe F1 | Xiehe AUROC | Mean F1 | Mean AUROC | Mean AP |
|:--|--:|--:|--:|--:|--:|
| CAD-MOE (full) | **70.88 ± 0.64** | **98.51 ± 0.13** | **40.26 ± 1.04** | **90.76 ± 0.71** | **33.43 ± 0.31** |
| Six-expert baseline | 69.36 ± 0.28 | 97.91 ± 0.06 | 38.59 ± 0.69 | 88.37 ± 0.07 | 30.87 ± 0.38 |
| I2MOE9E | 69.37 ± 0.43 | 97.94 ± 0.13 | 37.99 ± 0.51 | 88.37 ± 0.11 | 30.58 ± 0.51 |
| DenseNet-121 | 63.04 ± 0.96 | 96.94 ± 0.32 | 34.84 ± 1.81 | 88.22 ± 1.40 | 29.87 ± 0.95 |
| ResNet-50 | 65.59 ± 1.01 | 96.49 ± 0.38 | 32.66 ± 1.71 | 86.41 ± 1.94 | 27.31 ± 1.73 |
| EfficientNetV2-S | 65.72 ± 0.85 | 97.19 ± 0.16 | 30.95 ± 1.28 | 87.38 ± 0.63 | 25.85 ± 1.05 |

[Table 1 with all models](results/transfer/tables.md#source-validation-and-four-site-means) · [Table 2 by hospital](results/transfer/tables.md#external-hospitals) · [Per-seed metrics](results/transfer/external.csv) · [Training audit](results/transfer/training_protocol.csv)

## What changes across hospitals?

- **Model choice.** CAD-MOE leads in F1 at Xi’an, Qilu and Chifeng. At Tiantan the six-expert baseline leads in all five paired runs against CAD-MOE. Its mean F1 is 41.97% versus 40.53%. Pooling windows across hospitals also puts the baseline first (48.88% versus 48.49%). [Ranking analysis](paper/stability.pdf) · [Selecting with four seeds](results/transfer/model_choice.csv)
- **Decision thresholds.** On the observed samples DenseNet-121 scores higher at Qilu than at Tiantan. Holding each site's recall and false-positive rate fixed and setting prevalence to 1% reverses the ordering. [Error rates](paper/burden.pdf)
- **Adaptation.** Fine-tuning improves four-site F1 in all 30 matched encoder–seed pairs. At Chifeng, ELM loses F1 in every seed. At Xi’an, LEAF-Instruct does too. REVE uses different normalization across the two training procedures and is analyzed separately. [Paired changes](paper/adaptation.pdf)
- **Recording sensitivity.** CAD-MOE gains 1.67 F1 points on average over the six-expert baseline. The central 95% of 10,000 paired recording resamples spans 0.21 to 3.33 points. These draws keep trained models and hospitals fixed. [Paired differences](paper/uncertainty.pdf) · [Stability of the top five](paper/rank_stability.pdf) · [All ranks](paper/site_ranks.pdf)

## Why exclude a recording?

One Chifeng recording directory contains 226 exact matches to Xiehe training windows, including 89 Chifeng positives. Five matched labels disagree. We removed the entire directory and 190 redundant negative copies from Xi’an for the primary comparison.

| Scoring view | Windows | Chifeng CAD-MOE F1 / AUROC | Four-site CAD-MOE F1 / AUROC |
|:--|--:|--:|--:|
| Original manifests | 698,502 | 43.95 / 94.50 | 45.01 / 91.17 |
| Remove exact matches and redundant copies | 698,086 | 28.65 / 93.14 | 41.19 / 90.83 |
| **Exclude affected directory and redundant copies** | **698,052** | **24.94 / 92.84** | **40.26 / 90.76** |

The exclusions also change case mix. The scores describe binary window classification. Available identifiers cannot establish patient independence or clinical utility.

## Training history

We verified 193 existing runs, continued the 15 regional runs from epoch 20 to 30, and reran REVE Base for seeds 0 and 2. After numerical failures these two runs required 3,783 and 2,833 FP32 batch retries, respectively. Both results are included. The common training budget leaves differences in pretraining, numerical precision, auxiliary losses and compute.

## Model and reproducibility

CAD-MOE combines five frozen regional representations and a global Transformer expert. It learns temporal pooling and a correction from past negative windows in the same training acquisition group. Inference uses the current EEG window. The appendix documents the [architecture](paper/method.tex), [component ablations](paper/component_attribution.tex) and [temporal control](paper/time_control.tex). Those historical controls retain their original 99-threshold grid and full external manifests where applicable.

- [Six-expert core](source/I2MOE6_F1) · [Paired baseline](source/I2MOE/test333/strict_baseline_20261115) · [Full training method](source/I2MOE/test333/fair_refreshed_pairs_20261120)
- [Source epoch summaries](results/transfer/xiehe_epochs.csv) · [Per-seed site metrics](results/transfer/external.csv) · [Training overlap](results/transfer/training_overlap.csv)
- [Data dictionary and exclusions](results/transfer/README.md) · [Input adapters and verification](paper/adapters.tex)

Run `python3 tools/verify_results.py` to check the released aggregates and rebuild the numerical comparisons in memory. The public files contain no per-window predictions, private manifests, EEG recordings or model weights. The manuscript is a preprint prepared in the [ICML 2027 style](https://icml.cc/Conferences/2027/AuthorInstructions).
