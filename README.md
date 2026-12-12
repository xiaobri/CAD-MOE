# CAD-MOE · EEG classification across five hospitals

[ICML 2027 research preprint (PDF)](paper/main.pdf) · [All 42 configurations](results/transfer/tables.md) · [Aggregate results](results/transfer/) · [LaTeX](paper/main.tex) · [BibTeX](paper/references.bib) · [Reproduction guide](REPRODUCING.md)

[![Figure 1. Xiehe checkpoint selection, CAD-MOE scores across five hospitals and the 20.12-point change in Chifeng F1 after excluding one recording directory.](paper/overview.png)](paper/overview.pdf)

**How well do EEG classifiers transfer across hospitals?** We selected checkpoints and thresholds on 166,079 Xiehe validation windows and applied them unchanged to four external hospital manifests. The benchmark covers three regional expert models, eleven image backbones, eleven EEG and time-series classifiers trained from scratch, seven fine-tuned EEG encoders and ten frozen linear probes.

**CAD-MOE achieved 40.60% four-site mean F1 and 90.37% mean AUROC** in the recording-excluded comparison. Its Xiehe validation scores were 72.03% and 98.44%. Across the four hospitals, CAD-MOE ranked first in AUROC at each hospital and first in F1 at three. I2MOE9E had the highest Tiantan F1.

## Transfer at fixed Xiehe thresholds

Each cell gives **positive-class F1 / AUROC (%)**. Results average seeds 3 and 42. Each hospital has equal weight in the final column. These six rows are ordered by external mean F1. The Xiehe column uses the same checkpoints as the external columns.

| Configuration | Xiehe | Xi’an | Qilu | Tiantan | Chifeng | Four-site mean |
|:--|--:|--:|--:|--:|--:|--:|
| **CAD-MOE** | **72.03 / 98.44** | **31.44 / 77.24** | **63.77 / 93.81** | 41.57 / **97.39** | **25.61 / 93.04** | **40.60 / 90.37** |
| Six-expert baseline | 69.64 / 97.77 | 26.21 / 72.07 | 61.55 / 92.91 | 41.78 / 97.21 | 21.47 / 91.42 | 37.75 / 88.40 |
| I2MOE9E | 69.52 / 97.92 | 25.12 / 71.77 | 61.39 / 92.83 | **42.14** / 97.20 | 22.05 / 91.71 | 37.67 / 88.38 |
| DenseNet-121 | 63.27 / 96.98 | 23.38 / 70.37 | 58.36 / 93.06 | 40.94 / 96.95 | 16.49 / 91.51 | 34.79 / 87.98 |
| ResNet-50 | 64.93 / 96.13 | 19.90 / 74.47 | 57.44 / 90.78 | 38.78 / 96.12 | 7.83 / 78.11 | 30.99 / 84.87 |
| EfficientNetV2-S | 65.02 / 97.26 | 13.19 / 74.42 | 57.90 / 91.68 | 40.77 / 96.90 | 9.39 / 88.43 | 30.31 / 87.86 |

[Full transfer table](results/transfer/tables.md) · [Xiehe validation table](results/transfer/tables.md#xiehe-validation) · [Two-seed CSV](results/transfer/paired.csv) · [All available seeds](results/transfer/all_seeds.csv)

The two six-expert configurations use the highest Xiehe validation F1 over 20 epochs. The remaining 40 configurations use the available best average-precision checkpoints, over 20 epochs for I2MOE9E and 30 for the rest. All select a cutoff from the same 19 thresholds. The matched seeds do not remove this selection difference. In the separate five-seed comparison of 38 configurations, EfficientNetV2-S led Xiehe F1 (65.72%), while DenseNet-121 led external mean F1 (34.84%).

## Why the exclusion matters

We found 226 Chifeng windows identical to Xiehe training inputs after aligning the first 19 channels and 2,000 samples. These included 89 of 440 Chifeng positives. The matches came from a single recording directory containing 260 windows and 104 positives. Five matched pairs had conflicting labels. Xi’an contained 190 redundant negative copies. Both filtered views retain one instance per distinct Xi’an signal.

| Scoring view | Windows | Chifeng CAD-MOE F1 / AUROC | Four-site CAD-MOE F1 / AUROC |
|:--|--:|--:|--:|
| Original manifests | 698,502 | 45.73 / 94.65 | 45.63 / 90.77 |
| Remove exact matches and duplicate copies | 698,086 | 29.60 / 93.33 | 41.59 / 90.44 |
| **Exclude affected recording directory and duplicate copies** | **698,052** | **25.61 / 93.04** | **40.60 / 90.37** |

The exclusions are retrospective. Case mix changes with the exclusions, and the available identifiers cannot establish patient independence. Omitting Chifeng entirely gives a three-site mean F1 of 45.59% for CAD-MOE and 43.18% for the six-expert baseline. Two seeds support a descriptive comparison. Window-level results cannot establish clinical utility.

## Model and reproducibility

CAD-MOE combines five frozen regional representations and a global Transformer expert. It learns temporal pooling and a correction from past negative windows in the same training acquisition group. Inference uses the current EEG window. The appendix documents the [architecture](paper/method.tex), [component ablations](paper/component_attribution.tex) and [temporal control](paper/time_control.tex). Those historical controls retain their original 99-threshold grid and full external manifests where applicable.

- [Six-expert core](source/I2MOE6_F1) · [Paired baseline](source/I2MOE/test333/strict_baseline_20261115) · [Full training method](source/I2MOE/test333/fair_refreshed_pairs_20261120)
- [Source epoch summaries](results/transfer/xiehe_epochs.csv) · [Per-seed site metrics](results/transfer/external.csv) · [Training overlap](results/transfer/training_overlap.csv)
- [Data dictionary and exclusions](results/transfer/README.md) · [Input adapters and verification](paper/adapters.tex)

Run `python3 tools/verify_results.py` to check the released aggregates and rebuild the numerical comparisons in memory. The public files contain no per-window predictions, private manifests, EEG recordings or model weights. The manuscript is a preprint prepared in the [ICML 2027 style](https://icml.cc/Conferences/2027/AuthorInstructions).
