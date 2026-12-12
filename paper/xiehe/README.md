# Model Selection and Transfer in the Xiehe EEG Benchmark

[ICML 2027 preprint (PDF)](main.pdf) · [Main table, page 2](main.pdf#page=2) · [LaTeX](main.tex) · [BibTeX](references.bib) · [Original study](../main.pdf)

We compared 42 model configurations on the same 166,079 Xiehe EEG validation windows (3,471 positives). **CAD-MOE scored 72.03% F1 and 98.44% AUROC** on the common two-seed comparison. In the separate five-seed sweep, **EfficientNetV2-S scored 65.72% F1 and 97.19% AUROC**. These two protocols overlap in seeds and epochs. Compare models within a column.

## Table 1. Xiehe validation results

All entries are percentages. F1 measures the positive class. AUC denotes the area under the ROC curve (AUROC), measured at the same epoch as F1. Model links identify the cited work. The numbers are from the Xiehe experiments.

- **20 epochs** uses seeds 3 and 42. Select the highest F1 over epochs 1–20 and 19 thresholds from 0.05 to 0.95. Keep the earlier epoch on ties. This reproduces the original paper’s architecture comparison, including its 19-threshold grid.
- **30 epochs** uses seeds 0, 1, 2, 3 and 42. Select the epoch of highest average precision (AP), keeping the later epoch on ties. Choose the highest F1 on the same threshold grid at that epoch. Values show the mean ± sample standard deviation across five seeds.
- **—** marks configurations without five complete 30-epoch runs. The three regional models have 20-epoch schedules. The earlier REVE Base fine-tuning study has three complete 30-epoch seeds. Its frozen variant is evaluated separately.

| Configuration | F1 · 20 epochs | AUROC · 20 epochs | F1 · 30 epochs | AUROC · 30 epochs |
|:---|---:|---:|---:|---:|
| **Regional expert models** | | | | |
| [CAD-MOE (full)](https://github.com/xiaobri/CAD-MOE/tree/5a2989f) | **72.03** | **98.44** | — | — |
| [I2MOE9E](https://github.com/xiaobri/CAD-MOE/tree/5a2989f) | 70.13 | 97.77 | — | — |
| [Six-expert baseline](https://github.com/xiaobri/CAD-MOE/tree/5a2989f) | 69.64 | 97.77 | — | — |
| **ImageNet backbones adapted to EEG** | | | | |
| [EfficientNetV2-S](https://proceedings.mlr.press/v139/tan21a.html) | 64.68 | 96.61 | **65.72 ± 0.85** | **97.19 ± 0.16** |
| [ResNet-50](https://doi.org/10.1109/CVPR.2016.90) | 64.96 | 96.03 | 65.59 ± 1.01 | 96.49 ± 0.38 |
| [LowFormer-E2](https://doi.org/10.1007/s11263-026-02873-5) | 64.35 | 96.83 | 64.16 ± 1.14 | 96.90 ± 0.24 |
| [MobileNetV3-L](https://doi.org/10.1109/ICCV.2019.00140) | 62.07 | 95.48 | 63.60 ± 0.63 | 96.13 ± 0.31 |
| [DenseNet-121](https://doi.org/10.1109/CVPR.2017.243) | 63.37 | 96.46 | 63.04 ± 0.96 | 96.94 ± 0.32 |
| [LSNet-B](https://doi.org/10.1109/CVPR52734.2025.00908) | 60.32 | 93.73 | 62.43 ± 1.14 | 95.33 ± 0.74 |
| [EfficientViM-M1](https://doi.org/10.1109/CVPR52734.2025.01390) | 55.48 | 93.81 | 58.57 ± 0.64 | 94.70 ± 0.48 |
| [CPUBone-B2](https://arxiv.org/abs/2603.26425) | 55.22 | 93.94 | 54.47 ± 6.32 | 94.57 ± 1.47 |
| [EfficientViT-M4](https://doi.org/10.1109/CVPR52729.2023.01386) | 49.50 | 91.54 | 49.46 ± 1.41 | 91.99 ± 0.50 |
| [ViT-B/16](https://openreview.net/forum?id=YicbFdNTTy) | 13.64 | 73.27 | 16.75 ± 6.86 | 82.13 ± 8.14 |
| [ConvNeXt-L](https://doi.org/10.1109/CVPR52688.2022.01167) | 4.10 | 47.02 | 4.11 ± 0.03 | 60.06 ± 8.06 |
| **EEG and time-series classifiers trained from scratch** | | | | |
| [TCFormer](https://doi.org/10.1038/s41598-025-16219-7) | 32.99 | 88.38 | 36.61 ± 1.35 | 89.62 ± 0.64 |
| [EEGNet](https://doi.org/10.1088/1741-2552/aace8c) | 33.58 | 89.51 | 36.29 ± 1.06 | 89.99 ± 0.55 |
| [TCNet\*](https://doi.org/10.1109/SMC42975.2020.9283028) | 28.37 | 86.60 | 31.49 ± 2.29 | 87.28 ± 0.68 |
| [LERD](https://proceedings.mlr.press/v306/feng26b.html) | 27.57 | 87.23 | 30.88 ± 2.02 | 88.54 ± 0.50 |
| [SoftShape](https://proceedings.mlr.press/v267/liu25ar.html) | 26.84 | 87.09 | 29.60 ± 1.89 | 88.22 ± 0.61 |
| [BioFormer](https://proceedings.mlr.press/v306/du26f.html) | 20.23 | 72.37 | 28.28 ± 5.76 | 81.71 ± 3.24 |
| [InvConv](https://proceedings.mlr.press/v267/germain25a.html) | 15.25 | 78.37 | 16.04 ± 0.49 | 79.75 ± 0.44 |
| [EEG Transformer\*](https://papers.nips.cc/paper/7181-attention-is-all-you-need) | 14.12 | 77.60 | 14.76 ± 0.87 | 78.71 ± 0.84 |
| [ACTNet-S\*](https://doi.org/10.21437/Interspeech.2020-3015) | 5.81 | 62.37 | 4.71 ± 1.21 | 63.47 ± 0.55 |
| [MedGNN](https://doi.org/10.1145/3696410.3714514) | 5.33 | 51.88 | 4.12 ± 0.03 | 59.96 ± 7.30 |
| [Medformer](https://doi.org/10.52202/079017-1145) | 4.13 | 48.89 | 4.10 ± 0.00 | 53.93 ± 2.32 |
| **Fine-tuned EEG encoders** | | | | |
| [BrainPro](https://openreview.net/forum?id=wrHWTrf4Uv) | 44.04 | 93.32 | 47.80 ± 4.42 | 93.86 ± 0.99 |
| [ELM](https://proceedings.mlr.press/v267/gijsen25a.html) | 34.79 | 89.51 | 43.29 ± 3.26 | 91.48 ± 1.32 |
| [CBraMod](https://openreview.net/forum?id=NPNUHgHF2w) | 40.79 | 91.90 | 39.89 ± 1.82 | 92.19 ± 0.68 |
| [LaBraM](https://openreview.net/forum?id=QzTpTRVtrP) | 31.93 | 90.19 | 38.32 ± 4.67 | 91.69 ± 1.28 |
| [LEAF-Instruct](https://arxiv.org/abs/2509.24302) | 25.72 | 87.98 | 28.26 ± 1.21 | 88.64 ± 0.40 |
| [LEAF-Pretrain](https://arxiv.org/abs/2509.24302) | 17.08 | 82.65 | 20.97 ± 1.43 | 84.47 ± 1.59 |
| [REVE Base](https://doi.org/10.52202/085713-0760) | 24.85 | 75.19 | — | — |
| **Frozen encoders with linear readouts** | | | | |
| [ST-EEGFormer-S](https://openreview.net/forum?id=5Xwm8e6vbh) | 31.29 | 84.27 | 31.55 ± 0.83 | 84.52 ± 0.08 |
| [EEGPT](https://doi.org/10.52202/079017-1239) | 23.09 | 86.94 | 25.22 ± 0.70 | 87.35 ± 0.17 |
| [BSR-VideoMAE-AS](https://proceedings.mlr.press/v306/wang26bt.html) | 22.88 | 83.77 | 24.54 ± 1.25 | 84.24 ± 0.15 |
| [CBraMod](https://openreview.net/forum?id=NPNUHgHF2w) | 23.47 | 83.99 | 24.08 ± 0.29 | 84.23 ± 0.05 |
| [ELM](https://proceedings.mlr.press/v267/gijsen25a.html) | 22.74 | 84.94 | 23.89 ± 0.56 | 85.63 ± 0.22 |
| [BrainPro](https://openreview.net/forum?id=wrHWTrf4Uv) | 22.45 | 79.45 | 23.47 ± 0.52 | 79.94 ± 0.13 |
| [REVE Base](https://doi.org/10.52202/085713-0760) | 21.14 | 83.84 | 21.90 ± 0.20 | 84.43 ± 0.06 |
| [LaBraM](https://openreview.net/forum?id=QzTpTRVtrP) | 16.01 | 81.21 | 16.36 ± 0.31 | 81.45 ± 0.13 |
| [LEAF-Instruct](https://arxiv.org/abs/2509.24302) | 14.74 | 77.85 | 15.54 ± 0.52 | 78.30 ± 0.40 |
| [LEAF-Pretrain](https://arxiv.org/abs/2509.24302) | 8.64 | 69.46 | 10.21 ± 0.33 | 71.81 ± 0.43 |

\* TCNet, EEG Transformer and ACTNet-S are local variants. Their links identify related architectural work. Architecture citations and implementation details appear in the [paper](main.pdf).

## Interpretation

The common comparison adds 26 configurations to the [original 16 rows](../benchmark_rows.tex). CAD-MOE increases F1 by 2.39 percentage points and AUROC by 0.67 points over the strict six-expert baseline on the common grid. The original study also uses 99 thresholds in a separate component analysis, which yields a different baseline F1.

For six initializations with both adaptation modes, fine-tuned models achieved higher F1 and AUROC in all 30 seed pairs. Classifier heads, input processing and pooling can vary across configurations. [Figure 1](main.pdf#page=3) shows the differences for individual seeds.

The validation cohort guided model and threshold selection. Patient separation is unverified. The duplicate and group-name sensitivity checks are on [page 4](main.pdf#page=4). Only aggregate metrics are presented. Neither independent patient testing nor cross-hospital transfer can be inferred from this table.

## Build

This is a research preprint in the [ICML 2027 style](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip). The source uses the supplied bibliography style and author–year citations. The official style files are included. Run the following commands from the repository root.

```bash
cd paper/xiehe
tectonic main.tex
```
