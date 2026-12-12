"""Check the archived 16-model comparison from public, aggregate window counts (no model weights needed)."""
from __future__ import annotations

import csv
from collections import defaultdict
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (3, 42)
SITES = {"xiehe": (166079, 3471), "qilu": (106983, 4946), "tiantan": (325755, 4283),
         "chifeng": (46053, 440), "xian": (219711, 504)}
MODELS = {
    "eegnet": "EEGNet", "tcnet_eeg": "TCNet", "actnet_s": "ACTNet-S",
    "transformer_eeg": "EEG Transformer", "reve_base": "REVE Base",
    "resnet50": "ResNet-50", "densenet121": "DenseNet-121",
    "mobilenet_v3_large": "MobileNetV3-L", "efficientnet_v2_s": "EfficientNetV2-S",
    "convnext_large": "ConvNeXt-L", "vit_b_16_eeg": "ViT-B/16",
    "efficientvit_m4": "EfficientViT-M4", "efficientvim_m1": "EfficientViM-M1",
    "i2moe9e": "I2MOE9E", "baseline": "Six-expert baseline",
    "fresh_both": r"\textbf{Ours}",
}
ARCHIVED = ("resnet50", "densenet121", "mobilenet_v3_large", "efficientnet_v2_s", "convnext_large")
PAIRED = ("baseline", "fresh_both")


def read_csv(name: str) -> list[dict]:
    with (ROOT / "results" / name).open() as stream:
        return list(csv.DictReader(stream))


def checked_f1(row: dict, site: str) -> float:
    tp, fp, fn, tn = (int(row[k]) for k in ("tp", "fp", "fn", "tn"))
    if min(tp, fp, fn, tn) < 0 or (tp + fp + fn + tn, tp + fn) != SITES[site]:
        raise ValueError(f"Inconsistent cohort for {site}: {row}")
    f1 = 2 * tp / (2 * tp + fp + fn)
    if not isclose(f1, float(row["f1"]), rel_tol=1e-12):
        raise ValueError(f"Inconsistent F1: {row}")
    return 100 * f1


def verify_archive() -> None:
    histories = defaultdict(list)
    for row in read_csv("benchmark_validation.csv"):
        checked_f1(row, "xiehe")
        threshold = float(row["threshold"])
        if not any(isclose(threshold, i / 20) for i in range(1, 20)):
            raise ValueError(f"Unexpected source threshold: {row}")
        histories[row["protocol"], row["model"], int(row["seed"])].append(row)

    selected = {}
    protocols = {"source_f1_19": MODELS, "external_ap19": ARCHIVED}
    expected = {(p, m, s) for p, models in protocols.items() for m in models for s in SEEDS}
    if histories.keys() != expected:
        raise ValueError("Unexpected source histories")
    for (protocol, model, seed), rows in histories.items():
        if [int(r["epoch"]) for r in rows] != list(range(1, 21)):
            raise ValueError(f"Incomplete epoch history for {model}, seed {seed}")
        metric = "auprc" if protocol == "external_ap19" else "f1"
        selected[protocol, model, seed] = max(rows, key=lambda r: float(r[metric]))

    operating_points = {(m, s): selected["external_ap19", m, s] for m in ARCHIVED for s in SEEDS}
    for row in read_csv("selected.csv"):
        if row["method"] in PAIRED:
            operating_points[row["method"], int(row["seed"])] = row

    transfer = {}
    for name, field in (("benchmark_external.csv", "model"), ("external_sites.csv", "method")):
        for row in read_csv(name):
            method, seed, site = row[field], int(row["seed"]), row["site"]
            source_row = operating_points[method, seed]
            if (int(row["epoch"]) != int(source_row["epoch"]) or
                    not isclose(float(row["threshold"]), float(source_row["threshold"]))):
                raise ValueError(f"External operating point differs from Xiehe: {row}")
            key = (method, seed, site)
            if key in transfer or site == "xiehe":
                raise ValueError(f"Unexpected external entry: {key}")
            transfer[key] = checked_f1(row, site)

    expected_sites = {(m, s, h) for m, s in operating_points for h in SITES if h != "xiehe"}
    if set(transfer) != expected_sites:
        raise ValueError("Incomplete archived hospital coverage")


if __name__ == "__main__":
    verify_archive()
    print("Verified the archived 16-model comparison.")
