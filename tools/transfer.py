"""Check the five-hospital aggregate records and build the two benchmark tables."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "transfer"
SITES = ("xian", "qilu", "tiantan", "chifeng")
VIEWS = ("full", "unique", "record")
PAIR = (3, 42)
FIVE = (0, 1, 2, 3, 42)
F1_MODELS = ("baseline", "fresh_both")
COHORTS = {"xian": (219711, 504), "qilu": (106983, 4946),
           "tiantan": (325755, 4283), "chifeng": (46053, 440)}


def read(name: str) -> list[dict]:
    with (DATA / (name + ".csv")).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def check(value: bool, context: object) -> None:
    if not value:
        raise ValueError(f"Benchmark mismatch at {context}")


def same(x: object, y: object) -> bool:
    return isclose(float(x), float(y), rel_tol=1e-12, abs_tol=1e-12)


def seeds(model: str) -> tuple:
    if model in F1_MODELS:
        return PAIR
    return (1, 3, 42) if model == "reve_base" else FIVE


def budget(model: str) -> int:
    return 20 if model in (*F1_MODELS, "i2moe9e") else 30


def cohort(view: str, site: str) -> tuple:
    if view != "full":
        if site == "xian":
            return 219521, 504
        if site == "chifeng":
            return (45793, 336) if view == "record" else (45827, 351)
    return COHORTS[site]


def select(models: dict) -> tuple[dict, dict]:
    runs = defaultdict(list)
    for r in read("xiehe_epochs"):
        key = (r["model"], int(r["seed"]))
        tp, fp = int(r["tp"]), int(r["fp"])
        check(0 <= tp <= 3471 and 0 <= fp <= 162608, key)
        check(same(2 * tp / (3471 + tp + fp), r["f1"]), key)
        check(any(same(r["threshold"], i / 20) for i in range(1, 20)), key)
        check(all(0 <= float(r[k]) <= 1 for k in ("auroc", "ap")), key)
        runs[key].append(r)
    check(set(runs) == {(m, s) for m in models for s in seeds(m)}, "seed roster")
    common, transfer = {}, {}
    for (m, s), rows in runs.items():
        check([int(r["epoch"]) for r in rows] == list(range(1, budget(m) + 1)), (m, s))
        if s in PAIR:
            common[m, s] = max(rows[:20], key=lambda r: float(r["f1"]))
        transfer[m, s] = (common[m, s] if m in F1_MODELS else
                          max(rows, key=lambda r: (float(r["ap"]), int(r["epoch"]))))
    check(len(common) == 84 and len(transfer) == 202, "checkpoint roster")
    return common, transfer


def external(selected: dict) -> dict:
    data = {}
    for r in read("external"):
        m, s, v, h = r["model"], int(r["seed"]), r["view"], r["site"]
        key = m, s, v, h
        check(key not in data and h in SITES and v in VIEWS, key)
        source = selected[m, s]
        metric = "f1" if m in F1_MODELS else "auprc"
        check(r["selection"] == f"best_xiehe_{metric}_grid19" and int(r["epochs"]) == budget(m), key)
        for k, field in [("epoch", "epoch"), ("threshold", "threshold"), ("source_f1", "f1"),
                         ("source_auroc", "auroc"), ("xiehe_ap", "ap")]:
            check(same(r[k], source[field]), (key, k))
        n, pos = cohort(v, h)
        tp, fp, fn, tn = [int(r[k]) for k in ("tp", "fp", "fn", "tn")]
        check((int(r["windows"]), int(r["positives"])) == (n, pos), key)
        check(tp + fn == pos and fp + tn == n - pos and min(tp, fp, fn, tn) >= 0, key)
        counts = dict(f1=2 * tp / (tp + fp + pos), precision=tp / max(1, tp + fp),
                      recall=tp / pos, specificity=tn / (tn + fp), accuracy=(tp + tn) / n)
        check(all(same(value, r[k]) for k, value in counts.items()), key)
        check(all(0 <= float(r[k]) <= 1 for k in ("auroc", "auprc")), key)
        data[key] = r
    check(len(data) == 3 * 808, "external coverage")
    for (m, s), h in product(selected, SITES):
        a, b, c = [data[m, s, v, h] for v in VIEWS]
        for x, y in ((a, b), (b, c)):
            check(all(int(x[k]) >= int(y[k]) for k in ("tp", "fp", "fn", "tn")), (m, s, h))
            if x["windows"] == y["windows"]:
                check(all(x[k] == y[k] for k in x if k != "view"), (m, s, h))
    overlap = read("training_overlap")
    check(len(overlap) == len(selected) and {(r["model"], int(r["seed"])) for r in overlap}
          == set(selected), "overlap coverage")
    for r in overlap:
        key = r["model"], int(r["seed"])
        check(r["epoch"] == selected[key]["epoch"], key)
        n, p = int(r["sampled_matches"]), int(r["sampled_external_positives"])
        check(0 <= p <= 89 and 0 <= n - p <= 137, key)
    return data


def summary(name: str, models: dict, data: dict) -> dict:
    out = {}
    for r in read(name):
        m, v, h = r["model"], r["view"], r["site"]
        key = m, v, h
        check(m in models and h in (*SITES, "macro4") and v in VIEWS and key not in out, key)
        group = PAIR if name == "paired" else seeds(m)
        sites = SITES if h == "macro4" else (h,)
        check(tuple(map(int, r["seeds"].split())) == group and int(r["n_seeds"]) == len(group), key)
        check(r["selection"] == data[m, group[0], v, sites[0]]["selection"] and int(r["epochs"]) == budget(m), key)
        for metric in ("f1", "auroc", "auprc"):
            values = [mean(float(data[m, s, v, site][metric]) for site in sites) for s in group]
            check(same(mean(values), r[metric]) and same(stdev(values), r[metric + "_sd"]), (name, key, metric))
        out[key] = r
    check(len(out) == 42 * 3 * 5, name)
    return out


def typeset(models: dict, common: dict, transfer: dict, paired: dict) -> dict:
    source, target = {}, {}
    for m in models:
        source[m], target[m] = [], []
        for k in ("f1", "auroc"):
            source[m].append(mean(float(common[m, s][k]) for s in PAIR))
            target[m].append(mean(float(transfer[m, s][k]) for s in PAIR))
        for k in ("f1", "auroc"):
            vals = [float(transfer[m, s][k]) for s in FIVE] if budget(m) == 30 and seeds(m) == FIVE else []
            source[m].append((mean(vals), stdev(vals)) if vals else None)
        for h in (*SITES, "macro4"):
            target[m].extend(float(paired[m, "record", h][k]) for k in ("f1", "auroc"))

    def number(x: object) -> float:
        return x[0] if isinstance(x, tuple) else x

    def fields(mapping: dict, model: str, tex: bool) -> list:
        result = []
        for i, x in enumerate(mapping[model]):
            if x is None:
                result.append("---" if tex else "—")
                continue
            value = f"{100 * number(x):.2f}"
            if isinstance(x, tuple):
                value += (r" \(\pm\) " if tex else " ± ") + f"{100 * x[1]:.2f}"
            if number(x) == max(number(row[i]) for row in mapping.values() if row[i] is not None):
                value = r"\textbf{" + value + "}" if tex else "**" + value + "**"
            result.append(value)
        return result

    output = {}
    for name, mapping, width in [("source", source, 6), ("transfer", target, 13)]:
        lines, family = ["\\newcommand{\\" + name + "rows}{%"], None
        for m, meta in models.items():
            if family != meta["family"]:
                family = meta["family"]
                lines += [r"\midrule", rf"\multicolumn{{{width}}}{{@{{}}l}}{{\textit{{{family}}}}}\\"]
            row = [meta["label"]]
            if name == "source":
                row.append(r"\citep{" + meta["citation"] + "}")
            lines.append(" & ".join(row + fields(mapping, m, True)) + r" \\")
        lines.append("}")
        output[ROOT / "paper" / (name + "_rows.tex")] = "\n".join(lines) + "\n"

    md = ["# Five-hospital EEG benchmark", "",
          "[Paper](../../paper/main.pdf) · [Protocol and files](README.md) · [Xiehe validation](#xiehe-validation)", "",
          "## Transfer at fixed Xiehe operating points", "",
          "Each cell gives **F1 / AUROC** in percent, averaged over seeds 3 and 42. "
          "The source column uses the actual checkpoint transferred to all four sites. "
          "The two six-expert models select on Xiehe F1. Other configurations select on Xiehe average precision (AP). "
          "Xi’an is deduplicated and the overlapping Chifeng recording directory is excluded. "
          "The final column weights hospitals equally. Bold indicates the highest unrounded mean for each metric.", "",
          "| Configuration | Selection | Xiehe | Xi’an | Qilu | Tiantan | Chifeng | Four-site mean |",
          "|:--|:--|--:|--:|--:|--:|--:|--:|"]

    def label(m: str) -> str:
        return models[m]["label"].replace("*", r"\*") + (" (probe)" if m.startswith("probe_") else "")

    for m in sorted(models, key=lambda x: -target[x][-2]):
        vals = fields(target, m, False)
        cols = [label(m), f"{budget(m)} ep. " + ("F1" if m in F1_MODELS else "AP")]
        cols.extend(" / ".join(vals[i:i+2]) for i in range(0, len(vals), 2))
        md.append("| " + " | ".join(cols) + " |")
    md += ["", "## Xiehe validation", "",
           "Each column pair shares a checkpoint within a seed. The first uses seeds 3 and 42 and maximum F1 "
           "in the first 20 epochs. The second uses five complete 30-epoch runs selected by AP "
           "(mean ± sample SD). Asterisks indicate local variants. Dashes indicate incomplete coverage.", "",
           "| Configuration | F1 · 20 | AUROC · 20 | F1 · 30 | AUROC · 30 |",
           "|:--|--:|--:|--:|--:|"]
    for m in models:
        md.append("| " + " | ".join([label(m), *fields(source, m, False)]) + " |")
    output[DATA / "tables.md"] = "\n".join(md) + "\n"
    return output


def weighting(data: dict, models: dict) -> str:
    """Omit one hospital after fitting or pool counts within each seed."""
    def score(model: str, seed: int, skip: str) -> float:
        rows = [data[model, seed, "record", h] for h in SITES if h != skip]
        if skip != "pool":
            return mean(float(row["f1"]) for row in rows)
        tp, fp, fn = [sum(int(row[k]) for row in rows) for k in ("tp", "fp", "fn")]
        return 2 * tp / (2 * tp + fp + fn)

    lines = []
    for skip, label in zip(("", *SITES, "pool"), ("All four", "Omit Xi'an", "Omit Qilu",
                                                  "Omit Tiantan", "Omit Chifeng", "Pool counts")):
        values = {m: mean(score(m, s, skip) for s in PAIR) for m in models}
        check(max(values, key=values.get) == "fresh_both", skip)
        if skip in SITES:
            for s in PAIR:
                check(max(models, key=lambda m: score(m, s, skip)) == "fresh_both", (s, skip))
        metrics = [values[m] for m in ("fresh_both", "baseline", "i2moe9e", "densenet121")]
        lines.append(label + " & " + " & ".join(f"{100*x:.2f}" for x in metrics) + r" \\")
    return "\n".join([r"\newcommand{\WeightingRows}{%", *lines, "}", ""])


def verify(write: bool = False) -> None:
    models = {r["model"]: r for r in read("models")}
    check(len(models) == 42, "model roster")
    common, selected = select(models)
    data = external(selected)
    paired = summary("paired", models, data)
    summary("all_seeds", models, data)
    outputs = typeset(models, common, selected, paired)
    outputs[ROOT / "paper" / "weighting_rows.tex"] = weighting(data, models)
    for path, content in outputs.items():
        if write:
            path.write_text(content, encoding="utf-8")
        else:
            check(path.read_text(encoding="utf-8") == content, path.name)
    print("Verified 42 configurations, 202 transfer checkpoints, 808 evaluations and three scoring views.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Update both LaTeX tables and the Markdown tables")
    verify(parser.parse_args().write)
