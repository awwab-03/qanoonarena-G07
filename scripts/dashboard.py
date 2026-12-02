"""Step 4 dashboard: compare the four versions on score, tokens, speed and wrong citations.

Reads only the unchanged files the evaluator wrote (results/*.csv and *.json, traces/*.jsonl)
and writes one self-contained HTML page with charts (mean over seeds, error bar = min..max
over the 3 seeds):

    python scripts/dashboard.py --group G07 --split dev --out report/dashboard.html
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.common import load_config  # noqa: E402
from harness.metrics import aggregate  # noqa: E402

ORDER = ["M0+A0", "M3+A0", "M0+A1", "M3+A1"]
LABEL = {"M0+A0": "V1 baseline", "M3+A0": "V2 memory", "M0+A1": "V3 training", "M3+A1": "V4 both"}


def load(group, split):
    data = defaultdict(dict)
    for fp in sorted((ROOT / "results").glob(f"{group}_*_{split}_s*.csv")):
        rows = list(csv.DictReader(open(fp, encoding="utf-8")))
        if rows:
            data[rows[0]["config"]][int(rows[0]["seed"])] = rows
    return data


def manifests(group, split):
    out = defaultdict(dict)
    for fp in sorted((ROOT / "results").glob(f"{group}_*_{split}_s*.json")):
        m = json.loads(fp.read_text())
        out[m["config"]][int(m["seed"])] = m
    return out


def fig_png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="G07")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--out", default="report/dashboard.html")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = load_config()
    w = cfg["scoring"]["weights"]
    data = load(a.group, a.split)
    mans = manifests(a.group, a.split)
    configs = [c for c in ORDER if c in data or c in mans]
    base_tok = None
    if "M0+A0" in data:
        base_tok = mean(aggregate(r, w)["tokens_per_turn"] for r in data["M0+A0"].values())

    metrics = ["score", "accuracy", "citation_f1", "abstain_f1", "memory_recall", "tokens_per_turn",
               "latency_p50_ms", "ungrounded_rate"]
    table = {}
    for c in configs:
        per_seed = [aggregate(rows, w, base_tok) for rows in data.get(c, {}).values()]
        if not per_seed:   # test split: no gold, only cost numbers from the manifests / preds
            per_seed = []
            for seed, m in mans[c].items():
                preds = [json.loads(l) for l in open(ROOT / "results" / f"{a.group}_{c}_{a.split}_s{seed}.pred.jsonl")]
                lat = sorted(p["latency_ms"] for p in preds)
                per_seed.append({"tokens_per_turn": mean(p["tokens_in"] + p["tokens_out"] for p in preds),
                                 "latency_p50_ms": lat[len(lat) // 2]})
        table[c] = {m: [s[m] for s in per_seed if m in s] for m in metrics}

    # wrong (ungrounded) citations caught by the cite_check monitor, from the traces
    caught = defaultdict(lambda: [0, 0])
    for fp in (ROOT / "traces").glob(f"{a.group}_*_{a.split}_s*.jsonl"):
        cfgid = fp.name.split("_")[1]
        for line in open(fp, encoding="utf-8"):
            s = json.loads(line)
            if s["name"] == "cite_check":
                caught[cfgid][0] += 1
                caught[cfgid][1] += int(s["attributes"].get("n_ungrounded", 0) or 0)

    for c in configs:
        n, k = caught.get(c, [0, 0])
        table[c]["dropped_per_100_turns"] = [100 * k / n] if n else [0]
    charts = []
    panels = [("score", "Composite score (0-100)"), ("tokens_per_turn", "Tokens per turn"),
              ("latency_p50_ms", "Median latency (ms)"), ("dropped_per_100_turns", "Wrong citations dropped by monitor / 100 turns")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    colors = ["#8c8c8c", "#2f6fb0", "#d08a2e", "#3a8f4a"]
    for ax, (m, title) in zip(axes, panels):
        vals = [table[c][m] for c in configs]
        means = [mean(v) if v else 0 for v in vals]
        lo = [mu - min(v) if v else 0 for mu, v in zip(means, vals)]
        hi = [max(v) - mu if v else 0 for mu, v in zip(means, vals)]
        ax.bar([LABEL[c] for c in configs], means, yerr=[lo, hi], capsize=4,
               color=colors[: len(configs)])
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=8, rotation=15)
        for i, mu in enumerate(means):
            ax.text(i, mu, f"{mu:.2f}" if mu < 10 else f"{mu:.0f}", ha="center", va="bottom", fontsize=8)
    charts.append(fig_png(fig))
    fig.savefig(Path(a.out).with_suffix("").as_posix() + "_overview.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    if any(table[c]["accuracy"] for c in configs):
        fig, ax = plt.subplots(figsize=(10, 3.4))
        sub = ["accuracy", "citation_f1", "abstain_f1", "memory_recall"]
        width = 0.2
        for i, c in enumerate(configs):
            ax.bar([j + i * width for j in range(len(sub))], [mean(table[c][m]) if table[c][m] else 0 for m in sub],
                   width, label=LABEL[c], color=colors[i])
        ax.set_xticks([j + 1.5 * width for j in range(len(sub))])
        ax.set_xticklabels(sub)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8, ncol=4)
        ax.set_title("Score components (mean of seeds)", fontsize=10)
        charts.append(fig_png(fig))
        fig.savefig(Path(a.out).with_suffix("").as_posix() + "_components.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

    rows_html = ""
    for c in configs:
        cells = "".join(
            f"<td>{mean(table[c][m]):.3f}</td>" if table[c][m] else "<td>-</td>" for m in metrics)
        n, k = caught.get(c, [0, 0])
        rows_html += (f"<tr><td><b>{c}</b> {LABEL[c]}</td>{cells}<td>{k} in {n} turns</td>"
                      f"<td>{len(table[c]['tokens_per_turn'])}</td></tr>")
    head = "".join(f"<th>{m}</th>" for m in metrics)
    imgs = "".join(f'<img src="data:image/png;base64,{c}" style="max-width:100%;margin:8px 0">' for c in charts)
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>G07 QanoonArena dashboard</title>
<style>body{{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:24px;color:#222;background:#fff}}
table{{border-collapse:collapse;font-size:13px}}td,th{{border:1px solid #ddd;padding:5px 8px;text-align:right}}
td:first-child{{text-align:left}}th{{background:#f3f3f3}}</style></head><body>
<h2>Group {a.group} - four versions on the <i>{a.split}</i> split</h2>
<p>M3 = timeline graph memory, A1 = QLoRA SFT. Mean over seeds {sorted({s for c in data.values() for s in c}) or sorted({s for c in mans.values() for s in c})};
error bars = min..max over seeds. Source: results/*.csv, *.json and traces/ written by harness.evaluate.</p>
{imgs}
<table><tr><th>version</th>{head}<th>citations dropped by monitor</th><th>seeds</th></tr>{rows_html}</table>
</body></html>"""
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(html)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
