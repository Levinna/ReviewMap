#!/usr/bin/env python3
"""Render Figure 3 from the saved agreement metrics.

Run from the repository root:
  python3 scripts/plot_attribute_agreement.py \
    --summary Data/main/aggregation/summary.json --output-dir local_runs/figure3

Requires matplotlib. No model inference or metric recomputation is performed.
Coefficients, sample sizes, category order and rendered artist coordinates are
recorded in an optional JSON audit. Mean points stay at category centers; only
individual coefficients receive deterministic horizontal jitter.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIELDS = ("code", "claim_relevant", "standard_relevant", "grounded")
FIELD_LABELS = ("Act\n(ASM/CAL/FLAG)", "P1\n(claim_relevant)",
                "P2\n(standard_relevant)", "Grounding\n(CAL only)")
MODELS = ("qwen", "nemotron", "gemma")
PAIRS = ("qwen-nemotron", "qwen-gemma", "nemotron-gemma")
JITTER = (-0.10, 0.0, 0.10)
COLORS = {"intra": "#1f77b4", "inter": "#d62728"}
BANDS = ((0.0, 0.2, "#fff5f0"), (0.2, 0.4, "#fee0d2"),
         (0.4, 0.6, "#fcbba1"), (0.6, 0.8, "#fb6a4a"),
         (0.8, 1.0, "#cb181d"))

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def render(summary, output_dir, column_width_pt=218.269):
    output_dir.mkdir(parents=True, exist_ok=True)
    # Use a 1416:790 aspect ratio and a compact native canvas so that text
    # remains readable when the figure is placed at manuscript column width.
    figure_width = 5.3
    figure_height = figure_width * 790 / 1416
    fig = plt.figure(figsize=(figure_width, figure_height))
    ax = fig.add_axes((0.13, 0.25, 0.84, 0.62))
    for lo, hi, color in BANDS:
        ax.axhspan(lo, hi, color=color, alpha=0.12, zorder=0)
    centers = list(range(len(FIELDS)))
    audit = {"fields": list(FIELDS), "field_labels": list(FIELD_LABELS),
             "mean_x": centers, "individual_horizontal_jitter": list(JITTER),
             "series": {}, "artist_coordinates_checked": True}
    for kind, order, marker, coefficient, label in [
        ("intra", MODELS, "o", "fleiss", "Intra: Fleiss $\\kappa$"),
        ("inter", PAIRS, "s", "cohen", "Inter: Cohen $\\kappa$")]:
        assert set(summary[kind]) == set(order)
        rows = []
        for model, offset in zip(order, JITTER):
            stats = [summary[kind][model][field] for field in FIELDS]
            assert all(item["statistic"] == coefficient for item in stats)
            values = [item["kappa"] for item in stats]
            assert all(value is not None and 0 <= value <= 1 for value in values)
            xs = [x + offset for x in centers]
            artist = ax.scatter(xs, values, marker=marker, s=16, alpha=0.45,
                                color=COLORS[kind], zorder=2, linewidths=0)
            rendered = artist.get_offsets().tolist()
            assert rendered == [[x, value] for x, value in zip(xs, values)]
            rows.append({"model_or_pair": model, "x": xs, "kappa": values,
                         "n": [item["n"] for item in stats],
                         "statistic": coefficient})
        means = [statistics.mean(row["kappa"][i] for row in rows) for i in centers]
        line, = ax.plot(centers, means, marker=marker, color=COLORS[kind],
                        linewidth=2.0, markersize=8.5, markeredgecolor="white",
                        markeredgewidth=1.2, label=label, zorder=3)
        assert list(line.get_xdata()) == centers
        assert list(line.get_ydata()) == means
        if kind == "inter":
            assert all(abs(means[i] - summary["mean_inter_kappa"][field]) < 1e-14
                       for i, field in enumerate(FIELDS))
        audit["series"][kind] = {"individuals": rows, "mean_kappa": means,
                                  "statistic": coefficient, "mean": "unweighted arithmetic mean"}
    ax.set_xticks(centers, FIELD_LABELS, fontsize=8.8)
    ax.tick_params(axis="y", labelsize=10)
    ax.set_ylabel("Agreement, $\\kappa$", fontsize=11)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([i / 5 for i in range(6)])
    ax.set_xlim(-0.4, len(FIELDS) - 0.6)
    ax.set_title("Agreement across acts and attributes", fontsize=12, pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=10,
              ncol=2, frameon=False, handlelength=2.4, columnspacing=1.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)
    fig.canvas.draw()
    # The fixed canvas preserves the intended aspect ratio. Check text bounds rather
    # than relying on tight cropping that can unexpectedly resize plot text.
    renderer = fig.canvas.get_renderer()
    text_artists = [ax.title, ax.yaxis.label, *ax.get_xticklabels(),
                    *ax.get_yticklabels(), *ax.get_legend().get_texts()]
    canvas = fig.bbox
    outside = []
    for artist in text_artists:
        box = artist.get_window_extent(renderer=renderer)
        if box.x0 < canvas.x0 or box.y0 < canvas.y0 or box.x1 > canvas.x1 or box.y1 > canvas.y1:
            outside.append(artist.get_text())
    assert not outside, ("Text outside figure canvas", outside)
    tick_boxes = [artist.get_window_extent(renderer=renderer) for artist in ax.get_xticklabels()]
    assert all(left.x1 < right.x0 for left, right in zip(tick_boxes, tick_boxes[1:])), "Overlapping category labels"
    audit["layout"] = {"figure_inches": [figure_width, figure_height],
                       "pdf_points": [72 * figure_width, 72 * figure_height],
                       "aspect_ratio": figure_width / figure_height,
                       "target_aspect_ratio": 1416 / 790,
                       "column_width_pt": column_width_pt,
                       "rendered_column_height_pt": column_width_pt * figure_height / figure_width,
                       "minimum_native_font_pt": 8.8,
                       "minimum_font_at_column_width_pt": 8.8 * column_width_pt / (72 * figure_width),
                       "all_text_inside_canvas": True}
    audit["layout"]["category_labels_do_not_overlap"] = True
    pdf, png = output_dir / "attribute_agreement.pdf", output_dir / "attribute_agreement.png"
    # Embed TrueType glyphs in the PDF without changing the plot's geometry.
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(pdf, metadata={"Title": "ReviewMap: agreement across acts and attributes",
                    "Creator": "ReviewMap figure renderer", "CreationDate": None, "ModDate": None})
    fig.savefig(png, dpi=300)
    plt.close(fig)
    audit["outputs"] = {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
                        for path in (pdf, png)}
    return audit

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--column-width-pt", type=float, default=218.269)
    args = parser.parse_args()
    result = render(json.loads(args.summary.read_text(encoding="utf-8")), args.output_dir, args.column_width_pt)
    result.update({"input_summary_sha256": sha256(args.summary),
                   "renderer_sha256": sha256(Path(__file__)),
                   "matplotlib_version": matplotlib.__version__})
    if args.audit:
        args.audit.parent.mkdir(parents=True, exist_ok=True)
        args.audit.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "mean_kappa": {k: v["mean_kappa"]
                       for k, v in result["series"].items()}, "layout": result["layout"]}, indent=2))

if __name__ == "__main__":
    main()
