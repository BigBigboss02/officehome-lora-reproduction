"""Audit archived OfficeHome runs and render the verified submission results."""

from __future__ import annotations

import csv
import io
import json
from statistics import mean

DOMAINS = ("Art", "Clipart", "Product", "Real-World")
COSINE_RANK8_ARMS = {
    "cosine_top2_ce": (2, 0.0),
    "cosine_top2_hierarchy": (2, 0.20),
}


def _write_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(value, encoding="utf-8")
    tmp.replace(path)


def _write_json(path, value):
    _write_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _write_csv(path, rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    _write_text(path, stream.getvalue())


def _latex_table(caption, label, headings, rows):
    def escape(value):
        mapping = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_",
                   "$": r"\$", "{": r"\{", "}": r"\}"}
        return "".join(mapping.get(char, char) for char in str(value))

    def line(cells):
        return " & ".join(escape(cell) for cell in cells) + r" \\"

    return "\n".join([
        r"\begin{table*}[t]",
        r"\caption{" + escape(caption) + "}",
        r"\label{tab:" + label + "}",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{l" + "r" * (len(headings) - 1) + "}",
        r"\hline",
        line(headings),
        r"\hline",
        *(line(row) for row in rows),
        r"\hline",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ])


def write_cosine_ablation_bundle(output_root, metrics):
    """Publish verified folds and average over domains with both arms complete."""
    labels = {
        method: f"Top-{top_k} {'hierarchical CE' if smoothing else 'CE'}"
        for method, (top_k, smoothing) in COSINE_RANK8_ARMS.items()
    }
    rows = sorted(metrics, key=lambda row: (row["target"], list(labels).index(row["method"])))
    by_fold = {(row["target"], row["method"]): row for row in rows}
    if len(by_fold) != len(rows):
        raise ValueError("Duplicate ablation fold")
    complete = [target for target in range(len(DOMAINS))
                if all((target, method) in by_fold for method in labels)]
    means = [{"method": method, "mean_accuracy": mean(by_fold[target, method]["accuracy"] for target in complete),
              "mean_cross_entropy": mean(by_fold[target, method]["cross_entropy"] for target in complete)}
             for method in labels] if complete else []
    paired = []
    candidate, reference = "cosine_top2_hierarchy", "cosine_top2_ce"
    for target in complete:
        a, b = by_fold[target, candidate], by_fold[target, reference]
        paired.append({"target": target, "domain": DOMAINS[target], "candidate": candidate,
                       "reference": reference, "accuracy_difference_pp": 100 * (a["accuracy"] - b["accuracy"]),
                       "cross_entropy_difference": a["cross_entropy"] - b["cross_entropy"]})
    _write_json(output_root / "submission_results.json", {
        "seed": 42, "completed_runs": len(rows), "matched_domains": [DOMAINS[target] for target in complete],
        "accuracy_unit": "fraction", "fold_results": rows, "matched_domain_means": means,
        "paired_differences": paired,
    })
    _write_csv(output_root / "submission_folds.csv", rows, (
        "method", "target", "domain", "accuracy", "cross_entropy", "source_updates", "total_parameters",
        "trainable_parameters", "training_seconds_excluding_validation", "validation_seconds", "evaluation_seconds",
        "final_classifier_sha256", "split_metadata_sha256", "checkpoint", "checkpoint_sha256",
    ))
    _write_csv(output_root / "paired_differences.csv", paired, (
        "target", "domain", "candidate", "reference", "accuracy_difference_pp", "cross_entropy_difference",
    ))
    table = "% Populates when both arms have completed in a domain.\n"
    if complete:
        table = _latex_table(
            "OfficeHome rank-8 cosine routing with a frozen OpenCLIP classifier, seed 42. "
            "Accuracy in percent, equally averaged over the completed domains shown.",
            "officehome-cosine-rank8", ("Method", *(DOMAINS[target] for target in complete), "Mean Acc.", "Mean CE"),
            [(labels[row["method"]], *(f"{100 * by_fold[target, row['method']]['accuracy']:.2f}" for target in complete),
              f"{100 * row['mean_accuracy']:.2f}", f"{row['mean_cross_entropy']:.4f}") for row in means],
        )
    _write_text(output_root / "submission_tables.tex", table)
