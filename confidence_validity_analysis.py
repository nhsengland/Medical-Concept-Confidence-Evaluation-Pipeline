"""Confidence validity: AUROC, calibration curve, high/low-conf quadrants."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

WORD_ARMS = ["conf_mean", "conf_last", "conf_first"]
CONCEPT_ARMS = ["conf_mean", "conf_min", "conf_last", "conf_first"]
N_BOOTSTRAP = 1000
SEED = 42


def _roc_auc_score(labels, scores):
    from sklearn.metrics import roc_auc_score

    return roc_auc_score(labels, scores)


def _mannwhitneyu(pos, neg, alternative="two-sided"):
    from scipy.stats import mannwhitneyu

    return mannwhitneyu(pos, neg, alternative=alternative)


def read_csv_skip_comments(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as f:
        body = [ln for ln in f if not ln.startswith("#")]
    return list(csv.DictReader(body))


def arm_labels_scores(rows: list[dict], arm: str) -> tuple[np.ndarray, np.ndarray]:
    labels: list[int] = []
    scores: list[float] = []
    for r in rows:
        v = r.get(arm, "")
        if v in ("", None):
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        labels.append(1 if str(r.get("is_correct", "")).lower() == "true" else 0)
        scores.append(fv)
    return np.array(labels), np.array(scores)


def bootstrap_ci(labels: np.ndarray, scores: np.ndarray) -> tuple[float | None, float | None]:
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(labels))
    boots: list[float] = []
    for _ in range(N_BOOTSTRAP):
        samp = rng.choice(idx, size=len(idx), replace=True)
        ls, ss = labels[samp], scores[samp]
        if len(set(ls.tolist())) < 2:
            continue
        boots.append(_roc_auc_score(ls, ss))
    if not boots:
        return None, None
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def analyse_arm(labels: np.ndarray, scores: np.ndarray) -> dict:
    res: dict = {
        "n": int(len(labels)),
        "n_correct": int(labels.sum()) if len(labels) else 0,
        "n_incorrect": int((labels == 0).sum()) if len(labels) else 0,
    }
    if len(labels) == 0 or len(set(labels.tolist())) < 2:
        res.update(
            {
                "auroc": None,
                "ci_low": None,
                "ci_high": None,
                "mwu_u": None,
                "mwu_p": None,
                "note": "single-class or empty",
            }
        )
        return res
    res["auroc"] = float(_roc_auc_score(labels, scores))
    lo, hi = bootstrap_ci(labels, scores)
    res["ci_low"], res["ci_high"] = lo, hi
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    try:
        u, p = _mannwhitneyu(pos, neg, alternative="two-sided")
        res["mwu_u"] = float(u)
        res["mwu_p"] = float(p)
    except ValueError:
        res["mwu_u"] = None
        res["mwu_p"] = None
    return res


def _bin_edges(scores: np.ndarray, n_bins: int, strategy: str) -> np.ndarray:
    """Bin edges over confidence.

    equalwidth — fixed [0, 1] width bins (default, easy to read but noisy when
    confidence is skewed toward 1.0).
    quantile   — equal-count bins via score quantiles (each bin holds ~the same
    number of points; reduces per-bin noise at small N, at the cost of
    uneven widths — annotate the ranges when reading the curve).
    """
    if strategy == "quantile" and len(scores) > 0:
        qs = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(scores, qs))
        if len(edges) < 2:
            edges = np.array([0.0, 1.0])
        return edges
    return np.linspace(0.0, 1.0, n_bins + 1)


def calibration_bins(
    rows: list[dict],
    arm: str = "conf_mean",
    n_bins: int = 10,
    strategy: str = "equalwidth",
) -> tuple[list[dict], float | None]:
    """Per-bin calibration table + Expected Calibration Error (ECE).

    Returns (bin_rows, ece). Each bin row carries bin_lo/bin_hi, mean predicted
    confidence, empirical accuracy and count — i.e. the raw data behind the
    calibration curve so it can be re-plotted or tabulated (v2 amendment).
    ECE = sum_b (n_b / N) * |acc_b - conf_b|.
    """
    labels, scores = arm_labels_scores(rows, arm)
    if len(labels) == 0:
        return [], None
    edges = _bin_edges(scores, n_bins, strategy)
    n_actual = len(edges) - 1
    idx = np.clip(np.digitize(scores, edges) - 1, 0, n_actual - 1)
    total = len(labels)
    bin_rows: list[dict] = []
    ece = 0.0
    for b in range(n_actual):
        mask = idx == b
        n_b = int(mask.sum())
        if n_b == 0:
            continue
        mean_conf = float(scores[mask].mean())
        emp_acc = float(labels[mask].mean())
        ece += (n_b / total) * abs(emp_acc - mean_conf)
        bin_rows.append(
            {
                "bin_index": b,
                "bin_lo": round(float(edges[b]), 6),
                "bin_hi": round(float(edges[b + 1]), 6),
                "mean_confidence": round(mean_conf, 6),
                "empirical_accuracy": round(emp_acc, 6),
                "n": n_b,
            }
        )
    return bin_rows, round(ece, 6)


def write_calibration_bins_csv(path: Path, bin_rows: list[dict], ece: float | None) -> None:
    fieldnames = ["bin_index", "bin_lo", "bin_hi", "mean_confidence", "empirical_accuracy", "n"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        f.write(f"# ece={ece}\n")
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in bin_rows:
            w.writerow(r)


def reliability_curve(
    rows: list[dict],
    out_png: Path,
    arm: str = "conf_mean",
    n_bins: int = 10,
    title: str = "MC concept confidence calibration",
    n_total: int | None = None,
    strategy: str = "equalwidth",
    bin_rows: list[dict] | None = None,
    ece: float | None = None,
) -> None:
    """Calibration curve; dot area scales with per-bin sample size (v2 U6).

    Label reports N_scored (rows with a confidence value) and, when given,
    N_total (all join rows incl. deletions without confidence) — v2 U7.
    Pass precomputed ``bin_rows``/``ece`` (from ``calibration_bins``) to avoid
    recomputation and keep the plot consistent with the persisted bin table.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels, _scores = arm_labels_scores(rows, arm)
    if bin_rows is None:
        bin_rows, ece = calibration_bins(rows, arm=arm, n_bins=n_bins, strategy=strategy)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfectly calibrated")
    if bin_rows:
        xs = [r["mean_confidence"] for r in bin_rows]
        ys = [r["empirical_accuracy"] for r in bin_rows]
        ns = [r["n"] for r in bin_rows]
        n_label = f"N_scored={len(labels)}"
        if n_total is not None and n_total != len(labels):
            n_label += f", N_total={n_total}"
        if ece is not None:
            n_label += f", ECE={ece}"
        ax.plot(xs, ys, "-", color="C0", zorder=2)
        sizes = [30.0 + 270.0 * (n / max(ns)) for n in ns]
        ax.scatter(xs, ys, s=sizes, color="C0", alpha=0.75, zorder=3,
                   label=f"{arm} [{strategy}] ({n_label})")
        for x, y, n in zip(xs, ys, ns):
            ax.annotate(str(n), (x, y), textcoords="offset points",
                        xytext=(6, 6), fontsize=8, color="dimgray")
    ax.set_xlabel("mean predicted confidence")
    ax.set_ylabel("empirical accuracy")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="best")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def quadrant_block(
    rows: list[dict],
    *,
    arm: str = "conf_mean",
    high: float = 0.9,
    low: float = 0.5,
    context_fields: tuple[str, ...] = ("reference_words", "hypothesis_words", "med_term"),
) -> dict:
    buckets = {
        "high_conf_correct": [],
        "high_conf_incorrect": [],
        "low_conf_correct": [],
        "low_conf_incorrect": [],
    }
    for r in rows:
        v = r.get(arm, "")
        if v in ("", None):
            continue
        try:
            conf = float(v)
        except (TypeError, ValueError):
            continue
        correct = str(r.get("is_correct", "")).lower() == "true"
        if conf >= high:
            key = "high_conf_correct" if correct else "high_conf_incorrect"
        elif conf <= low:
            key = "low_conf_correct" if correct else "low_conf_incorrect"
        else:
            continue
        buckets[key].append(r)

    def _ex(rows_in: list[dict], n: int = 15) -> list[dict]:
        out = []
        for r in rows_in[:n]:
            out.append({k: r.get(k, "") for k in ("consultation_id", arm, "is_correct", *context_fields) if k in r or k == arm})
            out[-1][arm] = r.get(arm, "")
        return out

    return {
        "thresholds": {"high": high, "low": low, "arm": arm},
        "counts": {k: len(v) for k, v in buckets.items()},
        "examples_high_conf_incorrect": _ex(buckets["high_conf_incorrect"]),
        "examples_low_conf_correct": _ex(buckets["low_conf_correct"]),
    }


def write_quadrants_md(path: Path, quad: dict, title: str) -> None:
    lines = [
        f"# {title}",
        "",
        f"Thresholds: high≥{quad['thresholds']['high']}, low≤{quad['thresholds']['low']}, arm={quad['thresholds']['arm']}",
        "",
        "## Counts",
        "",
        "| quadrant | count |",
        "|----------|------:|",
    ]
    for k, v in quad["counts"].items():
        lines.append(f"| {k} | {v} |")
    lines += ["", "## Examples — high-confidence incorrect", ""]
    for ex in quad.get("examples_high_conf_incorrect") or []:
        lines.append(
            f"- **{ex.get('consultation_id','')}** | {ex.get('med_term','')} | "
            f"conf={ex.get(quad['thresholds']['arm'],'')} | "
            f"ref=`{ex.get('reference_words', ex.get('reference_word',''))}` | "
            f"hyp=`{ex.get('hypothesis_words', ex.get('hypothesis_word',''))}`"
        )
    lines += ["", "## Examples — low-confidence correct", ""]
    for ex in quad.get("examples_low_conf_correct") or []:
        lines.append(
            f"- **{ex.get('consultation_id','')}** | {ex.get('med_term','')} | "
            f"conf={ex.get(quad['thresholds']['arm'],'')} | "
            f"ref=`{ex.get('reference_words', ex.get('reference_word',''))}` | "
            f"hyp=`{ex.get('hypothesis_words', ex.get('hypothesis_word',''))}`"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyse_join_rows(
    rows: list[dict],
    *,
    level: str,
    out_dir: Path,
    suffix: str,
    title_prefix: str = "MC confidence",
    high: float = 0.9,
    low: float = 0.5,
    headline_arm: str = "conf_mean",
    calibration_strategy: str = "equalwidth",
) -> dict:
    arms = CONCEPT_ARMS if level == "concept" else WORD_ARMS
    # v2 U7: n_total counts every join row; n_scored only rows with a
    # conf_mean value (deletions have no hyp word, hence no confidence and
    # cannot enter AUROC/calibration). Report both so plot N and
    # main_summary N reconcile.
    n_total = len(rows)
    n_scored = sum(1 for r in rows if str(r.get("conf_mean", "") or "").strip() != "")
    out: dict = {
        "level": level,
        "suffix": suffix,
        "n_total": n_total,
        "n_scored": n_scored,
        "n_excluded_no_conf": n_total - n_scored,
        "n_bootstrap": N_BOOTSTRAP,
        "arms": {},
    }
    for arm in arms:
        labels, scores = arm_labels_scores(rows, arm)
        out["arms"][arm] = analyse_arm(labels, scores)

    # Calibration bin table + ECE (persisted so the curve can be re-plotted).
    bin_rows, ece = calibration_bins(
        rows, arm=headline_arm, strategy=calibration_strategy
    )
    out["headline_arm"] = headline_arm
    out["calibration_strategy"] = calibration_strategy
    out["ece"] = ece
    write_calibration_bins_csv(
        out_dir / f"calibration_bins_{level}_{suffix}.csv", bin_rows, ece
    )

    results_path = out_dir / f"results_{level}_{suffix}.json"
    results_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    png = out_dir / f"calibration_curve_{level}_{suffix}.png"
    reliability_curve(
        rows,
        png,
        arm=headline_arm,
        title=f"{title_prefix} calibration [{level}/{suffix}]",
        n_total=n_total,
        strategy=calibration_strategy,
        bin_rows=bin_rows,
        ece=ece,
    )

    ctx = (
        ("reference_words", "hypothesis_words", "med_term")
        if level == "concept"
        else ("reference_word", "hypothesis_word", "med_term")
    )
    quad = quadrant_block(rows, arm=headline_arm, high=high, low=low, context_fields=ctx)
    write_quadrants_md(
        out_dir / f"quadrants_{level}_{suffix}.md",
        quad,
        title=f"High/low confidence × correctness [{level}/{suffix}]",
    )
    out["quadrants"] = quad["counts"]
    return out


def collect_rows(run_dir: Path, glob_pat: str) -> list[dict]:
    rows: list[dict] = []
    for p in sorted(run_dir.glob(glob_pat)):
        rows.extend(read_csv_skip_comments(p))
    return rows


def write_arms_comparison_csv(path: Path, results_by_suffix: dict) -> None:
    """Flatten AUROC per arm × mode for Level 3."""
    fieldnames = [
        "suffix",
        "level",
        "arm",
        "auroc",
        "ci_low",
        "ci_high",
        "n_scored",
        "n_total",
    ]
    rows = []
    for suffix, payload in results_by_suffix.items():
        level = payload.get("level", "")
        for arm, stats in (payload.get("arms") or {}).items():
            rows.append(
                {
                    "suffix": suffix,
                    "level": level,
                    "arm": arm,
                    "auroc": stats.get("auroc"),
                    "ci_low": stats.get("ci_low"),
                    "ci_high": stats.get("ci_high"),
                    "n_scored": stats.get("n"),
                    "n_total": payload.get("n_total"),
                }
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
