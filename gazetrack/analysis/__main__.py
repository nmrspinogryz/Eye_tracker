"""Analyse a recorded session: python -m gazetrack.analysis [SESSION_FOLDER]

Writes analysis/report.md and figures into the session folder (THEORY.md section 8).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..config import REFERENCE_DIAGONAL, RISK_THRESHOLD  # noqa: E402
from ..mapping import GazeMapper  # noqa: E402
from ..recording import Session, latest_session, load_session  # noqa: E402
from ..representation import FEATURE_SQUARED_NORM  # noqa: E402
from . import focus_eval, geometry, prediction, sfa  # noqa: E402


class Report:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.lines: list[str] = []

    def add(self, text: str = "") -> None:
        self.lines.append(text)
        print(text)

    def figure(self, fig: plt.Figure, name: str, caption: str) -> None:
        fig.tight_layout()
        fig.savefig(self.folder / name, dpi=110)
        plt.close(fig)
        self.lines.append(f"![{caption}]({name})\n")

    def write(self) -> Path:
        path = self.folder / "report.md"
        path.write_text("\n".join(self.lines), encoding="utf-8")
        return path


def analyse_geometry(session: Session, report: Report) -> None:
    report.add("## 1. Geometry of the eye-vector space\n")
    clicks = [e for e in session.of_type("click") if e.get("row") is not None]
    if session.features.size:
        norms = (session.features.astype(np.float64) ** 2).sum(axis=1)
        report.add(
            f"Proposition 1.1 check: |x|^2 = {np.median(norms):.1f} (median) vs. predicted "
            f"{FEATURE_SQUARED_NORM:.1f}, spread {np.std(norms) / FEATURE_SQUARED_NORM:.2%}.\n"
        )
        times = session.column("t")[session.column("feature_row") >= 0]
        continuity = geometry.temporal_continuity(times, session.features)
        report.add(
            f"Temporal continuity: median d^2 between consecutive frames = "
            f"{continuity['ratio']:.2f} x that of random frame pairs.\n"
        )
    if len(clicks) < 10:
        report.add("Fewer than 10 usable clicks: distance-vs-gaze test skipped.\n")
        return
    targets = np.array([(e["x"], e["y"]) for e in clicks])
    features = session.click_features[[e["row"] for e in clicks]]
    # Clicks made without looking pair an eye image with the wrong target; the mapper's
    # outlier test (THEORY 2.6) finds them, and the geometry is measured without them.
    mapper = GazeMapper(np.hypot(session.meta["width"], session.meta["height"]) / REFERENCE_DIAGONAL)
    mapper.fit(features, targets, np.ones(len(targets)))
    features, targets = features[mapper.keep], targets[mapper.keep]
    report.add(f"{int((~mapper.keep).sum())} of {len(clicks)} clicks look like clicks made without looking and are excluded.\n")
    clicks = [c for c, k in zip(clicks, mapper.keep) if k]
    delta, d2 = geometry.click_pairs(features, targets)
    fit = geometry.fit_saturation(delta, d2)
    rho = geometry.rank_correlation(delta, d2)
    report.add(
        f"{len(clicks)} clicks, {len(delta)} pairs. Spearman rank correlation of screen distance "
        f"and eye-vector distance: {rho:.2f}.\n\n"
        f"Saturating fit d^2 = c0 + A(1 - exp(-delta^2/4l^2)): c0 = {fit['c0']:.0f}, A = {fit['A']:.0f}, "
        f"l = {fit['ell']:.0f} px, R^2 = {fit['r2']:.2f}. Distance keeps growing up to about "
        f"2l = {2 * fit['ell']:.0f} px of gaze separation; beyond that it carries little information.\n"
    )
    fig, ax = plt.subplots(figsize=(6.5, 4))
    pick = np.random.default_rng(0).choice(len(delta), min(4000, len(delta)), replace=False)
    ax.scatter(delta[pick], d2[pick], s=4, alpha=0.25, color="#6a9fb5", label="click pairs")
    bins = geometry.binned_medians(delta, d2)
    if len(bins):
        ax.errorbar(bins[:, 0], bins[:, 1], yerr=[bins[:, 1] - bins[:, 2], bins[:, 3] - bins[:, 1]], fmt="o",
                    color="#2d4f5c", label="binned median (IQR)")
    grid = np.linspace(0, delta.max(), 200)
    ax.plot(grid, geometry.saturation_curve(fit, grid), color="#c9a35b", lw=2, label="saturating fit")
    ax.set_xlabel("screen distance between click targets (px)")
    ax.set_ylabel("eye-vector distance $d^2$")
    ax.legend()
    report.figure(fig, "geometry.png", "eye-vector distance versus gaze distance")


def analyse_sfa(session: Session, report: Report) -> None:
    report.add("## 2. Slow features versus click-trained gaze\n")
    rows = session.column("feature_row")
    has = rows >= 0
    times = session.column("t")[has]
    features = session.features[rows[has].astype(int)]
    gaze = np.column_stack([session.column("raw_x")[has], session.column("raw_y")[has]])
    labelled = np.all(np.isfinite(gaze), axis=1)
    if len(features) < 300 or labelled.sum() < 200:
        report.add("Not enough frames with a gaze estimate (need 300 frames, 200 tracked): skipped.\n")
        return
    model = sfa.fit_slow_features(features, sfa.segment_ids(times))
    comparison = sfa.compare_with_gaze(model, features[labelled], gaze[labelled])
    best_sfa = comparison["sfa"].mean(axis=1)
    best_pca = comparison["pca"].mean(axis=1)
    report.add(
        f"SFA on {len(features)} unlabelled frames. Slowness of the first features: "
        + ", ".join(f"{v:.3f}" for v in model.slowness[:5])
        + ".\n\n| k | R^2 SFA (x, y) | R^2 PCA (x, y) |\n|---|---|---|"
    )
    for k, s, p in zip(comparison["k"], comparison["sfa"], comparison["pca"]):
        report.add(f"| {k} | {s[0]:.2f}, {s[1]:.2f} | {p[0]:.2f}, {p[1]:.2f} |")
    verdict = "slow features carry gaze better than" if best_sfa[1] > best_pca[1] else "slow features do not beat"
    report.add(f"\nWith two features, {verdict} the leading principal components (mean R^2 "
               f"{best_sfa[1]:.2f} vs {best_pca[1]:.2f}).\n")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].bar(np.arange(1, len(model.slowness) + 1), model.slowness, color="#7fb7a0")
    axes[0].set_xlabel("slow feature j")
    axes[0].set_ylabel(r"slowness $\Delta_j$")
    axes[1].plot(comparison["k"], best_sfa, "o-", color="#2d4f5c", label="SFA")
    axes[1].plot(comparison["k"], best_pca, "s--", color="#c9a35b", label="PCA")
    axes[1].set_xlabel("number of features k")
    axes[1].set_ylabel(r"cross-validated $R^2$ of $\hat s$")
    axes[1].set_ylim(min(0.0, np.nanmin([best_sfa, best_pca])), 1)
    axes[1].legend()
    report.figure(fig, "sfa.png", "slow feature analysis")


def analyse_prediction(session: Session, report: Report) -> None:
    report.add("## 3. Frame-level extrapolation (Newton)\n")
    times = session.column("t")
    raw = np.column_stack([session.column("raw_x"), session.column("raw_y")])
    series = prediction.runs(times, raw)
    if sum(len(r) for r in series) < 100:
        report.add("Not enough tracked frames: skipped.\n")
        return
    errors = prediction.newton_errors(series)
    sigma = prediction.noise_sigma(series)
    least_squares = prediction.least_squares_errors(series)
    quiet = prediction.split_at_jumps(series, 5.0 * np.sqrt(2) * sigma)
    within = prediction.newton_errors(quiet) if quiet else np.full(len(errors), np.nan)
    report.add(f"Estimated per-coordinate frame noise sigma = {sigma:.1f} px (median of second differences).\n\n"
               "| order k | all frames RMS (px) | within fixations RMS (px) | noise-only theory (px) |\n|---|---|---|---|")
    theory = [np.sqrt(2) * sigma * prediction.noise_gain(k) for k in range(len(errors))]
    for k, (observed, inside, predicted) in enumerate(zip(errors, within, theory)):
        report.add(f"| {k} | {observed:.0f} | {inside:.0f} | {predicted:.0f} |")
    report.add(f"\nOrder 0 is 'stay put'. Least-squares line over 6 frames (all frames): {least_squares:.0f} px. "
               "Within fixations the error should follow the noise-only theory; over all frames saccades "
               "add error that no extrapolation can anticipate.\n")
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ks = np.arange(len(errors))
    ax.plot(ks, errors, "o-", color="#2d4f5c", label="observed, all frames")
    ax.plot(ks, within, "d-", color="#6a9fb5", label="observed, within fixations")
    ax.plot(ks, theory, "s--", color="#c9a35b", label=r"noise only: $\sqrt{2}\,\sigma\sqrt{\binom{2k+2}{k+1}}$")
    ax.axhline(least_squares, color="#7fb7a0", ls=":", label="least-squares line (6 frames)")
    ax.set_xlabel("extrapolation order k")
    ax.set_ylabel("one-step RMS error (px)")
    ax.legend(fontsize=8)
    report.figure(fig, "newton.png", "Newton extrapolation error")


def analyse_events(session: Session, report: Report) -> None:
    report.add("## 4. Fixations, saccades and next-fixation prediction\n")
    models = session.of_type("model")
    if not models:
        report.add("The tracker was not trained during this recording: skipped.\n")
        return
    times = session.column("t")
    smooth = np.column_stack([session.column("smooth_x"), session.column("smooth_y")])
    events, reading = prediction.replay_events(
        times, smooth, session.column("openness"), session.meta["width"], session.meta["height"],
        [(m["t"], m["error_px"]) for m in models],
    )
    summary = prediction.summarise_events(events)
    durations = summary["durations"]
    report.add(
        f"{summary['fixations']} fixations (median {np.median(durations) if len(durations) else float('nan'):.2f} s), "
        f"{summary['away_periods']} away periods. Saccade types: "
        + ", ".join(f"{k} {v}" for k, v in sorted(summary["saccade_kinds"].items()))
        + ".\n"
    )
    scored = [o for o in reading.outcomes if o.prediction.mode != "stay"]
    skill = reading.skill()
    if scored:
        model_error = np.median([o.error for o in scored])
        stay_error = np.median([o.persistence_error for o in scored])
        report.add(
            f"Reading predictions scored: {len(scored)}. Median error {model_error:.0f} px vs. "
            f"{stay_error:.0f} px for 'stay put'; skill {skill if skill is not None else float('nan'):+.0%}.\n"
        )
    else:
        report.add("No reading predictions were made (too little line-by-line reading).\n")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    if len(durations):
        axes[0].hist(durations, bins=30, color="#7fb7a0")
    axes[0].set_xlabel("fixation duration (s)")
    kinds = summary["saccade_kinds"]
    axes[1].bar(list(kinds), list(kinds.values()), color="#6a9fb5")
    axes[1].set_ylabel("saccades")
    report.figure(fig, "events.png", "fixations and saccade types")


def analyse_focus(session: Session, report: Report) -> None:
    report.add("## 5. Lapse risk and self-reports\n")
    states = [e for e in session.of_type("focus") if e["state"].get("risk") is not None]
    if len(states) < 10:
        report.add("Fewer than 10 focus samples: skipped.\n")
        return
    times = np.array([e["t"] for e in states])
    risk = np.array([e["state"]["risk"] for e in states])
    reports = np.array([e["t"] for e in session.of_type("self_report")])
    cues = [e["t"] for e in session.of_type("cue")]
    reminders = [e["t"] for e in session.of_type("remind")]
    report.add(f"{len(states)} focus samples, {len(reports)} self-reports, {len(cues)} cues, {len(reminders)} reminders.\n")
    triggered = focus_eval.event_triggered_average(times, risk, reports)
    if triggered["n"]:
        before = np.nanmean(triggered["mean"][(triggered["lags"] >= -10) & (triggered["lags"] < 0)])
        long_before = np.nanmean(triggered["mean"][triggered["lags"] <= -40])
        report.add(
            f"Event-triggered average over {triggered['n']} reports: mean risk {long_before:.2f} 40-60 s before, "
            f"{before:.2f} in the last 10 s before reporting.\n"
        )
    score = focus_eval.anticipation_auc(times, risk, reports)
    report.add(f"AUC of risk for 'a self-report follows within 30 s': {score:.2f} (0.5 = chance).\n")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [2.2, 1]})
    t0 = times[0]
    axes[0].plot((times - t0) / 60, risk, color="#2d4f5c", lw=1)
    axes[0].axhline(RISK_THRESHOLD, color="#c9a35b", ls="--", lw=1, label="threshold")
    baseline = session.of_type("baseline")
    if baseline:  # before this, risk is measured against default priors and no cues are given
        axes[0].axvspan(0, (baseline[0]["t"] - t0) / 60, color="#c9a35b", alpha=0.12, lw=0)
        axes[0].text(0.1, axes[0].get_ylim()[1] * 0.92, "learning baseline", fontsize=8, color="#8a6d2f")
    for t in reports:
        axes[0].axvline((t - t0) / 60, color="#b5523b", alpha=0.6, lw=1)
    for t in cues:
        axes[0].plot((t - t0) / 60, 0, "^", color="#7fb7a0")
    for t in reminders:
        axes[0].plot((t - t0) / 60, 0, "v", color="#c05800")
    axes[0].set_xlabel("minutes (red lines: self-reports; triangles: cues/reminders)")
    axes[0].set_ylabel("risk r")
    if triggered["n"]:
        axes[1].plot(triggered["lags"], triggered["mean"], color="#2d4f5c")
        axes[1].fill_between(triggered["lags"], triggered["mean"] - triggered["sem"],
                             triggered["mean"] + triggered["sem"], color="#2d4f5c", alpha=0.2)
        axes[1].axvline(0, color="#b5523b", lw=1)
    axes[1].set_xlabel("seconds from self-report")
    axes[1].set_ylabel("mean risk")
    report.figure(fig, "focus.png", "lapse risk over time")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyse a recorded gaze session.")
    parser.add_argument("session", nargs="?", help="session folder (default: the most recent)")
    args = parser.parse_args(argv)
    folder = Path(args.session) if args.session else latest_session()
    if folder is None or not (folder / "meta.json").exists():
        print("No recorded session found. Use 'Record session' in the tracker first.")
        return 1
    session = load_session(folder)
    out = folder / "analysis"
    out.mkdir(exist_ok=True)
    report = Report(out)
    duration = session.frames[-1, 0] - session.frames[0, 0] if len(session.frames) else 0.0
    report.add(f"# Session {folder.name}\n\n{len(session.frames)} frames over {duration / 60:.1f} min, "
               f"screen {session.meta['width']}x{session.meta['height']}.\n")
    for step in (analyse_geometry, analyse_sfa, analyse_prediction, analyse_events, analyse_focus):
        step(session, report)
    print(f"\nReport written to {report.write()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
