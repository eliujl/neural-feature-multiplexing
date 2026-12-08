"""Build the figures and validation summary from the committed experiment CSVs."""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullFormatter, NullLocator

ROOT = Path(__file__).parent
METRICS = ["bce_B", "exact_B", "chi_B", "bce_A"]


def main():
    toy = list(csv.DictReader((ROOT / "results.csv").open()))
    rows = list(csv.DictReader((ROOT / "gradient_results.csv").open()))
    summary = {}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(["Learned pairs", "Random pairs", "Unstructured"],
                [100 * float(r["exact_recovery"]) for r in toy])
    axes[0].set(ylabel="Exact support recovery (%)", ylim=(0, 100),
                title="Constrained planted-pair test")

    for protocol in dict.fromkeys(r["protocol"] for r in rows):
        sub = [r for r in rows if r["protocol"] == protocol]
        final = [r for r in sub if int(r["b_step"]) == 500]
        summary[protocol] = {
            k: {"mean": float(np.mean([float(r[k]) for r in final])),
                "sample_sd": float(np.std([float(r[k]) for r in final], ddof=1))}
            for k in METRICS
        }
        times = sorted({int(r["b_step"]) for r in sub})
        axes[1].plot(times,
                     [np.mean([float(r["bce_B"]) for r in sub if int(r["b_step"]) == t])
                      for t in times],
                     label=protocol)
    n_seeds = len({r["seed"] for r in rows})
    axes[1].set(xlabel="B training steps", ylabel="Noiseless validation BCE",
                yscale="log", title=f"{n_seeds} seeds; different training histories")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(ROOT / "recovery.png", dpi=150)
    plt.close(fig)
    (ROOT / "validation_summary.json").write_text(json.dumps(summary, indent=2))

    if (ROOT / "decoder_results.csv").exists():
        decoder_rows = _rows("decoder_results.csv")
        for filename, log_error in (("decoder_recovery.png", False), ("decoder_exact_error_loglog.png", True)):
            fig = decoder_recovery_figure(decoder_rows, log_error=log_error)
            fig.savefig(ROOT / filename, dpi=200)
            plt.close(fig)

        if (ROOT / "cooccurrence_results.csv").exists():
            fig = decoder_figure()
            fig.savefig(ROOT / "decoders.png", dpi=200, bbox_inches="tight", pad_inches=0.03)
            plt.close(fig)

    if (ROOT / "decoder_probability_metrics.csv").exists():
        fig = decoder_bce_figure(_rows("decoder_probability_metrics.csv"))
        fig.savefig(ROOT / "decoder_feature_bce.png", dpi=200)
        plt.close(fig)


FOCAL, TIED, OTHER = "#1f5fa8", "#d98b2b", "#8c8c8c"
DECODER_STYLE = {
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False, "axes.titlelocation": "left",
}


def _rows(name):
    rows = list(csv.DictReader((ROOT / name).open()))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def _mean(rows, key, **match):
    return float(np.mean([r[key] for r in rows if all(r[k] == v for k, v in match.items())]))


def _loading_guides(ax, widths, loading):
    guides = {}
    if loading[-1] <= 1 <= loading[0]:
        crossing = np.interp(1, loading[::-1], widths[::-1])
        ax.axvspan(ax.get_xlim()[0], crossing, color="#edf3f7", zorder=0)
        guides["loading"] = ax.axvline(crossing, color="#607684", linestyle="--",
                                          linewidth=1.25, label="ρ = 1", zorder=1)
    if widths[0] <= 8 <= widths[-1]:
        guides["eight"] = ax.axvline(8, color="#9e7885", linestyle=":",
                                      linewidth=1.5, label="N = 8", zorder=1)
    return guides


def _loading_ticks(top, widths, loading, *, log=False):
    tick_widths = [n for n in widths if n in (3, 5, 8, 12, 16)]
    if len(tick_widths) < 2:
        tick_widths = widths
    top.set_xticks(tick_widths, [f"{loading[widths.index(n)]:.2f}" for n in tick_widths])
    top.spines["top"].set_color("#c2cbd2")
    top.tick_params(length=2.5, pad=3, colors="#566878", labelsize=8.5 if log else 8)
    if log:
        top.xaxis.set_minor_locator(NullLocator())


def _log_axes(ax, widths, y_ticks, y_format, y_limits):
    ax.set(xscale="log", yscale="log", xlim=(widths[0] * 0.947, widths[-1] * 1.0625), ylim=y_limits)
    ax.xaxis.set_major_locator(FixedLocator(widths))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(FixedLocator(y_ticks))
    ax.yaxis.set_major_formatter(FormatStrFormatter(y_format))
    ax.yaxis.set_minor_formatter(NullFormatter())


def _plot_percent(values, log_error):
    values = np.asarray(values)
    if not log_error:
        return 100 * values
    errors = 100 * (1 - values)
    return np.where(errors > 0, errors, np.nan)


def decoder_recovery_figure(rows, *, log_error=False):
    """Plot the decoder table means, individual seeds, and the two width references."""
    readouts = {
        "threshold": ("Learned threshold", "#216ea2", "-", "o"),
        "top4": ("Top four", "#00796d", "-", "^"),
        "pairs": ("Top four, one per pair", "#916420", ":", "D"),
        "lmmse": ("Linear MMSE + top four", "#7850a1", "--", "v"),
        "map": ("MAP", "#bf3a43", "-", "s"),
    }
    encoders = (
        ("Tied code", {"threshold": "tied", "top4": "tied_top4", "pairs": "tied_top4_pairs",
                       "map": "map_tied"}),
        ("MLP code", {"threshold": "mlp", "top4": "mlp_top4", "pairs": "mlp_top4_pairs",
                      "lmmse": "lmmse", "map": "map_mlp"}),
        ("Random code", {"top4": "mf_rand_top4", "pairs": "mf_rand_top4_pairs",
                         "map": "map_rand"}),
    )
    widths = sorted({int(row["N"]) for row in rows})
    columns = rows[0].keys()
    if log_error:
        keys = {key for _, methods in encoders for key in methods.values() if key in columns}
        minimum = min((100 * (1 - r[key]) for r in rows for key in keys if r[key] < 1), default=0.1)
        error_limits = (min(0.066, minimum * 0.88), 112)
    style = {**DECODER_STYLE, "axes.titlesize": 12, "axes.labelsize": 10,
             "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 9}
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.15), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.113, right=0.971, top=0.812, bottom=0.164,
                            wspace=0.18, hspace=0.40)
        title = "Exact-support error by decoder" if log_error else "Exact support recovery by decoder"
        note = "Top ticks show nominal loading ρ. Faint dots show individual seeds."
        if log_error:
            note = "Both axes are logarithmic. " + note
        fig.text(0.113, 0.967, title, fontsize=18,
                 fontweight="bold", color="#172b3d", va="top")
        fig.text(0.113, 0.919, note, fontsize=10.5, color="#455768", va="top")
        y_label = "Probability of a wrong support" if log_error else "Exact support recovery (%)"
        fig.text(0.028, 0.51, y_label, rotation=90, va="center",
                 fontsize=10.5, color="#213447")
        fig.supxlabel("Width N (coordinates)", y=0.106, fontsize=10.5, color="#213447")
        legend = {}
        log_ticks = []
        for dist, row_axes in zip(("structured", "unstructured"), axes, strict=True):
            samples = [row for row in rows if row["dist"] == dist]
            loading = [_mean(samples, "loading", N=n) for n in widths]
            row_axes[0].set_ylabel(dist.capitalize(), color="#213447", fontweight="bold",
                                   labelpad=7)
            for ax, (title, methods) in zip(row_axes, encoders, strict=True):
                if log_error:
                    _log_axes(ax, widths, (0.1, 1, 10, 100), "%g%%", error_limits)
                else:
                    ax.set(xlim=(widths[0] - 0.4, widths[-1] + 0.4), ylim=(-3, 104),
                           xticks=widths, yticks=[0, 25, 50, 75, 100])
                ax.grid(axis="y", color="#e6ebf0", linewidth=0.8)
                ax.set_axisbelow(True)
                ax.tick_params(length=2.5, pad=3, colors="#465768")
                for spine in ax.spines.values():
                    spine.set_color("#c2cbd2")
                legend.update(_loading_guides(ax, widths, loading))
                top = ax.secondary_xaxis("top")
                if log_error:
                    log_ticks.append((top, loading))
                else:
                    _loading_ticks(top, widths, loading)
                if dist == "structured":
                    ax.set_title(title, loc="left", pad=23, fontweight="bold", color="#213447")
                for method, key in methods.items():
                    if key not in columns or (method == "pairs" and dist == "unstructured"):
                        continue
                    label, color, line_style, marker = readouts[method]
                    ax.scatter([r["N"] for r in samples],
                               _plot_percent([r[key] for r in samples], log_error),
                               color=color, alpha=0.25, s=12, linewidths=0, zorder=2)
                    legend[method], = ax.plot(
                        widths, _plot_percent([_mean(samples, key, N=n) for n in widths], log_error),
                        color=color, linestyle=line_style, marker=marker, linewidth=1.65,
                        markersize=5.3 if method == "pairs" else 4.0,
                        markerfacecolor="none" if method == "pairs" else color,
                        label=label, zorder=3,
                    )
        legend_order = (*readouts, "loading", "eight")
        fig.legend(handles=[legend[k] for k in legend_order if k in legend], ncol=4,
                   loc="lower center", bbox_to_anchor=(0.541, 0.012), frameon=False)
        if log_ticks:
            fig.canvas.draw()
            for top, loading in log_ticks:
                _loading_ticks(top, widths, loading, log=True)
        return fig


def decoder_bce_figure(rows):
    """Compare noisy test BCE for learned probabilities and matched posterior marginals."""
    series = (
        ("bce_tied", "Tied learned", "#216ea2", False),
        ("bce_posterior_tied", "Tied posterior", "#216ea2", True),
        ("bce_mlp", "MLP learned", "#b63b4b", False),
        ("bce_posterior_mlp", "MLP posterior", "#b63b4b", True),
        ("bce_posterior_rand", "Random-code posterior", "#597263", True),
    )
    widths = sorted({int(r["N"]) for r in rows})
    smallest = min((r[key] for r in rows for key, *_ in series if r[key] > 0), default=1e-4)
    largest = max(r[key] for r in rows for key, *_ in series)
    y_ticks = (0.0001, 0.001, 0.01, 0.1, 0.5)
    if largest >= 1:
        y_ticks += (1, 10)
    prior = -0.25 * np.log(0.25) - 0.75 * np.log(0.75)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.35), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.100, right=0.966, top=0.745, bottom=0.228, wspace=0.18)
    fig.text(0.100, 0.966, "Binary cross-entropy for feature predictions",
             fontsize=18, fontweight="bold", color="#172b3d", va="top")
    fig.text(0.100, 0.906, "Learned probabilities and matched posterior marginals on the same codes. "
             "Top ticks show nominal loading ρ.", fontsize=10.5, color="#455768", va="top")
    fig.supxlabel("Width N (coordinates)", y=0.145, fontsize=10.5, color="#172b3d")
    axes[0].set_ylabel("BCE (nats per feature)", fontsize=10.5, color="#172b3d", labelpad=9)
    log_ticks = []
    for dist, ax in zip(("structured", "unstructured"), axes, strict=True):
        samples = [r for r in rows if r["dist"] == dist]
        loading = [_mean(samples, "loading", N=n) for n in widths]
        ax.set_title(dist.capitalize(), loc="left", pad=22, fontsize=12,
                     fontweight="bold", color="#172b3d")
        _log_axes(ax, widths, y_ticks, "%g", (smallest / 1.35, max(0.74, largest * 1.08)))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e6ebf0", linewidth=0.8)
        ax.tick_params(length=2.5, pad=3, colors="#455768", labelsize=8.5)
        for side in ("right", "top"):
            ax.spines[side].set_visible(False)
        for spine in ax.spines.values():
            spine.set_color("#c2cbd2")
        guides = _loading_guides(ax, widths, loading)
        prior_line = ax.axhline(prior, color="#8996a2", linestyle="-.", linewidth=1.1,
                                label="Prior only", zorder=1)
        log_ticks.append((ax.secondary_xaxis("top"), loading))
        handles = []
        for key, label, color, dashed in series:
            ax.scatter([r["N"] for r in samples], [r[key] for r in samples],
                       color=color, alpha=0.24, s=12, linewidths=0, zorder=2)
            line, = ax.plot(widths, [_mean(samples, key, N=n) for n in widths],
                            label=label, color=color, linestyle="--" if dashed else "-",
                            linewidth=1.8, marker="s" if dashed else "o", markersize=4.2,
                            markerfacecolor="white" if dashed else color, zorder=3)
            handles.append(line)
    fig.legend(handles=handles + [prior_line, *guides.values()], ncol=4, loc="lower center",
               bbox_to_anchor=(0.533, 0.009), frameon=False, fontsize=9.5)
    fig.canvas.draw()
    for axis, loading in log_ticks:
        _loading_ticks(axis, widths, loading, log=True)
    return fig


def decoder_figure():
    """Two panels: the pairing advantage for each code read by its own decoder and by the optimal (MAP) decoder
    (decoder_results.csv), and recovery of
    co-active exclusive pairs by the training mix (cooccurrence_results.csv, MLP-decoder model)."""
    dec, co = _rows("decoder_results.csv"), _rows("cooccurrence_results.csv")
    with plt.rc_context(DECODER_STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.7), gridspec_kw={"wspace": 0.32})
        widths = sorted({r["N"] for r in dec})

        def advantage(key, N, seed=None):
            sel = {} if seed is None else {"seed": seed}
            return 100 * (_mean(dec, key, N=N, dist="structured", **sel) - _mean(dec, key, N=N, dist="unstructured", **sel))

        # colour = the code (the encoder and what it was trained with); line style = the decoder
        series = [("Tied code, tied decoder", "tied", TIED, "-", "s", True),
                  ("Tied code, optimal decoder", "map_tied", TIED, "--", "s", False),
                  ("MLP code, MLP decoder", "mlp", FOCAL, "-", "o", True),
                  ("MLP code, optimal decoder", "map_mlp", FOCAL, "--", "o", False),
                  ("Random code, optimal decoder", "map_rand", OTHER, ":", "D", False)]
        seeds = sorted({r["seed"] for r in dec})
        a.axhline(0, color="#cccccc", lw=0.8, zorder=0)
        for label, key, color, ls, marker, own in series:
            for s in seeds:
                a.scatter(widths, [advantage(key, N, s) for N in widths], s=7 if own else 9, facecolors=color if own else "none",
                          edgecolors=color, alpha=0.35 if own else 0.55, lw=0 if own else 0.7, zorder=1)
            a.plot(widths, [advantage(key, N) for N in widths], ls=ls, marker=marker, ms=3.5, lw=1.3, color=color,
                   mfc=color if own else "white", label=label, zorder=2)
        a.set(xlabel="Width N (coordinates)", ylabel="Structured minus unstructured\nexact recovery (points)",
              xticks=widths, title="On the same code, optimal decoding\nremoves most of the gain from N = 10")
        a.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), handlelength=2.2)
        a.margins(x=0.04, y=0.06)

        co_widths = sorted({r["N"] for r in co})
        a_mix = [("Exclusive-pair training, optimal decoder", 0.0, "violating_map_test", FOCAL, "-", "o"),
                 ("Exclusive-pair training, its own decoder", 0.0, "violating_trained", FOCAL, ":", "o"),
                 ("Unstructured training, optimal decoder", 1.0, "violating_map_test", OTHER, "-", "s")]
        for label, eps, key, color, ls, marker in a_mix:
            for s in sorted({r["seed"] for r in co}):
                hollow = ls == ":"
                b.scatter(co_widths, [100 * _mean(co, key, N=N, eps_train=eps, model="mlp", seed=s) for N in co_widths],
                          s=9 if hollow else 7, facecolors="none" if hollow else color, edgecolors=color,
                          alpha=0.6 if hollow else 0.35, lw=0.7 if hollow else 0, zorder=1)
            b.plot(co_widths, [100 * _mean(co, key, N=N, eps_train=eps, model="mlp") for N in co_widths], ls=ls, marker=marker,
                   ms=3.5, lw=1.6 if color == FOCAL else 1.1, color=color, label=label, zorder=3 if color == FOCAL else 2,
                   mfc="white" if ls == ":" else color)
        b.axhline(100 / 6, color="#b0b0b0", lw=0.8, ls="--", zorder=0)
        b.text(co_widths[0] + 0.15, 100 / 6 - 1.5, "chance (1/6)", ha="left", va="top", fontsize=7, color="#7a7a7a")
        b.set(xlabel="Width N (coordinates)", ylabel="Exact recovery when an exclusive\npair is active together (%)",
              xticks=co_widths, ylim=(0, 104), title="Exclusive-pair training hides\nco-active pairs")
        b.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), handlelength=2.2)
        b.margins(x=0.04)
        for ax, letter in ((a, "a"), (b, "b")):
            ax.text(-0.2, 1.06, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    return fig


if __name__ == "__main__":
    main()
