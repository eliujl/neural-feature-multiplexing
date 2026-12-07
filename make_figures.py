"""Build recovery.png and validation_summary.json from the two result CSVs, and decoders.png from
decoder_results.csv and cooccurrence_results.csv when they exist."""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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

    if (ROOT / "decoder_results.csv").exists() and (ROOT / "cooccurrence_results.csv").exists():
        fig = decoder_figure()
        fig.savefig(ROOT / "decoders.png", dpi=200, bbox_inches="tight", pad_inches=0.03)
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
