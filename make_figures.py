"""Build recovery.png and validation_summary.json from the two result CSVs."""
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


if __name__ == "__main__":
    main()
