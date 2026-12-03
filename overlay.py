"""
Overlays the eta functions of two x-scan datasets.

Each dataset is run as a normal x-scan (it uses its saved results if there are any, so run
x-scan on both first), with the arguments of x-scan. The two sets of arguments are separated by --

    python3 overlay.py <outdir> <label A> <label B> \
        -ped ped_a.csv -plots plots/a -conf a.toml -cache caches/a.parquet -- \
        -ped ped_b.csv -plots plots/b -conf b.toml -cache caches/b.parquet
"""

import pathlib
import sys

import matplotlib.pyplot as plt
import matplotlib.ticker as tck
import pandas as pd

from base_analysis import isdir
from x_scan import XScan

COLORS = ("C0", "C3")


def overlay_eta(scans: list[XScan], labels: list[str], key: str, path: pathlib.Path) -> None:
    """Eta of every channel of both datasets in one plot, one colour per dataset"""
    fig, ax = plt.subplots(1, 1)
    for scan, label, color in zip(scans, labels, COLORS):
        frac, err, _, xerr = scan.eta[key]
        for i, ch in enumerate(frac.columns):
            xe = xerr[ch] if isinstance(xerr, (dict, pd.Series)) else xerr   # per-channel x error allowed
            ax.errorbar(frac.index, frac[ch], yerr=err[ch], xerr=xe, color=color,
                        label=label if i == 0 else None)
    cfg = scans[0].cfg
    ax.set_xlim(cfg.xmin, cfg.xmax)
    ax.set_xlabel("Position in x [mm]")
    ax.set_ylabel("Charge fraction [%]")
    ax.legend(fontsize="small", framealpha=0.8)
    ax.xaxis.set_minor_locator(tck.AutoMinorLocator())
    ax.yaxis.set_minor_locator(tck.AutoMinorLocator())

    # Channel numbers of the first dataset on top
    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    visible = scans[0].eta[key][2]
    ax_top.set_xticks([x for _, x in visible])
    ax_top.set_xticklabels([str(int(ch)) for ch, _ in visible])
    ax_top.tick_params(axis="x", labelrotation=90, labelsize="x-small")
    ax_top.set_xlabel("Channel")
    ax_top.set_title(scans[0].tag_title(rf"$\eta$ neighbours = $\pm${cfg.eta_neighbours}"))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if len(sys.argv) < 5 or "--" not in sys.argv:
        sys.exit(__doc__)
    outdir, label_a, label_b = isdir(pathlib.Path(sys.argv[1])), sys.argv[2], sys.argv[3]
    split = sys.argv.index("--")
    scans = [XScan(argv=sys.argv[4:split]), XScan(argv=sys.argv[split + 1:])]
    for scan in scans:
        scan.run()   # the eta functions are stored in scan.eta by plot()

    for key in ("raw", "corrected"):
        if all(key in scan.eta for scan in scans):
            overlay_eta(scans, [label_a, label_b], key,
                        outdir / ("eta_overlay.png" if key == "raw" else f"eta_overlay_{key}.png"))
        else:
            print(f"No {key} eta function in both datasets, skipping")


if __name__ == "__main__":
    main()
