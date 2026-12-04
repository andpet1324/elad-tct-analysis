"""
Overlays the eta functions of two x-scan datasets.

Each dataset is run as a normal x-scan (it uses its saved results if there are any, so run
x-scan on both first), with the arguments of x-scan. The two sets of arguments are separated by --

    python3 overlay.py <outdir> <label A> <label B> \
        -ped ped_a.csv -plots plots/a -conf a.toml -cache caches/a.parquet -- \
        -ped ped_b.csv -plots plots/b -conf b.toml -cache caches/b.parquet

Add --zoom N in the arguments to only plot the interval between channel N and N+1.
The files then get the suffix _zoomN.
"""

import pathlib
import sys

import matplotlib.pyplot as plt
import matplotlib.ticker as tck
import numpy as np
import pandas as pd

from base_analysis import isdir
from x_scan import XScan

COLORS = ("C0", "C3")


def curves_of(scan: XScan, key: str, zoom: float | None) -> list:
    """Points per channel on the channel axis, only the ones in the zoomed interval:
    (channel coordinate, eta, eta error, x error, channel)"""
    frac, err, _, xerr, pos = scan.eta[key]
    pitch = scan.cfg.pitch
    curves = []
    for ch in frac.columns:
        xe = xerr[ch] if isinstance(xerr, (dict, pd.Series)) else xerr   # per-channel x error allowed
        c = (ch + (frac.index - pos[ch]) / pitch).to_numpy()
        keep = (c >= zoom) & (c <= zoom + 1) if zoom is not None else slice(None)
        curves.append((c[keep], frac[ch].to_numpy()[keep], err[ch].to_numpy()[keep], xe / pitch, ch))
    return curves


def normalization(curves: list) -> tuple[float, float]:
    """(low, high): 1 is the mean eta at the channel (within 0.1 p) and 0.5 the mean eta in the middle
    between two channels (0.45 to 0.55 p away), where the curves of neighbouring channels cross. So 0 is as
    far below the middle as 1 is above it, and the crossing is 50 %. Means and not extremes, so one low
    tail or outlier does not set the scale"""
    dist = np.abs(np.concatenate([c - ch for c, _, _, _, ch in curves]))
    values = np.concatenate([y for _, y, _, _, _ in curves])
    at_channel = values[dist <= 0.1]
    middle = values[(dist >= 0.45) & (dist <= 0.55)]
    if at_channel.size and middle.size and np.nanmean(at_channel) > np.nanmean(middle):
        high = np.nanmean(at_channel)
        return 2 * np.nanmean(middle) - high, high
    return np.nanmin(values), np.nanmax(values)   # no points there, or no sharing: the extremes


def overlay_eta(scans: list[XScan], labels: list[str], key: str, path: pathlib.Path,
                normalize: bool = False, zoom: float | None = None, norm_key: str | None = None) -> None:
    """Eta of every channel of both datasets in one plot, one colour per dataset.
    The x positions of the scans differ, so each point is placed relative to its own channel:
    channel + (x - channel position) / pitch, a continuous channel axis.
    normalize scales each dataset so the eta at the channel is 1 and at the neighbouring channel 0, to
    compare the shapes (with zoom, only the points in the zoomed interval count).
    norm_key takes the normalization from another version of the eta (the uncorrected one for the offset
    corrected one), so the 0.5 level is the one the offset correction was found at.
    zoom = N only shows the interval between channel N and N+1"""
    fig, ax = plt.subplots(1, 1)
    for scan, label, color in zip(scans, labels, COLORS):
        curves = curves_of(scan, key, zoom)
        low, high = normalization(curves_of(scan, norm_key or key, zoom)) if normalize else (0.0, 1.0)
        scale = high - low
        for i, (c, y, e, xe, _) in enumerate(curves):
            ax.errorbar(c, (y - low) / scale, yerr=e / scale, xerr=xe, color=color,
                        label=label if i == 0 else None)
    # Theoretical optimum, linear charge sharing: eta falls from 1 at the channel to 0 at the next channel
    top = 1 if normalize else 100
    channels = sorted(set().union(*(scan.eta[key][0].columns for scan in scans)))
    # Only with zoom, and then only the two channels at the ends of the interval
    channels = [ch for ch in channels if zoom <= ch <= zoom + 1] if zoom is not None else []
    for i, ch in enumerate(channels):
        ax.plot([ch - 1, ch, ch + 1], [0, top, 0], "k--", lw=1,
                label="Theoretical optimum" if i == 0 else None)
    if zoom is not None:
        ax.set_xlim(zoom, zoom + 1)
    if normalize:
        ax.set_ylim(0, 1)
    cfg = scans[0].cfg
    ax.set_xlabel("Channel")
    ax.set_ylabel("Normalized charge fraction" if normalize else "Charge fraction [%]")
    ax.legend(fontsize="small", framealpha=0.8)
    ax.xaxis.set_minor_locator(tck.AutoMinorLocator())
    ax.yaxis.set_minor_locator(tck.AutoMinorLocator())
    ax.set_title(scans[0].tag_title(rf"$\eta$ neighbours = $\pm${cfg.eta_neighbours}"))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def overlay_pitch(scans: list[XScan], labels: list[str], path: pathlib.Path, mean: bool = False,
                  normalize: bool = False) -> None:
    """The shifted eta in one pitch (0 at the channel, 1 at the next channel) of both datasets, as in the
    x-scan, one colour per dataset. Solid is the charge fraction of the channel, dash-dotted the charge
    fraction of the right channel (100 % minus the first). All channels of a dataset, or with mean the
    mean over the channels in 20 bins of the position, with the standard error of the mean as the error.
    With normalize each channel is scaled so that its smallest fraction is 0 and its largest 100 %."""
    fig, ax = plt.subplots(1, 1)
    for scan, label, color in zip(scans, labels, COLORS):
        d = scan.eta_pitch["raw"].dropna(subset=["u", "y"]).copy()
        if normalize:
            low, high = d.groupby("ch")["y"].transform("min"), d.groupby("ch")["y"].transform("max")
            d["y"] = 100 * (d["y"] - low) / (high - low)
            d["var"] = d["var"] * (100 / (high - low)) ** 2
        d["y_right"] = 100 - d["y"]   # the right channel has the rest of the charge of the pair, same error
        if mean:
            d["bin"] = pd.cut(d["u"], np.linspace(0, 1, 21), labels=False, include_lowest=True)
            g = d.groupby("bin")
            err = g["y"].std() / np.sqrt(g["y"].count())
            ax.errorbar(g["u"].mean(), g["y"].mean(), yerr=err, fmt="-o", ms=4, color=color, label=label)
            ax.errorbar(g["u"].mean(), g["y_right"].mean(), yerr=err, fmt="-.o", ms=4, color=color,
                        label=f"{label}, right channel")
        else:
            for i, (ch, g) in enumerate(d.groupby("ch")):
                ax.errorbar(g["u"], g["y"], yerr=np.sqrt(g["var"]), xerr=g["xerr"], color=color,
                            label=label if i == 0 else None)
                ax.errorbar(g["u"], g["y_right"], yerr=np.sqrt(g["var"]), xerr=g["xerr"], color=color, ls="-.",
                            label=f"{label}, right channel" if i == 0 else None)
    # Theoretical optimum, linear charge sharing: the channel falls from 100 % to 0, the right channel rises
    ax.plot([0, 1], [100, 0], "k--", lw=1, label="Theoretical optimum")
    ax.plot([0, 1], [0, 100], "k--", lw=1)
    ax.set_xlabel("Pitch")
    ax.set_ylabel("Charge fraction [%]")
    ax.set_title(scans[0].tag_title("Charge fraction between a channel and the next, shifted"
                                    + (", normalized" if normalize else "") + (", mean" if mean else "")))
    ax.legend(fontsize="small", framealpha=0.8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    argv = sys.argv[1:]
    zoom = None
    if "--zoom" in argv:   # not an x-scan argument, take it out before the rest is passed on
        i = argv.index("--zoom")
        try:
            zoom = float(argv[i + 1])
        except (IndexError, ValueError):
            sys.exit("--zoom needs a channel number, e.g. --zoom 96")
        del argv[i:i + 2]
    if len(argv) < 4 or "--" not in argv:
        sys.exit(__doc__)
    outdir, label_a, label_b = isdir(pathlib.Path(argv[0])), argv[1], argv[2]
    split = argv.index("--")
    scans = [XScan(argv=argv[3:split]), XScan(argv=argv[split + 1:])]
    suffix = "" if zoom is None else f"_zoom{zoom:g}"
    for scan in scans:
        scan.run()   # the eta functions are stored in scan.eta by plot()

    # The shifted eta in one pitch, all channels and the mean over the channels. Only the uncorrected data,
    # not the angle corrected
    if all("raw" in scan.eta_pitch for scan in scans):
        for normalize in (False, True):
            name = "eta_pitch_shifted_overlay" + ("_normalized" if normalize else "")
            overlay_pitch(scans, [label_a, label_b], outdir / f"{name}.png", normalize=normalize)
            overlay_pitch(scans, [label_a, label_b], outdir / f"{name}_mean.png", mean=True, normalize=normalize)
    else:
        print("No shifted eta in both datasets, skipping")


if __name__ == "__main__":
    main()
