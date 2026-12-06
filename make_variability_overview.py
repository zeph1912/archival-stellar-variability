"""Draw the overview from the artifact's exported data, without refitting any model.

At the artifact root run:
  python make_variability_overview.py
Or run anywhere:
  python make_variability_overview.py --data-dir /path/to/data --out-dir /path/to/figures
Requires numpy, pandas and matplotlib (no network or survey clients).
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent
INK = "#162a35"
BLUE = "#12688f"
ORANGE = "#af4d1e"
GREY = "#75838c"

def main(data, out):
    p = data / "secondary_periods"
    obs = pd.read_csv(p / "766204400015360_ztf_r.csv")
    fit = pd.read_csv(p / "766204400015360_ztf_r_curve.csv")
    timings = pd.read_csv(data / "eclipse_timing/tess_eclipse_centres.csv")
    timings = timings[timings.oid == 658204200002564]
    maxima = pd.read_csv(data / "changing_maxima/annual_maxima.csv")
    maxima = maxima[maxima.oid == 823214400001602]
    assert len(obs) == 1457 and fit.phase.notna().all()
    assert (timings.groupby("eclipse").sector.nunique() == 7).all()
    assert len(timings) == 14 and len(maxima) == 16
    assert not maxima.duplicated(["band", "year"]).any()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#495a63", "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.65, "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(6.5, 4.85))
    gs = fig.add_gridspec(2, 2, left=.105, right=.975, bottom=.105, top=.867,
                          hspace=.89, wspace=.47, height_ratios=[1.04,1])
    a = fig.add_subplot(gs[0,:])
    b = fig.add_subplot(gs[1,0])
    c = fig.add_subplot(gs[1,1])
    def head(ax, letter, title, subtitle):
        ax.set_title(f"{letter}   {title}", loc="left", fontweight="bold", fontsize=9, pad=20)
        ax.text(0, 1.065, subtitle, transform=ax.transAxes, fontsize=7.4, color="#485961")
    def fmt(ax):
        ax.tick_params(direction="out", length=2.5, width=.65, pad=2.8)
        ax.axhline(0, color="#b4bbc0", ls=(0,(3,3)), lw=.55, zorder=0)
    for ax in [a,b,c]:
        fmt(ax)
    head(a, "a", "Secondary period", "ZTF 766204400015360  |  ZTF r")
    a.scatter(obs.phase, obs.secondary_isolated_mag, c="#a8b3ba", s=2.3,
              alpha=.55, linewidths=0, rasterized=False, zorder=1)
    # Use the inverse-variance weighting and 0.015-mag floor of the original display.
    phase = obs.phase.to_numpy()
    resid = obs.secondary_isolated_mag.to_numpy()
    err = np.hypot(obs.magerr.to_numpy(), .015)
    nbin = 24
    xp, yp = [], []
    for i in range(nbin):
        m = (phase >= i/nbin) & (phase < (i+1)/nbin)
        if np.count_nonzero(m) >= 3:
            xp.append((i+.5)/nbin)
            yp.append(np.average(resid[m], weights=err[m]**-2))
    a.plot(fit.phase, fit.model_mag, color=INK, lw=1.15, zorder=3)
    a.scatter(xp, yp, marker="o", c=BLUE, edgecolors="white", linewidths=.46, s=14, zorder=4)
    a.invert_yaxis(); a.set_xlim(0,1); a.set_xticks([0,.25,.5,.75,1],["0","0.25","0.5","0.75","1"])
    a.set_yticks([-.15,-.10,-.05,0,.05,.10])
    a.set_xlabel("Phase of 1.3951291 h signal (cycles)")
    a.set_ylabel("Residual (mag)")
    head(b, "b", "Eclipse timing", "GSC 02388-00002  |  TESS")
    head(c, "c", "Unequal maxima", "ZTF 823214400001602  |  ZTF g and r")
    for typ, clr, mk, fill in [("primary", BLUE,"o",BLUE),("secondary", ORANGE,"s","white")]:
        t = timings[timings.eclipse == typ].sort_values("epoch_bmjd_tdb")
        b.errorbar(t.epoch_bmjd_tdb-59000, t.oc_minutes, yerr=t.error_minutes,
                   fmt=mk, color=clr, mfc=fill, mec=clr, mew=.8, ms=3.3, capsize=1.6, elinewidth=.7,
                   label=typ.capitalize(), zorder=3)
    b.set_ylabel("Eclipse O−C (min)")
    b.set_xlabel(r"BJD$_{\mathrm{TDB}}$ − 2,459,000.5 (d)")
    b.set_xticks([0,500,1000,1500]); b.set_yticks([-10,-5,0,5,10]); b.set_ylim(-13,13)
    for band, clr, mk, fill, off in [("g",BLUE,"o",BLUE,-.085),("r",ORANGE,"s","white",.085)]:
        t = maxima[maxima.band == band].sort_values("year")
        c.errorbar(t.year+off, t.contrast_mag, yerr=t.error_mag, fmt=mk, color=clr,
                   mfc=fill, mec=clr, mew=.8, ms=3.3, capsize=1.6, elinewidth=.7,
                   label=f"ZTF {band}", zorder=3)
    c.set_ylabel(r"$m_{A}-m_{B}$ (mag)")
    c.set_xlabel("Year bin"); c.set_xticks([2018,2020,2022,2024])
    c.set_ylim(-.13,.043); c.set_yticks([-.12,-.08,-.04,0,.04])
    # Keep legends outside the data area.
    for ax, entries in [(b,["Primary","Secondary"]), (c,["ZTF g","ZTF r"])]:
        handles = [Line2D([],[], marker=mk, ls="none", mec=clr, mfc=fill, mew=.8, ms=3.7)
                   for mk,clr,fill in [("o",BLUE,BLUE),("s",ORANGE,"white")]]
        ax.legend(handles, entries, loc="lower left", bbox_to_anchor=(0,-.71),
                  frameon=False, ncol=2, borderaxespad=0, handlelength=1,
                  columnspacing=1, handletextpad=.25, fontsize=7)
    # Bottom legends fit in the margin below axis labels.
    for ax in [b,c]:
        legend=ax.get_legend()
        legend.set_bbox_to_anchor((0,-.58),transform=ax.transAxes)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf","png"]:
        fig.savefig(out/f"variability_overview.{ext}", dpi=300,
                    bbox_inches="tight", pad_inches=.04, facecolor="white")
    plt.close(fig)
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--out-dir", type=Path, default=ROOT / "figures")
    args=p.parse_args()
    main(args.data_dir,args.out_dir)
