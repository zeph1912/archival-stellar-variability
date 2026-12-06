"""Render the sector 59 field and periodic difference map of GSC 02388-00002.
Usage at artifact root: python make_gsc_field.py
Or use --input /path/to/v6_gsc_s59_pixels.npz --out-dir /path/to/figures.
The data product is regenerated from the archived TESS cutout by the artifact's
analysis/gsc/src/pixels_v6.py, part of the analysis/gsc reproduction pipeline.
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib import patheffects as pe

ROOT=Path(__file__).resolve().parent
def main(infile, out):
    with np.load(infile,allow_pickle=False) as d:
        med,delta,xy = (d[k] for k in ["median","difference","target_xy"])
    assert med.shape==delta.shape==(11,11)
    assert all(np.isfinite(x).all() for x in (med,delta,xy))
    # Fixed linear scales. Both include the full range of their respective arrays.
    assert 170<=med.min() and med.max()<=680 and -1<=delta.min() and delta.max()<=50
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":8,
                         "xtick.labelsize":7,"ytick.labelsize":7,"axes.linewidth":.65,"pdf.fonttype":42})
    fig,axs=plt.subplots(1,2,figsize=(6.5,3.50))
    fig.subplots_adjust(left=.10,right=.985,bottom=.25,top=.84,wspace=.25)
    letters=("a","b")
    titles=("Median TESS image","Bright minus faint phase")
    # Fractional region of a conventional blue-white-red ramp, with flux zero
    # at neutral white. A constant scale per unit flux is used for both signs.
    cmap0=plt.colormaps["RdBu_r"]
    sub=colors.LinearSegmentedColormap.from_list(
        "signed_abbreviated",cmap0(np.linspace(.49,1.,513)),N=513)
    for j,(ax,z,cm,limits) in enumerate(zip(axs,(med,delta),("cividis",sub),((170,680),(-1,50)))):
        im=ax.imshow(z,origin="lower",interpolation="nearest",cmap=cm,vmin=limits[0],vmax=limits[1])
        # The ring locates an astrometric coordinate, not the photometric aperture.
        ax.plot(xy[0],xy[1],"o",markersize=7,mfc="none",mec="white",mew=.85,
                path_effects=[pe.Stroke(linewidth=1.65,foreground="#223541"),pe.Normal()])
        ax.set_xticks([0,2,4,6,8,10]);ax.set_yticks([0,2,4,6,8,10])
        ax.set_xlim(-.5,10.5);ax.set_ylim(-.5,10.5);ax.set_xlabel("Cutout column (pixel)")
        if not j:ax.set_ylabel("Cutout row (pixel)")
        ax.tick_params(length=2.5,width=.65,pad=2)
        ax.set_title(f"{letters[j]}   {titles[j]}",loc="left",fontweight="bold",fontsize=9,pad=6)
        x0,y0,w,h=ax.get_position().bounds
        cb=fig.colorbar(im,cax=fig.add_axes([x0,y0-.177,w,.034]),orientation="horizontal")
        cb.set_ticks(([200,300,400,500,600] if j==0 else [0,10,20,30,40,50]))
        cb.ax.tick_params(length=2,width=.55,pad=2)
        cb.set_label(("Median flux" if j==0 else "Difference flux")+r" (e$^{-}$ s$^{-1}$ pixel$^{-1}$)",labelpad=1.5)
        cb.outline.set_linewidth(.5)
    out.mkdir(parents=True,exist_ok=True)
    for ext in ["pdf","png"]:
        fig.savefig(out/f"gsc_field.{ext}",dpi=300,bbox_inches="tight",pad_inches=.045,facecolor="white")
    plt.close(fig)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    inp=ROOT/"data/eclipse_timing/v6_gsc_s59_pixels.npz"
    p.add_argument("--input",type=Path,default=inp if inp.exists() else ROOT/inp.name)
    p.add_argument("--out-dir",type=Path,default=ROOT/"figures")
    a=p.parse_args();main(a.input,a.out_dir)
