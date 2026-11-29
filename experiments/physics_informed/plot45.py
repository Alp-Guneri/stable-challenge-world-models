"""Plot the two Stage 4/5 selection metrics against the matched control."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from shared import STAGE

RUN=STAGE.parent/"campaign-stages45"


def plot():
    table=pd.read_csv(RUN/"ranked.csv")
    table=table[table.variant!="A0"].sort_values(["seed","steps","variant"])
    labels=[f"{r.variant} · {r.steps//1024}k · seed {r.seed}" for r in table.itertuples()]
    fig,ax=plt.subplots(1,2,sharey=True,figsize=(9,max(3.1,.39*len(table)+1)),layout="constrained")
    for i,r in enumerate(table.itertuples()):
        color="#226E91" if r.variant.startswith("D") else "#B75C29"
        ax[0].errorbar(r.delta_green_displacement,i,
                       xerr=[[r.delta_green_displacement-r.green_ci_low],[r.green_ci_high-r.delta_green_displacement]],
                       fmt="o",color=color,capsize=3,ms=5)
        ax[1].plot(r.delta_blend,i,"o",color=color,ms=5)
    ax[0].set_yticks(range(len(labels)),labels)
    ax[0].invert_yaxis()
    ax[0].set_xlabel("Change in green displacement RMSE (px)\nLower is better · 95% paired interval")
    ax[1].set_xlabel("Change in pooled blend\nHigher is better")
    for axis in ax:
        axis.axvline(0,ls="--",color="#888",lw=1)
        axis.grid(axis="x",alpha=.22)
    fig.savefig(RUN/"matched-effects.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    plot()
