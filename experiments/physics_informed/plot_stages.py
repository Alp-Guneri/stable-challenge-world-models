"""Plot matched initial screening rollouts with separate environments and units."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from shared import STAGE

RUNS=STAGE.parent/"campaign-stages23"
TARGETS=(("predicted_displacement_mlp_rmse","Displacement RMSE (px)"),
         ("predicted_velocity_mlp_rmse","Velocity RMSE (px/step)"))


def plot():
    data=pd.read_csv(RUNS/"horizons.csv")
    for family in ("P","E"):
        fig,axs=plt.subplots(2,2,figsize=(10,7.4),sharex=True,layout="constrained")
        for i,scene in enumerate(("green_maze","red_wall")):
            match=data[(data.scene==scene)&(data.paths=="all")&(data.updates==4096)]
            match=match[match.variant.str.startswith(family)]
            if family=="P":
                bench=data[(data.scene==scene)&(data.paths=="all")&(data.variant=="R24")]
                match=pd.concat([bench,match])
            for j,(metric,label) in enumerate(TARGETS):
                ax=axs[i,j]
                for variant,points in match.groupby("variant"):
                    ref=variant in (family+"0","R24")
                    ax.plot(points.horizon,points[metric],"o--" if ref else "o-",label=variant,
                            lw=1.8 if ref else 1.3,ms=3,color="black" if variant=="R24" else None)
                values=match[metric].dropna()
                if len(values) and values.min()>0 and values.max()/values.min()>25:
                    ax.set_yscale("log")
                    label += " · log scale"
                ax.set_ylabel(label)
                ax.set_xticks([5,10,15,20,25])
                ax.grid(alpha=.2)
                if j==0:
                    ax.set_title("Green U-maze" if i==0 else "Red wall",loc="left")
                if i==1:
                    ax.set_xlabel("Environment steps")
        fig.legend(*axs[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=7)
        fig.savefig(RUNS/f"stage{'2' if family=='P' else '3'}-rollouts.png",dpi=180)
        plt.close(fig)


if __name__=="__main__":
    plot()
