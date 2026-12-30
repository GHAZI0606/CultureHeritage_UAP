"""Generate editable source data and static charts for the README."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from .data import ARTIFACTS
from .inference import read_metrics

def export_figures(where=ARTIFACTS):
    from pathlib import Path
    where=Path(where)
    m=read_metrics(where)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    data=pd.DataFrame(m["results"]).T[["accuracy","precision_macro","recall_macro","f1_macro"]]
    fig,ax=plt.subplots(figsize=(9,4.5))
    data.T.plot.bar(ax=ax,color=["#617D73","#B87C43"],width=.68)
    ax.set_ylim(0,1.07);ax.set_ylabel("Score");ax.set_xlabel("")
    ax.set_xticklabels(["Accuracy","Precision macro","Recall macro","F1 macro"],rotation=0)
    ax.legend(loc="lower right")
    for bars in ax.containers: ax.bar_label(bars,fmt="%.3f",padding=2,fontsize=9)
    ax.set_title("Model comparison · held-out test set",loc="left",fontweight="bold")
    fig.tight_layout();fig.savefig(where/"model_comparison.png",dpi=160);plt.close(fig)
    for name,arr in m["confusion_matrices"].items():
        cm=np.array(arr);fig,ax=plt.subplots(figsize=(8,6))
        ax.imshow(cm,cmap="YlGnBu")
        ax.set_xticks(range(len(m["classes"])),m["classes"],rotation=35,ha="right")
        ax.set_yticks(range(len(m["classes"])),m["classes"])
        for i in range(len(cm)):
            for j in range(len(cm)):
                ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=9,
                        color="white" if cm[i,j]>cm.max()*.5 else "#222")
        ax.set_xlabel("Predicted category");ax.set_ylabel("Actual category")
        ax.set_title(f"Confusion matrix · {name}",fontweight="bold")
        fig.tight_layout();fig.savefig(where/("confusion_"+("random_forest" if name=="Random Forest" else "xgboost")+".png"),dpi=160);plt.close(fig)
    counts=pd.Series(m["audit"]["clean_classes"]).sort_values()
    fig,ax=plt.subplots(figsize=(8,4.5));counts.plot.barh(ax=ax,color="#617D73")
    ax.set_title("Clean dataset · class distribution",loc="left",fontweight="bold")
    ax.set_xlabel("Artworks");ax.bar_label(ax.containers[0],padding=3);ax.set_xlim(0,counts.max()*1.16)
    fig.tight_layout();fig.savefig(where/"class_distribution.png",dpi=160);plt.close(fig)

if __name__=="__main__": export_figures()
