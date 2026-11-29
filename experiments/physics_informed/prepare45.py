"""Prepare development-only signed velocity labels and audit RGB routing on screening."""
import numpy as np

from frozen_data import open_cache
from shared import CORPUS,HOLDOUT_START,STAGE,create_split,load,windows_path,write_json
from data import track

RUN=STAGE.parent/"campaign-stages45"


def prepare():
    corpus=load(CORPUS)
    cached=open_cache()
    idx=cached["absolute_index"]
    assert cached["episode"].max()==HOLDOUT_START-1
    dev_end=corpus.offsets[HOLDOUT_START]
    positions=np.zeros((dev_end,2),np.float32)
    positions[idx]=cached["position_px"]
    for episode in range(HOLDOUT_START):
        start=corpus.offsets[episode]
        positions[start+5:start+10]=track(corpus.frames[start+5:start+10],int(corpus.lengths[episode]==100))
    mean=(positions[idx]-positions[idx-5])/5
    one=cached["velocity_px_per_step"]
    arrays={}
    for key,x in (("mean",mean),("one",one)):
        center,scale=x.mean(0),x.std(0)
        assert np.isfinite(x).all() and (scale>0).all()
        values=np.zeros_like(positions)
        values[idx]=(x-center)/scale
        arrays[key]=values
        arrays[key+"_stats"]=np.stack((center,scale))
    temporary=RUN/"velocity-targets.partial.npz"
    np.savez(temporary,**arrays)
    temporary.replace(RUN/"velocity-targets.npz")
    split=create_split()
    screen={i for scenes in split["episodes_by_scene"].values() for i in scenes["screen"]}
    with np.load(windows_path()) as labels:
        tags=labels["tags"]
    groups={}
    for name,indices,scene in [("development",idx,cached["scene"]),
                               ("screen",tags[np.isin(tags[:,0],list(screen)),-1],
                                tags[np.isin(tags[:,0],list(screen)),2])]:
        confusion=np.zeros((2,2),np.int64)
        counts={0:[],1:[]}
        for start in range(0,len(indices),4096):
            rows=indices[start:start+4096]
            sample=corpus.frames[rows,4::8,4::8]
            votes=(np.ptp(sample,axis=-1)>=20).sum((1,2))
            labels=scene[start:start+4096]
            np.add.at(confusion,(labels,(votes>=32).astype(int)),1)
            for k in (0,1):
                counts[k].extend(votes[labels==k].tolist())
        groups[name]={"windows":len(indices),"accuracy":float(confusion.trace()/confusion.sum()),
                      "confusion_rows_true_cols_pred_red_green":confusion.tolist(),
                      "red_chroma_votes_min_max":[int(min(counts[0])),int(max(counts[0]))],
                      "green_chroma_votes_min_max":[int(min(counts[1])),int(max(counts[1]))]}
    report={"fit_episode_range":[0,HOLDOUT_START-1],"velocity_labels":len(idx),
            "velocity_normalization":{"mean":arrays["mean_stats"].tolist(),"one":arrays["one_stats"].tolist()},
            "normalization_rows":["mean_xy","standard_deviation_xy"],"routing":groups}
    write_json(RUN/"data-audit.json",report)
    print(report,flush=True)


if __name__=="__main__":
    prepare()
