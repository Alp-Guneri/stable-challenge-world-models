"""Physical readouts and heatmap diagnostics for structured checkpoints."""
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

from data import SCENES
from final_candidates import build_candidate
from probe import score
from proxy_eval import normalize, retrieval_hits
from shared import CORPUS, create_split, load, windows_path, write_json
from structured_models import PARTS
from variants import reference


def features(x):
    x=x.astype(float)
    center=x.mean(0)
    centered=x-center
    spectrum=np.linalg.eigvalsh(centered.T@centered/(len(x)-1)).clip(0)
    share=spectrum/max(spectrum.sum(),1e-12)
    active=share[share>0]
    return dict(rms=float(np.sqrt((x*x).mean())),variance=float(spectrum.mean()),
                effective_rank=float(np.exp(-(active*np.log(active)).sum())) if active.size else 0.,
                top_eigen_fraction=float(share.max()))


def readout(x,y,fit,val):
    center=x[fit].mean(0)
    scale=x[fit].std(0).clip(min=1e-5)
    z=(x-center)/scale
    candidates=[]
    y_scale=y[fit].std(0).clip(min=1e-5)
    for alpha in (.01,1.,30.):
        model=Ridge(alpha=alpha).fit(z[fit],y[fit])
        err=(((model.predict(z[val])-y[val])/y_scale)**2).mean()
        candidates.append((err,alpha,model))
    _,alpha,model=min(candidates,key=lambda item:item[0])
    return alpha,lambda latent:model.predict((latent-center)/scale)


@torch.inference_mode()
def diagnose(checkpoint,name,output):
    torch.set_num_threads(2)
    payload=torch.load(checkpoint,map_location="cpu",weights_only=False)
    model=build_candidate(name).eval()
    state=payload.get("model")
    if state is None:
        state={k.removeprefix("backbone."):v for k,v in payload["state_dict"].items() if k.startswith("backbone.")}
    model.load_state_dict(state,strict=True)
    del payload
    data=load(CORPUS)
    with np.load(windows_path()) as arrays:
        tags,states,actions=[arrays[k] for k in ("tags","state","actions")]
    split=create_split()
    episodes=np.concatenate([split["episodes_by_scene"][s]["screen"] for s in SCENES])
    test=np.flatnonzero(np.isin(tags[:,0],episodes))
    dev=np.flatnonzero(tags[:,3]<2)
    t=tags[:,-1]
    time=np.r_[t[dev],t[test],(t[test,None]+np.arange(1,6)*5).ravel()]
    unique,inverse=np.unique(time,return_inverse=True)
    def clips(times):
        return reference.to_model_frames(torch.from_numpy(data.frames[times[:,None]+np.array([-10,-5,0])]))
    encoded=torch.cat([model.encoder.embed(clips(chunk))[:,0]
                       for chunk in np.array_split(unique, max(1,len(unique)//64))]).numpy()[inverse]
    x_dev=encoded[:len(dev)]
    current,truth=np.split(encoded[len(dev):],[len(test)])
    truth=truth.reshape(len(test),5,-1)
    pred=torch.cat([model(clips(t[rows]),torch.from_numpy(actions[rows]))
                    for rows in np.array_split(test,max(1,len(test)//64))]).numpy()
    # Independently chunked encoder/rollout batches can select different FP32 CPU kernels.
    np.testing.assert_allclose(current,pred[:,0],atol=2e-4,rtol=2e-4)
    current=pred[:,0]
    initial_environment=pred[:,:1,32:64]
    np.testing.assert_array_equal(pred[:,:,32:64],np.broadcast_to(initial_environment,(len(test),6,32)))
    pred=pred[:,1:]
    spans=np.cumsum([0,*PARTS])
    reports,storage=[],[]
    observed=tags[test,2]
    dev_targets=states[dev,0][:,[0,3]].reshape(len(dev),4)
    for k,(left,right) in enumerate(zip(spans,spans[1:])):
        component="pver"[k]
        ids=np.arange(left,right)
        others=np.r_[np.arange(left),np.arange(right,256)]
        for scene_i,scene_name in enumerate(SCENES):
            mask=observed==scene_i
            fit=(tags[dev,2]==scene_i)&(tags[dev,3]==0)
            val=(tags[dev,2]==scene_i)&(tags[dev,3]==1)
            alpha,decode=readout(x_dev[:,ids],dev_targets,fit,val)
            now=decode(current[mask][:,ids])
            for target,sl in (("position",slice(0,2)),("velocity",slice(2,4))):
                reports.append(dict(component=component,scene=scene_name,horizon=0,target=target,phase="encoded",
                                    ridge_alpha=alpha,**score(states[test[mask],0,0 if target=="position" else 3],now[:,sl])))
            for h in range(5):
                a=truth[mask,h][:,ids]
                b=pred[mask,h][:,ids]
                physical=states[test[mask],h+1]
                own=tags[test[mask],0]
                storage.append(dict(component=component,scene=scene_name,horizon=(h+1)*5,
                                    latent_mse=float(((a-b)**2).mean()),
                                    truth_encoded_drift=float(((a-current[mask][:,ids])**2).mean()),
                                    predicted_drift=float(((b-current[mask][:,ids])**2).mean()),
                                    latent_cosine=float((normalize(a)*normalize(b)).sum(-1).mean()),
                                    solo_top1=retrieval_hits(normalize(b),normalize(a),own).mean(),
                                    without_top1=retrieval_hits(normalize(pred[mask,h][:,others]),normalize(truth[mask,h][:,others]),own).mean(),
                                    outside_coordinate_bounds=float((np.abs(b)>1).mean()) if component=="p" else None,
                                    **features(a)))
                for phase,array in (("encoded",a),("predicted",b)):
                    decoded=decode(array)
                    for target,sl in (("position",slice(0,2)),("velocity",slice(2,4))):
                        reports.append(dict(component=component,scene=scene_name,horizon=(h+1)*5,target=target,phase=phase,
                                            ridge_alpha=alpha,**score(physical[:,0 if target=="position" else 3],decoded[:,sl])))
    pd.DataFrame(reports).to_csv(output/"component_probes.csv",index=False)
    pd.DataFrame(storage).to_csv(output/"components.csv",index=False)
    e=current[:,32:64]
    means=np.asarray([x_dev[(tags[dev,2]==s)&(tags[dev,3]==0),32:64].mean(0) for s in range(2)])
    nearest=((e[:,None]-means[None])**2).mean(-1).argmin(1)
    examples=np.r_[[np.flatnonzero(observed==s)[0] for s in range(2)],
                   [np.flatnonzero(observed==s)[-1] for s in range(2)]]
    position,_,maps=model.encoder.spatial_features(clips(t[test[examples]]))
    fmap=maps[:,-1].flatten(2).numpy()
    gram=normalize(fmap) @ normalize(fmap).transpose(0,2,1)
    pair=float(gram[:,np.triu_indices(8,1)[0],np.triu_indices(8,1)[1]].mean())
    write_json(output/"structured.json",{"environment_encoding":features(e),"nearest_environment_accuracy":float((nearest==observed).mean()),
               "environment_copy_max_error":float(np.max(np.abs(pred[:,:,32:64]-initial_environment))),
               "mean_pairwise_heatmap_cosine_on_plotted_examples":pair})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(examples),9,figsize=(13,6.7),layout="constrained")
    for row,j in enumerate(examples):
        rgb=data.frames[t[test[j]]]
        axes[row,0].imshow(rgb)
        axes[row,0].set_title(SCENES[observed[j]],fontsize=8)
        for heat in range(8):
            ax=axes[row,heat+1]
            ax.imshow(rgb)
            ax.imshow(maps[row,-1,heat],cmap="magma",extent=(0,63,63,0),alpha=.55)
            px,py=(position[row,-1].reshape(8,2)[heat].numpy()+1)*31.5
            ax.scatter([px],[py], marker="+",s=24,c="cyan")
            if row==0:
                ax.set_title(f"Heatmap {heat+1}",fontsize=8)
        for ax in axes[row]:
            ax.set_axis_off()
    fig.savefig(output/"heatmaps.png",dpi=125)
    plt.close(fig)
