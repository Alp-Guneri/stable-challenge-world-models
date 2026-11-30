"""Measure correction, specialization and transport on the fixed evaluation splits."""
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge, RidgeClassifier
from torch.nn import functional as F

from final_candidates import build_candidate
from proxy_eval import normalize, retrieval_hits
from shared import CORPUS, SCENES, create_split, load, windows_path
from variants import reference


@torch.inference_mode()
def diagnose(checkpoint, name, split, target):
    torch.set_num_threads(2)
    model = build_candidate(name).eval()
    weights = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict({k.removeprefix("backbone."): v for k,v in weights.items() if k.startswith("backbone.")})
    corpus = load(CORPUS)
    offsets = np.arange(-10,26,5)
    with np.load(windows_path()) as data:
        tags, actions, physical, clear = [data[k] for k in ("tags","actions","state","clear")]
    splits = create_split()["episodes_by_scene"]
    held = [e for scene in SCENES for e in splits[scene][split]]
    ids = np.flatnonzero(np.isin(tags[:,0],held))
    ref, pred, embedding, aux, physical_frames = [], [], [], {}, []
    for chunk in np.array_split(ids,(len(ids)+23)//24):
        frames = reference.to_model_frames(torch.from_numpy(corpus.frames[tags[chunk,-1,None]+offsets]))
        maps, z = model.encode(frames)
        Z, H, info = model.rollout_details(z[:,0], maps[:,0], torch.from_numpy(actions[chunk]), frames[:,2])
        ref.append(maps)
        pred.append(H)
        embedding.append((Z,z[:,1:]))
        for key, value in info.items():
            aux.setdefault(key,[]).append(value)
        if name in ("Z2","Z3"):
            physical_frames.append(frames[:,2])
    reference_maps, prediction = torch.cat(ref),torch.cat(pred)
    z, zt = [torch.cat(seq) for seq in zip(*embedding)]
    aux = {key:torch.cat(seq) for key,seq in aux.items()}
    rows = []
    for group, scene in enumerate(SCENES):
        selected = tags[ids,2] == group
        for k in range(5):
            for path in ("all","wall_clear","other"):
                keep = selected.copy()
                if path != "all":
                    keep &= clear[ids,k+1] if path == "wall_clear" else ~clear[ids,k+1]
                if not keep.any():
                    continue
                target_map = reference_maps[keep,k+1]
                estimated = prediction[keep,k]
                row = {"scene":scene,"horizon":5*(k+1),"paths":path,"windows":int(keep.sum()),
                       "map_shape":f"32x{estimated.shape[-1]}x{estimated.shape[-1]}",
                       "map_mse":float((estimated-target_map).square().mean()),
                       "target_temporal_mse":float((target_map-reference_maps[keep,k]).square().mean())}
                if name == "Z1":
                    row["correction_rms"] = float(aux["correction"][keep,k].square().mean().sqrt())
                    row["uncorrected_latent_mse"] = float((aux["uncorrected"][keep,k]-zt[keep,k]).square().mean())
                    row["corrected_latent_mse"] = float((z[keep,k]-zt[keep,k]).square().mean())
                if name == "Z3":
                    motion = aux["offset"][keep,k]
                    row["mean_offset_norm_cells"] = float(motion.norm(dim=1).mean())
                    row["offset_near_bound_fraction"] = float((motion.abs()>=3.8).float().mean())
                    for term in ("transport","residual"):
                        row[f"{term}_rms"] = float(aux[term][keep,k].square().mean().sqrt())
                if name == "Z2":
                    for label,bounds in (("static",slice(None,16)),("dynamic",slice(16,None))):
                        row[f"{label}_encoded_temporal_mse"] = float(
                            (target_map[:,bounds]-reference_maps[keep,k,bounds]).square().mean())
                        row[f"{label}_predicted_change_mse"] = float(
                            (estimated[:,bounds]-reference_maps[keep,0,bounds]).square().mean())
                        row[f"{label}_across_window_variance"] = float(target_map[:,bounds].var(0,unbiased=False).mean())
                rows.append(row)
    pd.DataFrame(rows).to_csv(target/"architecture_diagnostics.csv",index=False)
    retrieval = []
    if name in ("Z1","Z2"):
        episodes = tags[ids,0]
        for k in range(5):
            variants = {"full":(z[:,k],zt[:,k])}
            if name == "Z1":
                variants["uncorrected"] = (aux["uncorrected"][:,k],zt[:,k])
            else:
                for label,bounds in (("static",slice(None,16)),("dynamic",slice(16,None))):
                    variants[label] = (prediction[:,k,bounds].flatten(1), reference_maps[:,k+1,bounds].flatten(1))
            for label,(p,t) in variants.items():
                hits = retrieval_hits(normalize(p.numpy()),normalize(t.numpy()),episodes)
                retrieval.append({"readout":label,"horizon":5*(k+1),"top1":float(np.mean(hits))})
        pd.DataFrame(retrieval).to_csv(target/"architecture_retrieval.csv",index=False)
    if name == "Z2":
        branch_probes(model, corpus, tags, physical, ids, reference_maps[:,0], target)
        scale, shift = model.predictor.action(torch.zeros(1,5,10))
        state = reference_maps[:1,0]
        zero = torch.zeros(1,10)
        a,_ = model.transition(state,zero,scale[:,0],shift[:,0])
        other = torch.ones(1,5,10)
        scale,shift = model.predictor.action(other)
        b,_ = model.transition(state,other[:,0],scale[:,0],shift[:,0])
        pd.DataFrame([{"static_action_mse":float((a[:,:16]-b[:,:16]).square().mean()),
                       "dynamic_action_mse":float((a[:,16:]-b[:,16:]).square().mean())}]).to_csv(
                           target/"architecture_action_sensitivity.csv",index=False)
    if name == "Z3":
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        images = torch.cat(physical_frames)
        fig, axes = plt.subplots(2,5,figsize=(12,5),layout="constrained")
        x,y = np.meshgrid(np.arange(8)*8+3.5,np.arange(8)*8+3.5)
        for group,scene in enumerate(SCENES):
            subset = np.flatnonzero(tags[ids,2] == group)
            i = subset[aux["offset"][subset].square().mean((1,2,3,4)).argmax()]
            for k,ax in enumerate(axes[group]):
                ax.imshow(images[i].permute(1,2,0))
                d = aux["offset"][i,k].numpy()*8
                ax.quiver(x,y,d[0],d[1],color="yellow",angles="xy",scale_units="xy",scale=1)
                ax.set_title(f"{scene} +{5*(k+1)}")
                ax.axis("off")
        fig.suptitle("Z3 backward sampling offsets anchored to the initial image")
        fig.savefig(target/"architecture_offsets.png",dpi=130)
        plt.close(fig)


def branch_probes(model, corpus, tags, physical, ids, heldout_states, target):
    fitted = np.flatnonzero(tags[:,3] == 0)[::12]
    maps, backgrounds = [], {}
    for chunk in np.array_split(fitted,(len(fitted)+31)//32):
        x = reference.to_model_frames(torch.from_numpy(corpus.frames[tags[chunk,-1,None]+np.arange(-10,1,5)]))
        maps.append(model.encode(x)[0][:,0])
    mappings = torch.cat(maps)

    def geometry(rows):
        targets = []
        for ep in tags[rows,0]:
            if ep not in backgrounds:
                frames = corpus.episode(ep)[0][::4]
                median = np.median(frames,axis=0).astype(np.float32)/255
                backgrounds[ep] = median.reshape(8,8,8,8,3).mean((1,3)).flatten()
            targets.append(backgrounds[ep])
        return np.stack(targets)

    train_bg, test_bg = geometry(fitted),geometry(ids)
    rows = []
    for label,bounds in (("static",slice(None,16)),("dynamic",slice(16,None))):
        x = mappings[:,bounds].flatten(1).numpy()
        y = heldout_states[:,bounds].flatten(1).numpy()
        cls = RidgeClassifier(alpha=1).fit(x,tags[fitted,2])
        geometry_probe = Ridge(alpha=1).fit(x,train_bg)
        for group,scene in enumerate(SCENES):
            fit, test = tags[fitted,2] == group,tags[ids,2] == group
            for index,attribute in ((0,"position"),(3,"velocity")):
                probe = Ridge(alpha=1).fit(x[fit],physical[fitted[fit],0,index])
                error = probe.predict(y[test])-physical[ids[test],0,index]
                rows.append({"branch":label,"scene":scene,"target":attribute,
                             "ridge_rmse":float(np.sqrt(np.square(error).sum(1).mean())),
                             "scene_accuracy":float(cls.score(y[test],tags[ids[test],2])),
                             "background_rgb_rmse":float(np.sqrt(np.square(geometry_probe.predict(y[test])-test_bg[test]).mean()))})
    pd.DataFrame(rows).to_csv(target/"architecture_branch_probes.csv",index=False)
