"""Materialize inference exports for checkpoints that have only native weights."""
import re
from pathlib import Path

import onnx
import torch

from checkpoint_inventory import CACHE, WORK, graph_signature, read
from master_inventory import ROOT, sha


def historical_model(weights):
    from example_train import WorldModel
    from train_strong import WorldModel as Strong
    if "action_mask" in weights:
        from lewm import LeWorldModel
        # The archived challenge trainer defaults to four heads. The rest is explicit in tensor shapes.
        enc = "encoder.blocks."
        if not any(k.startswith(enc) for k in weights):
            raise ValueError("Unrecognized historical LeWM key layout")
        dims = weights["encoder.patch_embed.weight"].shape
        def depth(prefix):
            return 1+max(int(k.removeprefix(prefix).split(".")[0]) for k in weights if k.startswith(prefix))
        def shape(prefix, suffix):
            return next(w.shape for k,w in weights.items() if k.startswith(prefix) and k.endswith(suffix))
        pred = next(p for p in ("predictor.blocks.","predictor.transformer.blocks.")
                    if any(k.startswith(p) for k in weights))
        attn = shape(enc,"to_qkv.weight")
        pred_attn = shape(pred,"to_qkv.weight")
        enc_mlp = shape(enc,"mlp.net.1.weight")
        pred_mlp = shape(pred,"mlp.net.1.weight")
        proj = weights["projector.net.0.weight"].shape
        return LeWorldModel(dim=dims[0],enc_depth=depth(enc),enc_heads=4,enc_dim_head=attn[0]//12,
                            enc_mlp=enc_mlp[0],patch=dims[-1],pred_depth=depth(pred),pred_heads=4,
                            pred_dim_head=pred_attn[0]//12,pred_mlp=pred_mlp[0],proj_hidden=proj[0])
    if "encoder.coord" in weights:
        return Strong(dim=weights["predictor.mlp.6.bias"].numel(),hidden=weights["predictor.mlp.0.bias"].numel(),
                      channels=tuple(weights[f"encoder.down{i}.0.bias"].numel() for i in (1,2,3)))
    return WorldModel(dim=weights["predictor.mlp.6.bias"].numel(),width=weights["encoder.conv.0.bias"].numel(),
                      hidden=weights["predictor.mlp.0.bias"].numel(),action_encoder="action_encoder.affine.weight" in weights)


def load_model(row):
    from variants import ablations, reference
    from final_candidates import build_candidate
    cp=Path(row["native_path"])
    assert sha(cp)==row["native_sha256"], f"Native file changed: {cp}"
    d=torch.load(cp,map_location="cpu",weights_only=False)
    state=d.get("state_dict",d.get("model",d))
    if any(k.startswith("backbone.") for k in state):
        state={k.removeprefix("backbone."):v for k,v in state.items() if k.startswith("backbone.")}
    name=row["architecture_id"]
    candidate=read(Path(row["candidate_config_path"])) if row["candidate_config_path"] else {}
    cfg=read(Path(row["config_path"])) if row["config_path"] else {}
    if cp.is_relative_to(CACHE):
        model=historical_model(state)
    elif candidate.get("candidate"):
        model=build_candidate(candidate["candidate"])
    elif name in {"F1","F2","F3","F4","F5","G1","G2","G3","G4","G5","G6","G7","W1"}:
        model=build_candidate(name)
    elif row["campaign"]=="campaign-stages23" and name.startswith("E"):
        from variants import encoder_model
        model=encoder_model(name,0)
    elif row["campaign"]=="campaign-stages23" and name.startswith("P"):
        from cache_reference import load_encoder
        from shared import BOOTSTRAP_MODEL
        from variants import FrozenSubmission, predictor
        model=predictor(name)
        model.load_state_dict(state,strict=True)
        return FrozenSubmission(name,model,load_encoder(BOOTSTRAP_MODEL)).eval()
    elif row["campaign"]=="campaign-stages45":
        from warm_variants import create_model
        model=create_model(name)
    elif any(k.startswith("encoder.net.") for k in state) or cfg.get("encoder"):
        model=ablations.WorldModel(cfg.get("encoder","cnn"),cfg.get("predictor","mlp"))
    else:
        model=historical_model(state)
    model.load_state_dict(state,strict=True)
    return model.eval()


def materialize(row):
    from example_train import export
    import numpy as np
    import onnxruntime as ort

    out=WORK/"exports"/row["checkpoint_id"]
    out.mkdir(parents=True,exist_ok=True)
    path=out/"model.onnx"
    if not path.exists():
        model=load_model(row)
        temp=out/"model.partial.onnx"
        export(model,temp)
        try:
            model_proto=onnx.load(temp)
            onnx.checker.check_model(model_proto)
            opts=ort.SessionOptions()
            opts.intra_op_num_threads=1
            opts.inter_op_num_threads=1
            session=ort.InferenceSession(str(temp),opts,providers=["CPUExecutionProvider"])
            rng=np.random.default_rng(20261130)
            frames=rng.random((64,3,3,64,64),dtype=np.float32)
            actions=rng.uniform(-1,1,(64,5,10)).astype(np.float32)
            with torch.inference_mode():
                native=model(torch.from_numpy(frames),torch.from_numpy(actions)).numpy()
            np.testing.assert_allclose(session.run(None,dict(frames=frames,actions=actions))[0],native,
                                       rtol=.004,atol=.001)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    model_proto=onnx.load(path)
    sig,enc=graph_signature(model_proto)
    return dict(onnx_path=str(path),onnx_sha256=sha(path),encoder_signature=enc,export_signature=sig,
                latent_dim=model_proto.graph.output[0].type.tensor_type.shape.dim[-1].dim_value,
                onnx_bytes=path.stat().st_size,basis="recovered_onnx_native_parity")
