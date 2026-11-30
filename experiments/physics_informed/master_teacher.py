"""Architecture-specific teacher forcing checked against the exact ONNX rollout."""
import numpy as np
import torch

from master_inventory import sha
from shared import ROOT


@torch.inference_mode()
def teacher(record, frames, times, actions, current, target, prediction, module=None):
    if not record["training_checkpoint"]:
        return None,"No matched native training checkpoint"
    from final_candidates import REPLICATIONS, build_candidate
    from variants import ablations, reference
    from warm_variants import scene_from_frame

    torch.set_num_threads(2)
    name=record["architecture_id"]
    reference_names={"nce8_s0","nce8_s1","ref_s1","reference_campaign"}
    mechanism=REPLICATIONS.get(name,name)
    if module is None:
        module=ablations.WorldModel("cnn","mlp") if name in reference_names else build_candidate(name)
        checkpoint=ROOT/record["training_checkpoint"]
        assert sha(checkpoint)==record["training_checkpoint_sha256"]
        payload=torch.load(checkpoint,map_location="cpu",weights_only=False)
        assert payload["global_step"]==int(record["optimizer_updates"])
        weights={k.removeprefix("backbone."):v for k,v in payload["state_dict"].items() if k.startswith("backbone.")}
        module.load_state_dict(weights,strict=True)
    module.eval()
    output=[]
    for ids in np.array_split(np.arange(len(times)),(len(times)+63)//64):
        f=reference.to_model_frames(torch.from_numpy(frames[times[ids,None]+np.arange(-10,26,5)]))
        a=torch.from_numpy(actions[ids])
        scene=scene_from_frame(f[:,2])
        p=module.predictor
        onnx_true=np.concatenate((current[ids,None],target[ids]),1)
        free=module(f[:,:3],a).numpy()
        np.testing.assert_allclose(free,np.concatenate((current[ids,None],prediction[ids]),1),rtol=.004,atol=.001)
        if record["spatial"]=="True":
            maps,z=module.encode(f)
        else:
            z=torch.from_numpy(onnx_true)
        np.testing.assert_allclose(z.numpy(),onnx_true,rtol=.004,atol=.001)
        roll=[]
        if mechanism=="W1":
            controls,modulations=p.conditioning(a)
        for k in range(5):
            start=z[:,k]
            block=a[:,k:k+1]
            if record["spatial"]=="True":
                if name=="Z1":
                    # Replace only the recurrent map/latent; keep the real initial code and original causal prefix.
                    from breakthrough_models import SpatialModel
                    y,_=SpatialModel.predict(module,start,maps[:,k],block,f[:,2])
                    base=z[:,0:1].expand(-1,5,-1).clone()
                    base[:,k]=y[:,0]
                    y=y[:,0]+p.correction(z[:,0],base,a)[:,k]
                else:
                    y=module.predict(start,maps[:,k],block,f[:,2])[0][:,0]
            elif name in ("X6","Y8"):
                base=p.base(start,block,scene)
                y=p.apply_correction(z[:,0],base,a,k)[:,0]
            elif name=="X7":
                from structured_models import PARTS
                y=start
                controls=block.reshape(len(start),5,2)
                scale,shift=p.action_encoder(controls).chunk(2,-1)
                for j,action in enumerate(controls.unbind(1)):
                    h=p.trunk(torch.cat((p.state_film(y*(1+scale[:,j])+shift[:,j],y,scene),action),-1))
                    position,motion,environment,residual=y.split(PARTS,-1)
                    motion=motion+p.motion(h)/5
                    position=position+p.position(torch.cat((h,motion),-1))/5
                    y=torch.cat((position,motion,environment,residual+p.residual(h)/5),-1)
            elif record["structured"]=="True":
                y=p(start,block,scene)[:,0]
            elif mechanism=="W1":
                y=start
                for j in range(5*k,5*k+5):
                    y=p.step(y,controls[:,j],modulations[:,j])
            elif mechanism in {"F1","P3"}:
                y=start
                for action in block.reshape(len(start),5,2).unbind(1):
                    y=y+p.cell(torch.cat((y,action),-1))/5
            elif mechanism in ("F3","F4","G5","G6","G7","D1","D2","D3"):
                y=p(start,block[:,0],scene)
            elif mechanism in ("F5","G1","H4","H5","X5"):
                y=p(start,block)[:,0]
            elif name in ("H1","H2","H3"):
                y=p(start,block,scene)[:,0]
            elif hasattr(p,"step") and hasattr(p,"window") and p.window==1:
                y=p.step(start[:,None],block)
            else:
                return None,"No validated one-transition adapter"
            roll.append(y)
        output.append(torch.stack(roll,1).numpy())
    forced=np.concatenate(output)
    np.testing.assert_allclose(forced[:,0],prediction[:,0],rtol=.004,atol=.001)
    return forced,"Matched native free rollout and first teacher transition to ONNX"


def legacy_onnx_teacher(record,data):
    """Run exact isolated transition slices for the archived residual ONNX models."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper
    from evaluate import to_input
    from master_extract import H, split_rows
    from shared import CORPUS, load, windows_path

    asset=ROOT/record["onnx_path"]
    assert sha(asset)==record["onnx_sha256"]
    model=onnx.load(asset)
    graph=model.graph
    producer={value:node for node in graph.node for value in node.output}
    final=producer[graph.output[0].name]
    assert final.op_type=="Concat", "The export has no explicit temporal concatenation"
    values=list(final.input)
    if len(values)==2 and producer[values[1]].op_type=="Concat":
        values=[values[0],*producer[values[1]].input]
    assert len(values)==6, "There are no five explicit exported transition boundaries"
    state_info=[(producer[v].input[0], False) if producer[v].op_type=="Unsqueeze" else (v, True)
                for v in values]
    controls=next(x for x in graph.input if x.name=="actions")
    frames_input=next(x for x in graph.input if x.name=="frames")
    size=int(record["exported_latent_dimension"])
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    opts.inter_op_num_threads=1
    sessions=[]
    for (inlet,in_time),(outlet,out_time) in zip(state_info,state_info[1:]):
        needed={outlet}
        keep=[]
        for node in reversed(graph.node):
            output=set(node.output)
            if output&needed and inlet not in output:
                keep.append(node)
                needed.update(node.input)
        assert inlet in needed and "actions" in needed, "No recurrence through this exported state boundary"
        input_state=helper.make_tensor_value_info(inlet,TensorProto.FLOAT,[64,1,size] if in_time else [64,size])
        output_state=helper.make_tensor_value_info(outlet,TensorProto.FLOAT,[64,1,size] if out_time else [64,size])
        used_inputs=[input_state,controls]
        if "frames" in needed:
            used_inputs.append(frames_input)
        sub=helper.make_graph(keep[::-1],"exact_transition",used_inputs,[output_state],
                              [v for v in graph.initializer if v.name in needed])
        proto=helper.make_model(sub,opset_imports=model.opset_import,ir_version=model.ir_version)
        onnx.checker.check_model(proto)
        session=ort.InferenceSession(proto.SerializeToString(),opts,providers=["CPUExecutionProvider"])
        sessions.append((session,in_time,out_time))
    with np.load(windows_path()) as raw:
        tags,actions=raw["tags"],raw["actions"]
    frames=load(CORPUS).frames if any(len(s.get_inputs())==3 for s,_,_ in sessions) else None
    lookup={i:j for j,i in enumerate(data["held_rows"])}
    result={}
    for split,ids in split_rows(tags).items():
        control=actions[ids]
        truth=data["encoded_targets"][[lookup[i] for i in ids]]
        initial=data["encoded_current"][ids]
        prior=np.concatenate((initial[:,None],truth),axis=1)
        forecast=data[f"{split}_forecast"]
        def apply(session,state,in_time,out_time):
            parts=[]
            for lo in range(0,len(ids),64):
                x,a=state[lo:lo+64],control[lo:lo+64]
                pad=64-len(x)
                x=np.pad(x,((0,pad),(0,0)),mode="edge")
                inputs={session.get_inputs()[0].name:x[:,None] if in_time else x,
                        "actions":np.pad(a,((0,pad),(0,0),(0,0)),mode="edge")}
                if len(session.get_inputs())==3:
                    times=np.pad(tags[ids[lo:lo+64],-1],(0,pad),mode="edge")
                    inputs["frames"]=to_input(frames[times[:,None]+[-10,-5,0]])
                pred=session.run(None,inputs)[0]
                parts.append((pred[:,0] if out_time else pred)[:64-pad])
            return np.concatenate(parts)
        free=initial
        forced=[]
        for k,(session,in_time,out_time) in enumerate(sessions):
            free=apply(session,free,in_time,out_time)
            np.testing.assert_allclose(free,forecast[:,k],atol=.001,rtol=.004)
            forced.append(apply(session,prior[:,k],in_time,out_time))
        result[split]=np.stack(forced,axis=1)
        np.testing.assert_allclose(result[split][:,0],forecast[:,0],atol=.001,rtol=.004)
    return result
