"""Forward invariants checked before launching Round Z."""
import torch


@torch.no_grad()
def validate_variant(model):
    name = model.candidate
    frames = torch.rand(3, 3, 3, 64, 64)
    actions = torch.randn(3, 5, 10)
    states, embeddings = model.encode(frames)
    side = 16 if name == "Z4" else 8
    assert states.shape == (3,1,32,side,side)
    output, prediction, aux = model.rollout_details(embeddings[:,0], states[:,0], actions, frames[:,2])
    assert output.shape == (3,5,256)
    assert prediction.shape == (3,5,32,side,side)
    if name == "Z1":
        torch.testing.assert_close(output, aux["uncorrected"], atol=0, rtol=0)
        assert aux["correction"].count_nonzero() == 0
    if name == "Z2":
        torch.testing.assert_close(prediction[:,:,:16], states[:,:,:16].expand(-1,5,-1,-1,-1), atol=0, rtol=0)
    if name == "Z3":
        state = states[:,0]
        zero = torch.zeros(3,2,8,8)
        torch.testing.assert_close(model.warp(state, zero), state, atol=0, rtol=0)
        zero[:,0] = -1   # sample one cell left, so content moves right
        expected = torch.cat((state[...,:1], state[...,:-1]), -1)
        torch.testing.assert_close(model.warp(state, zero), expected, atol=0, rtol=0)
        assert aux["offset"].count_nonzero() == 0
        torch.testing.assert_close(prediction[:,0], state+aux["residual"][:,0], atol=0, rtol=0)
