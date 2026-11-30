"""Check the next optimizer update after serializing and restoring each small smoke run."""
import io
from types import SimpleNamespace

import torch
from stable_pretraining.losses.utils import VCRegLoss

from breakthrough_campaign import ROUND_Z, Z_RUNS
from corpus_loader import episode_split, load
from final_candidates import CandidateWindows, build_candidate, training_forward
from lewm import SIGReg
from shared import CORPUS, write_json


def restore(name, payload):
    model = build_candidate(name)
    model.load_state_dict(payload["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 24576)
    optimizer.load_state_dict(payload["optimizer"])
    schedule.load_state_dict(payload["scheduler"])
    return model, optimizer, schedule


def update(state, batch):
    model, optimizer, schedule = state
    module = SimpleNamespace(backbone=model, vcreg=VCRegLoss(std_coeff=25,cov_coeff=1),
                             sigreg=SIGReg(), trainer=SimpleNamespace(global_step=2), log_dict=lambda *a,**k: None)
    optimizer.zero_grad(set_to_none=True)
    loss = training_forward(module,batch,"train","ref_nce8x")["loss"]
    loss.backward()
    optimizer.step()
    schedule.step()
    return loss.detach()


def verify():
    torch.set_num_threads(2)
    corpus = load(CORPUS)
    train,_ = episode_split(corpus,.1)
    record = {}
    for name in Z_RUNS:
        path = ROUND_Z/"validation"/name/"smoke.pt"
        original = torch.load(path, map_location="cpu", weights_only=True)
        continuation = restore(name, original)
        buffer = io.BytesIO()
        model, optimizer, schedule = continuation
        torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),
                    "scheduler":schedule.state_dict()},buffer)
        buffer.seek(0)
        reconstructed = restore(name,torch.load(buffer,weights_only=True))
        batch = next(iter(torch.utils.data.DataLoader(CandidateWindows(corpus,train,name),batch_size=4)))
        torch.manual_seed(172)
        a = update(continuation,batch)
        torch.manual_seed(172)
        b = update(reconstructed,batch)
        torch.testing.assert_close(a,b,atol=0,rtol=0)
        for x,y in zip(continuation[0].state_dict().values(), reconstructed[0].state_dict().values()):
            torch.testing.assert_close(x,y,atol=0,rtol=0)
        assert continuation[2].state_dict()==reconstructed[2].state_dict()
        record[name] = {"next_update_matches": True, "next_loss": a.item(),
                        "schedule_epoch": continuation[2].last_epoch, "device":"CPU"}
        print(name,record[name],flush=True)
    write_json(ROUND_Z/"validation"/"resume_parity.json",record)


if __name__ == "__main__":
    verify()
