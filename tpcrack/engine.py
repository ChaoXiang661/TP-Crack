import copy
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .config import seed_all,dump_json,sha256,ROOT
from .data import CrackDataset,validate_split,seed_worker
from .models import TPCrack
from .losses import total_loss,schedule
from .metrics import binary_metrics,aggregate

def make_teacher(student):
    memo={id(student.clip):student.clip}
    if student.has_priors and not isinstance(student.itspg.prototypes,torch.nn.Parameter):
        memo[id(student.itspg.prototypes)]=student.itspg.prototypes
    teacher=copy.deepcopy(student,memo)
    teacher.requires_grad_(False);teacher.eval()
    return teacher

@torch.no_grad()
def ema_update(teacher,student,decay):
    source=dict(student.named_parameters())
    for name,p in teacher.named_parameters():
        if source[name].requires_grad:
            p.mul_(decay).add_(source[name],alpha=1-decay)
    # Reconstruction convention: copy task BN running statistics, EMA parameters only.
    buffers=dict(student.named_buffers())
    for name,b in teacher.named_buffers():
        if not name.startswith("clip."):
            b.copy_(buffers[name])

def loader(root,records,cfg,mode,batch_size):
    ds=CrackDataset(root,records,cfg["data"]["image_size"],mode,cfg["data"]["mask_threshold"])
    return DataLoader(ds,batch_size=batch_size,shuffle=mode in ("train","unlabeled"),num_workers=cfg["data"]["workers"],worker_init_fn=seed_worker,drop_last=False)

def next_batch(iterator,dl):
    try: return next(iterator),iterator
    except StopIteration:
        iterator=iter(dl)
        return next(iterator),iterator

@torch.no_grad()
def evaluate_model(model,dl,device,cfg):
    model.eval();rows=[]
    for batch in dl:
        p=model(batch["image"].to(device))["logits"].sigmoid().cpu().numpy()[:,0]
        y=batch["mask"].numpy()[:,0]
        for name,prob,gt in zip(batch["id"],p,y):
            rows.append({"id":name,**binary_metrics(prob>=cfg["evaluation"]["threshold"],gt,cfg["evaluation"]["boundary_tolerance"])})
    return {**aggregate(rows),"per_image":rows}

def load_checkpoint(path,device="cpu"):
    checkpoint=torch.load(path,map_location="cpu",weights_only=True)
    cfg=checkpoint["config"]
    if checkpoint["prototype_sha256"]!=sha256(ROOT/"configs/prototypes.json"):
        raise ValueError("Prototype file changed since training")
    model=TPCrack(cfg,initialize_pretrained=False)
    if model.clip.fingerprint!=checkpoint["frozen_clip_sha256"]:
        raise ValueError("Frozen CLIP weights or encoded prototype features differ from checkpoint")
    model.load_task_state_dict(checkpoint["student"])
    return model.to(device),checkpoint

def train(cfg,data_root,split_path,output,device="cpu",resume=None,stop_after_epoch=None):
    seed_all(cfg["train"]["seed"])
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if not resume and (output/"last.pt").exists():
        raise FileExistsError("Output already has a checkpoint; use --resume or a fresh directory")
    split=json.loads(Path(split_path).read_text(encoding="utf-8"));validate_split(split,data_root)
    cfg=copy.deepcopy(cfg)
    cfg["data"]["label_fraction"]=split["label_fraction"]
    tc=cfg["train"]; teacher=None;start=1;best=-1.;history=[]
    if resume:
        model,ck=load_checkpoint(resume,device)
        if ck["split_sha256"]!=sha256(split_path) or ck["config"]!=cfg:
            raise ValueError("Resume requires identical config and split manifest")
    else:
        model=TPCrack(cfg).to(device);ck=None
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=tc["lr"],weight_decay=tc["weight_decay"])
    if ck:
        optimizer.load_state_dict(ck["optimizer"]);start=ck["epoch"]+1;best=ck["best_val_dice"]
        history=ck["history"]
        if ck["teacher"] is not None:
            teacher=make_teacher(model);teacher.load_task_state_dict(ck["teacher"])
        torch.set_rng_state(ck["rng_torch"]);random.setstate(ck["rng_python"])
        n=ck["rng_numpy"];np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),n[2],n[3],n[4]))
        if torch.cuda.is_available() and ck["rng_cuda"]:
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
    dl=loader(data_root,split["labeled"],cfg,"train",tc["batch_size"])
    val=loader(data_root,split["val"],cfg,"eval",tc["batch_size"])
    has_u=tc["semi_supervised"] and bool(split["unlabeled"])
    udl=loader(data_root,split["unlabeled"],cfg,"unlabeled",tc["batch_size"]) if has_u else None
    dump_json(output/"config.json",cfg);dump_json(output/"split.json",split)
    for epoch in range(start,tc["epochs"]+1):
        omega,_=schedule(epoch,tc,has_u)
        # Construct teacher BEFORE first unlabeled step, from final warm-up student.
        if omega>0 and teacher is None: teacher=make_teacher(model)
        model.train();lit=iter(dl);uit=iter(udl) if omega>0 else None
        steps=tc["steps_per_epoch"] or max(len(dl),len(udl) if omega>0 else 0)
        epoch_terms=[]
        for step in range(steps):
            b,lit=next_batch(lit,dl);optimizer.zero_grad(set_to_none=True)
            labeled=model(b["image"].to(device),warmup=omega==0)
            su=tu=valid=None
            if omega>0:
                u,uit=next_batch(uit,udl)
                with torch.no_grad():tu=teacher(u["weak"].to(device))
                su=model(u["strong"].to(device));valid=u["valid"].to(device)
            loss,terms=total_loss(labeled,b["mask"].to(device),su,tu,valid,epoch,tc)
            if not torch.isfinite(loss): raise FloatingPointError("Nonfinite training loss")
            loss.backward();optimizer.step()
            if teacher is not None:ema_update(teacher,model,tc["ema_decay"])
            epoch_terms.append(terms)
        scores=evaluate_model(model,val,device,cfg)
        row={"epoch":epoch,"loss":{k:float(np.mean([t[k] for t in epoch_terms])) for k in epoch_terms[0]},"validation":scores["macro_percent"]}
        history.append(row);print(json.dumps(row),flush=True)
        improved=scores["macro_percent"]["dice"]>best
        best=max(best,scores["macro_percent"]["dice"])
        n=np.random.get_state()
        payload={"notice":"MANUSCRIPT RECONSTRUCTION; no paper-result equivalence", "config":cfg,"epoch":epoch,"student":model.task_state_dict(),
                 "teacher":teacher.task_state_dict() if teacher else None,"optimizer":optimizer.state_dict(),"best_val_dice":best,"history":history,
                 "split_sha256":sha256(split_path),"prototype_sha256":sha256(ROOT/"configs/prototypes.json"),"frozen_clip_sha256":model.clip.fingerprint,"rng_torch":torch.get_rng_state(),
                 "rng_python":random.getstate(),"rng_numpy":[n[0],n[1].tolist(),n[2],n[3],n[4]],"rng_cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
        torch.save(payload,output/"last.pt")
        if improved:torch.save(payload,output/"best.pt")
        dump_json(output/"history.json",history)
        if stop_after_epoch is not None and epoch>=stop_after_epoch:
            break
    return history
