
import torch
from torch.nn import functional as F

def supervised_loss(logits,target,smooth=1e-6):
    bce=F.binary_cross_entropy_with_logits(logits,target)
    p=logits.sigmoid().flatten(1); y=target.flatten(1)
    dice=1-(2*(p*y).sum(1)+smooth)/(p.sum(1)+y.sum(1)+smooth)
    return bce+dice.mean()

def masked_mean(values,mask):
    mask=mask.to(values.dtype)
    return (values*mask).flatten(1).sum(1)/mask.flatten(1).sum(1).clamp_min(1)

def unlabeled_losses(student,teacher,valid,cfg):
    t=teacher["logits"].detach().sigmoid()
    s=student["logits"]
    pos=(t>=cfg["foreground_confidence"]) & valid.bool()
    neg=(t<=1-cfg["background_confidence"]) & valid.bool()
    if cfg["foreground_confidence"]+cfg["background_confidence"]<=1:
        raise ValueError("Confidence cutoffs must not overlap")
    np=pos.flatten(1).any(1).float(); nn=neg.flatten(1).any(1).float()
    pl=(masked_mean(F.softplus(-s),pos)+masked_mean(F.softplus(s),neg))/(np+nn).clamp_min(1)
    con=masked_mean((s.sigmoid()-t).square(),pos|neg).mean()
    pcon=s.sum()*0
    if "aux_logits" in student:
        pcon=masked_mean((student["aux_logits"].sigmoid()-teacher["aux_logits"].detach().sigmoid()).square(),valid).mean()
    return {"pl":pl.mean(),"con":con,"pcon":pcon}

def schedule(epoch,cfg,has_unlabeled=True):
    # Epoch is one-based: 1..20 supervised, 21..29 linear, >=30 full.
    if epoch<1:
        raise ValueError("Epoch is one-based")
    warm=cfg["warmup_epochs"] if cfg["progressive"] else 0
    ramp=cfg["rampup_epochs"] if cfg["progressive"] else 0
    omega=0. if epoch<=warm else cfg["unlabeled_max"]*min(1.,(epoch-warm)/max(ramp,1))
    if not has_unlabeled or not cfg["semi_supervised"]:
        omega=0.
    aux=cfg["aux_joint"] if omega>0 else cfg["aux_warmup"]
    return omega,aux

def total_loss(labeled,target,student_u,teacher_u,valid,epoch,cfg):
    omega,aux_weight=schedule(epoch,cfg,student_u is not None)
    sup=supervised_loss(labeled["logits"],target)
    aux=supervised_loss(labeled["aux_logits"],target) if "aux_logits" in labeled else sup*0
    terms={"sup":sup,"aux":aux}
    total=sup+aux_weight*aux
    if student_u is not None:
        terms.update(unlabeled_losses(student_u,teacher_u,valid,cfg))
        total=total+omega*sum(cfg['lambda_'+k]*terms[k] for k in ('pl','con','pcon'))
    return total, {**{k:float(v.detach()) for k,v in terms.items()},"omega":omega,"aux_weight":aux_weight,"total":float(total.detach())}
