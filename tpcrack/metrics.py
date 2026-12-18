
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from skimage.morphology import skeletonize

def harmonic(a,b): return 2*a*b/(a+b) if a+b else 0.

def binary_metrics(pred,target,tolerance=2):
    p=np.asarray(pred,dtype=bool);y=np.asarray(target,dtype=bool)
    if p.ndim!=2 or y.shape!=p.shape or tolerance<0:
        raise ValueError("Metrics require equal 2D masks and nonnegative tolerance")
    tp=int((p&y).sum());npred=int(p.sum());ngt=int(y.sum());fp=npred-tp;fn=ngt-tp
    both_empty=npred+ngt==0
    precision=tp/npred if npred else float(both_empty)
    recall=tp/ngt if ngt else float(both_empty)
    dice=2*tp/(npred+ngt) if not both_empty else 1.
    iou=tp/(tp+fp+fn) if tp+fp+fn else 1.
    if both_empty: cl=bf=1.
    elif not npred or not ngt: cl=bf=0.
    else:
        sp=skeletonize(p); sy=skeletonize(y)
        tprec=(sp&y).sum()/max(sp.sum(),1);tsens=(sy&p).sum()/max(sy.sum(),1)
        cl=harmonic(tprec,tsens)
        bp=p & ~binary_erosion(p,structure=np.ones((3,3)),border_value=0)
        by=y & ~binary_erosion(y,structure=np.ones((3,3)),border_value=0)
        prec=(bp & (distance_transform_edt(~by)<=tolerance)).sum()/max(bp.sum(),1)
        rec=(by & (distance_transform_edt(~bp)<=tolerance)).sum()/max(by.sum(),1)
        bf=harmonic(prec,rec)
    return dict(precision=float(precision),recall=float(recall),dice=float(dice),iou=float(iou),cldice=float(cl),boundary_f1=float(bf),tp=tp,fp=fp,fn=fn)

def aggregate(rows):
    if not rows: raise ValueError("Empty evaluation set")
    names=("precision","recall","dice","iou","cldice","boundary_f1")
    macro={k:100*float(np.mean([r[k] for r in rows])) for k in names}
    tp=sum(r['tp'] for r in rows);fp=sum(r['fp'] for r in rows);fn=sum(r['fn'] for r in rows)
    empty=tp+fp+fn==0
    micro={"precision":100*tp/(tp+fp) if tp+fp else 100.*empty,"recall":100*tp/(tp+fn) if tp+fn else 100.*empty,
           "dice":200*tp/(2*tp+fp+fn) if not empty else 100.,"iou":100*tp/(tp+fp+fn) if not empty else 100.}
    return {"count":len(rows),"macro_percent":macro,"micro_percent":micro}
