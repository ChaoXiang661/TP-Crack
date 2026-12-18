
import json
import math
import random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF
from .config import dump_json, sha256

EXTENSIONS={".png",".jpg",".jpeg",".bmp",".tif",".tiff"}

def index_pairs(root):
    root=Path(root)
    def index(folder):
        result={}
        for p in sorted((root/folder).iterdir()):
            if p.suffix.lower() not in EXTENSIONS:
                continue
            if p.stem in result:
                raise ValueError(f"Duplicate stem: {p.stem}")
            result[p.stem]=p
        return result
    images,masks=index("images"),index("masks")
    if images.keys()!=masks.keys():
        raise ValueError("images/ and masks/ must have exactly matching filename stems")
    if len(images)<3:
        raise ValueError("At least three images required")
    records=[dict(id=k,image=p.relative_to(root).as_posix(),mask=masks[k].relative_to(root).as_posix(),image_sha256=sha256(p)) for k,p in images.items()]
    if len({r["image_sha256"] for r in records})!=len(records):
        raise ValueError("Duplicate image contents detected; deduplicate/group source images before splitting")
    return records

def make_split(root, output, fraction=.2, split_seed=42, label_seed=0):
    if not 0<fraction<=1:
        raise ValueError("label fraction must be in (0,1]")
    records=index_pairs(root)
    random.Random(split_seed).shuffle(records)
    n=len(records)
    nt,nv={760:(456,152),919:(551,184)}.get(n,(int(n*.6),int(n*.2)))
    nt=max(1,nt); nv=max(1,nv)
    train=records[:nt]; random.Random(label_seed).shuffle(train)
    nl=max(1,math.floor(nt*fraction+.5))
    result={"provenance":"RECONSTRUCTED_SPLIT_NOT_ORIGINAL", "split_seed":split_seed,"label_seed":label_seed,"label_fraction":fraction,
            "labeled":train[:nl], "unlabeled":[{k:v for k,v in r.items() if k!="mask"} for r in train[nl:]],
            "val":records[nt:nt+nv],"test":records[nt+nv:]}
    validate_split(result,root)
    dump_json(output,result)
    return result

def validate_split(split,root=None):
    seen=set(); hashes=set()
    for name in ("labeled","unlabeled","val","test"):
        for r in split[name]:
            if r["id"] in seen or r["image_sha256"] in hashes:
                raise ValueError("Split leakage/duplicate image detected")
            seen.add(r["id"]); hashes.add(r["image_sha256"])
            if name=="unlabeled" and "mask" in r:
                raise ValueError("Unlabeled split must not contain mask paths")
            if name!="unlabeled" and "mask" not in r:
                raise ValueError("Missing mask")
            if root:
                if sha256(Path(root)/r["image"])!=r["image_sha256"]:
                    raise ValueError("Dataset content differs from saved manifest")
    if not all(split[k] for k in ("labeled","val","test")):
        raise ValueError("labeled/val/test partitions must be nonempty")

def geometry(image,mask=None):
    # Shared flips/rot90 avoid invalid pixels; no CutMix or independent warping.
    if random.random()<.5:
        image=TF.hflip(image); mask=TF.hflip(mask) if mask is not None else None
    if random.random()<.5:
        image=TF.vflip(image); mask=TF.vflip(mask) if mask is not None else None
    k=random.randrange(4)
    image=torch.rot90(image,k,(-2,-1))
    mask=torch.rot90(mask,k,(-2,-1)) if mask is not None else None
    return image,mask

def strong_view(image):
    out=TF.adjust_brightness(image,random.uniform(.8,1.2))
    out=TF.adjust_contrast(out,random.uniform(.8,1.2))
    out=TF.adjust_saturation(out,random.uniform(.8,1.2))
    if random.random()<.5:
        out=TF.gaussian_blur(out,[3,3],random.uniform(.1,1.5))
    return (out+torch.randn_like(out)*.03).clamp(0,1)

class CrackDataset(Dataset):
    def __init__(self,root,records,size=256,mode="eval",mask_threshold=0):
        self.root=Path(root); self.records=records; self.size=size; self.mode=mode; self.mask_threshold=mask_threshold

    def __len__(self): return len(self.records)

    def __getitem__(self,index):
        r=self.records[index]
        with Image.open(self.root/r["image"]) as im:
            rgb=TF.to_tensor(im.convert("RGB").resize((self.size,self.size),Image.Resampling.BILINEAR))
        if self.mode=="unlabeled":
            weak,_=geometry(rgb)
            return {"weak":weak,"strong":strong_view(weak),"valid":torch.ones(1,self.size,self.size,dtype=torch.bool),"id":r["id"]}
        with Image.open(self.root/r["mask"]) as im:
            a=np.array(im.convert("L").resize((self.size,self.size),Image.Resampling.NEAREST))
        mask=torch.from_numpy((a>self.mask_threshold).astype(np.float32))[None]
        if self.mode=="train":
            rgb,mask=geometry(rgb,mask)
        return {"image":rgb,"mask":mask,"id":r["id"]}

def seed_worker(worker_id):
    seed=torch.initial_seed()%2**32
    random.seed(seed); np.random.seed(seed)
