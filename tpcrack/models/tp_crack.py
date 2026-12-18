from pathlib import Path
import torch
from torch import nn
from torchvision.models import resnet34
from ..config import load_prototypes
from .backbone import FrozenCLIP
from .itspg import ITSPG
from .spi import SPI,expand_conv
from .glff import GLFF
from .decoder import Decoder
from .blocks import resize

class TPCrack(nn.Module):
    def __init__(self, config, prototype_path=None, shared_clip=None, initialize_pretrained=True):
        super().__init__()
        self.config=config
        cfg=config["model"]
        self.records=load_prototypes(prototype_path)
        self.clip=shared_clip or FrozenCLIP(cfg,self.records)
        self.encoder=resnet34(weights=None)
        if initialize_pretrained and not cfg["offline_random"]:
            if not cfg["resnet_weights"] or not Path(cfg["resnet_weights"]).is_file():
                raise FileNotFoundError("Set model.resnet_weights to a local torchvision ResNet-34 ImageNet state dict; or explicitly use offline_random for tests only.")
            self.encoder.load_state_dict(torch.load(cfg["resnet_weights"],map_location="cpu",weights_only=True))
        self.encoder.fc=nn.Identity()
        self.has_priors=cfg["priors"]!="none"
        if self.has_priors:
            self.itspg=ITSPG(self.clip.patch_dim,self.clip.text_dim,self.records,self.clip.embeddings,cfg)
            n=len(self.itspg.groups)
            self.spi=SPI(n,cfg)
            if cfg["injection"]=="input":
                self.encoder.conv1=expand_conv(self.encoder.conv1,n,cfg["zero_init"] and cfg["spi"])
            elif cfg["injection"]=="feature":
                self.feature_inject=nn.Conv2d(n,64,1,bias=False)
                if cfg["zero_init"]:
                    nn.init.zeros_(self.feature_inject.weight)
            else:
                raise ValueError("Unknown injection mode")
        self.glff=GLFF(self.clip.patch_dim)
        self.decoder=Decoder()
        self.register_buffer("rgb_mean",torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer("rgb_std",torch.tensor([.229,.224,.225]).view(1,3,1,1))

    def forward(self,rgb,warmup=False):
        q,patches,grid=self.clip(rgb)
        x=(rgb-self.rgb_mean)/self.rgb_std
        result={}
        if self.has_priors:
            prior,aux,diagnostics=self.itspg(q,patches,grid,rgb.shape[-2:])
            injected=self.spi(prior,warmup)
            result.update(priors=prior,aux_logits=aux,diagnostics=diagnostics)
            if self.config["model"]["injection"]=="input":
                x=torch.cat([x,injected],1)
        e=self.encoder
        x0=e.relu(e.bn1(e.conv1(x)))
        if self.has_priors and self.config["model"]["injection"]=="feature":
            x0=x0+self.feature_inject(resize(injected,x0.shape[-2:]))
        x1=e.layer1(e.maxpool(x0)); x2=e.layer2(x1); x3=e.layer3(x2); x4=e.layer4(x3)
        result["logits"]=self.decoder(self.glff(x4,patches,grid),[x0,x1,x2,x3],rgb.shape[-2:])
        return result

    def task_state_dict(self):
        return {k:v.detach().cpu() for k,v in self.state_dict().items() if not k.startswith("clip.")}

    def load_task_state_dict(self,state):
        missing,unexpected=self.load_state_dict(state,strict=False)
        if unexpected or any(not k.startswith("clip.") for k in missing):
            raise ValueError(f"Invalid task checkpoint: {missing=}, {unexpected=}")
