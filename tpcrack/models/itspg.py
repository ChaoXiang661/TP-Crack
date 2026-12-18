
import math
import torch
from torch import nn
from torch.nn import functional as F
from .blocks import Adapter, PriorBranch

def log_prior_attention(query, keys, weights, eps=1e-6):
    return (query @ keys.transpose(-1,-2) / math.sqrt(query.shape[-1]) + (weights+eps).log().unsqueeze(1)).softmax(-1)

class ITSPG(nn.Module):
    def __init__(self, patch_dim, text_dim, records, embeddings, config):
        super().__init__()
        self.cfg=config
        dim=config["interaction_dim"]
        self.visual_adapter=Adapter(patch_dim,dim)
        self.text_adapter=nn.Linear(text_dim,dim)
        active=[g for g in ("positive","negative") if config["priors"] in ("dual",g)]
        self.groups=active
        self.indices={g:[i for i,r in enumerate(records) if r["group"]==g and (g=="negative" or r["level"] in config["positive_levels"])] for g in active}
        if any(not v for v in self.indices.values()):
            raise ValueError("Each active prototype bank must be nonempty")
        z=embeddings.detach().clone()
        if config["prototype_mode"] in ("random","learnable"):
            generator=torch.Generator().manual_seed(2718)
            z=F.normalize(torch.randn(z.shape,generator=generator),dim=-1)
        if config["prototype_mode"]=="learnable":
            self.prototypes=nn.Parameter(z)
        else:
            self.register_buffer("prototypes",z)
        self.branches=nn.ModuleDict({g:PriorBranch(dim) for g in active})
        self.aux_head=nn.Conv2d(len(active),1,1)

    def forward(self, global_feature, patches, grid, size):
        u=self.visual_adapter(patches)
        priors, diagnostics=[],{}
        for g in self.groups:
            z=F.normalize(self.prototypes[self.indices[g]],dim=-1)
            alpha=(global_feature @ z.T / self.cfg["temperature"]).softmax(-1)
            if self.cfg["uniform_weights"]:
                alpha=torch.ones_like(alpha)/alpha.shape[-1]
            t=self.text_adapter(z)
            attn=log_prior_attention(u,t,alpha,self.cfg["eps"])
            priors.append(self.branches[g](u,attn@t,grid,size))
            diagnostics[g]={"relevance":alpha,"attention":attn}
        prior=torch.cat(priors,1)
        return prior,self.aux_head(prior),diagnostics
