from torch import nn
import torch
from .blocks import Adapter, ConvBlock, resize

class GLFF(nn.Module):
    def __init__(self, patch_dim):
        super().__init__()
        self.adapter=Adapter(patch_dim,256)
        self.cnn_align=nn.Conv2d(512,256,1)
        self.fusion=ConvBlock(512,512)

    def forward(self, deepest, patches, grid):
        contextual=self.adapter(patches).transpose(1,2).reshape(patches.shape[0],256,*grid)
        return self.fusion(torch.cat([self.cnn_align(deepest),resize(contextual,deepest.shape[-2:])],1))
