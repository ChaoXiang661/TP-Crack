from torch import nn
import torch
from .blocks import ConvBlock, resize

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.skip_align=nn.ModuleList([nn.Conv2d(i,o,1) for i,o in zip([256,128,64,64],[256,128,64,32])])
        self.blocks=nn.ModuleList([ConvBlock(i+s,o) for i,s,o in zip([512,256,128,64],[256,128,64,32],[256,128,64,32])])
        self.head=nn.Conv2d(32,1,1)

    def forward(self, deepest, skips, size):
        x=deepest
        for skip,align,block in zip(reversed(skips),self.skip_align,self.blocks):
            x=block(torch.cat([resize(x,skip.shape[-2:]),align(skip)],1))
        return resize(self.head(x),size)
