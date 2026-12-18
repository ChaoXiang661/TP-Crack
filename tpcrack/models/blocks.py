from torch import nn
from torch.nn import functional as F
import torch

def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.ReLU(inplace=True))

class Adapter(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.LayerNorm(cin), nn.Linear(cin, cout), nn.GELU(), nn.Linear(cout, cout))

class PriorBranch(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fusion = nn.Sequential(nn.Linear(2*dim,dim),nn.GELU())
        self.blocks = nn.ModuleList([ConvBlock(dim,64),ConvBlock(64,32),ConvBlock(32,16)])
        self.head = nn.Conv2d(16,1,1)

    def forward(self, visual, response, grid, size):
        x=self.fusion(torch.cat([visual,response],-1)).transpose(1,2).reshape(visual.shape[0],-1,*grid)
        for block in self.blocks:
            x=block(resize(x,(x.shape[-2]*2,x.shape[-1]*2)))
        return resize(self.head(x),size).sigmoid()
