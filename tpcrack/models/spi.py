import torch
from torch import nn

class SPI(nn.Module):
    def __init__(self, channels, config):
        super().__init__()
        self.config=config
        value=config["scale_init"] if config["spi"] else 1.
        scale=torch.full((1,channels,1,1),value)
        if config["spi"] and config["learnable_scale"]:
            self.scale=nn.Parameter(scale)
        else:
            self.register_buffer("scale",scale)

    def forward(self, priors, warmup=False):
        cfg=self.config
        if cfg["spi"] and (cfg["detach"]=="always" or (cfg["detach"]=="warmup" and warmup)):
            priors=priors.detach()
        return priors*self.scale

def expand_conv(conv, channels, zero_init=True):
    new=nn.Conv2d(3+channels,conv.out_channels,conv.kernel_size,conv.stride,conv.padding,bias=False)
    nn.init.kaiming_normal_(new.weight,mode="fan_out",nonlinearity="relu")
    with torch.no_grad():
        new.weight[:,:3].copy_(conv.weight)
        if zero_init:
            new.weight[:,3:].zero_()
    return new
