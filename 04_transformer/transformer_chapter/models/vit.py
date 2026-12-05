"""ViT：把图像切成 Patch，再复用 Encoder Block；不调用预训练网络。"""
import torch
from torch import nn
from .encoder import TransformerEncoderBlock


class VisionTransformer(nn.Module):
    def __init__(self, num_classes=10, *, image_size=32, patch_size=4, d_model=128, num_heads=4, num_layers=4, ffn_dim=256, dropout=.1):
        super().__init__()
        if image_size % patch_size: raise ValueError('图像尺寸必须被 patch_size 整除')
        self.image_size=image_size
        self.patch=nn.Conv2d(3,d_model,patch_size,stride=patch_size)
        self.cls=nn.Parameter(torch.zeros(1,1,d_model))
        self.pos=nn.Parameter(torch.randn(1,(image_size//patch_size)**2+1,d_model)*.02)
        self.blocks=nn.ModuleList(TransformerEncoderBlock(d_model,num_heads,ffn_dim,dropout=dropout) for _ in range(num_layers))
        self.norm=nn.LayerNorm(d_model); self.head=nn.Linear(d_model,num_classes)

    def forward(self,x):
        if x.shape[-2:]!=(self.image_size,self.image_size): raise ValueError('图像尺寸不匹配')
        # 卷积步长等于 patch size，等价于对不重叠 patch 的线性投影。
        x=self.patch(x).flatten(2).transpose(1,2)
        x=torch.cat([self.cls.expand(x.size(0),-1,-1),x],dim=1)+self.pos
        for block in self.blocks: x=block(x)
        return self.head(self.norm(x)[:,0])
