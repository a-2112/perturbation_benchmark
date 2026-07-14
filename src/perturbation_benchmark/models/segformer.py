import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import trunc_normal_, DropPath

"""
Based on SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers.
Xie et al., NeurIPS 2021 — https://arxiv.org/abs/2105.15203 (paper) and https://github.com/NVlabs/SegFormer/ (code)
"""

# Weight initialisation
 
def _init_weights(m: nn.Module) -> None:
    """
    Initialise weights.
      - Linear: truncated normal (std=0.02), bias=0
      - LayerNorm: weight=1, bias=0
      - Conv2d: fan-out normal, bias=0
    Called via model.apply(_init_weights) after construction.
    """
    if isinstance(m, nn.Linear):
        trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)
    elif isinstance(m, nn.Conv2d):
        fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
        fan_out //= m.groups
        m.weight.data.normal_(0, (2.0 / fan_out) ** 0.5)
        if m.bias is not None:
            m.bias.data.zero_()

# Building blocks
 
class _DWConv(nn.Module):
    """
    Depthwise convolution: encodes pos. information (no pos. embedding needed).
    Used inside the Mix-FFN.
    """
 
    def __init__(self, dim: int):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)
 
    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)

        return x
 
 
class _MixFFN(nn.Module):
    """
    Mix-FFN: Linear (MLP) -> DWConv -> GELU -> Linear (MLP).
    """
 
    def __init__(self, in_dim: int, mlp_ratio: int = 4, drop: float = 0.0):
        super().__init__()
        hidden = in_dim * mlp_ratio
        self.fc1 = nn.Linear(in_dim, hidden)
        self.dwconv = _DWConv(hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, in_dim)
        self.drop = nn.Dropout(drop)
 
    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)

        return x

 
class _SelfAttention(nn.Module):
    """
    Self-Attention with sequence reduction ratio R. (R in paper: [8, 4, 2, 1])
    Keys and values are spatially pooled by factor R before attention, reducing complexity from O(N^2) to O(N·N/R^2).
    """
 
    def __init__(self, dim: int, num_heads: int, sr_ratio: int = 1, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=True)
        self.kv = nn.Linear(dim, dim * 2, bias=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
 
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim, eps=1e-6)
 
    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
 
        if self.sr_ratio > 1:
            x_ = x.permute(0, 2, 1).reshape(B, C, H, W)
            x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)
            x_ = self.norm(x_)
            kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        else:
            kv = self.kv(x).reshape(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
 
        k, v = kv[0], kv[1]
 
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
 
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x
 
 
class _TransformerBlock(nn.Module):
    """
    MiT transformer block: Norm -> SelfAttention -> Norm -> MixFFN, both with residual.
    """
 
    def __init__(self, dim: int, num_heads: int, sr_ratio: int, mlp_ratio: int = 4, drop: float = 0.0, attn_drop: float = 0.0, drop_path: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _SelfAttention(dim, num_heads, sr_ratio, attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.ffn = _MixFFN(dim, mlp_ratio=mlp_ratio, drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
 
    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), H, W))
        x = x + self.drop_path(self.ffn(self.norm2(x), H, W))

        return x
 
 
class _OverlapPatchEmbed(nn.Module):
    """
    Overlapping patch embedding via strided convolution.
    Overlapping patches (kernel > stride) preserve local continuity.
    Produces feature maps at stride [4, 8, 16, 32] depending on the stage.
    """
 
    def __init__(self, in_ch: int, out_ch: int, patch_size: int = 7, stride: int = 4):
        super().__init__()
        padding = patch_size // 2
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=patch_size, stride=stride, padding=padding)
        self.norm = nn.LayerNorm(out_ch, eps=1e-6)
 
    def forward(self, x: torch.Tensor):
        x = self.proj(x)                          # (B, C, H, W)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)          # (B, H*W, C)
        x = self.norm(x)

        return x, H, W
 
 
# MiT Encoder
 
class _MiTEncoder(nn.Module):
    """
    Mix Transformer encoder backbone.
    Produces 4 feature maps at strides [4, 8, 16, 32].
    """
 
    def __init__(self, in_channels: int, embed_dims: list, depths: list, num_heads: list, sr_ratios: list, mlp_ratio: int = 4,
                 drop_rate: float = 0.0, attn_drop_rate: float = 0.0, drop_path_rate: float = 0.1):
        super().__init__()
 
        # Patch embedding for each stage
        # Stage 1: patch k = 7, stride s = 4, feature stride = 4
        # Stage 2: patch k = 3, stride s = 2, feature stride = 8
        # Stage 3: patch k = 3, stride s = 2, feature stride = 16
        # Stage 4: patch k = 3, stride s = 2, feature stride = 32
        patch_sizes = [7, 3, 3, 3]
        strides = [4, 2, 2, 2]
        in_chs = [in_channels] + embed_dims[:-1]
 
        self.patch_embeds = nn.ModuleList([_OverlapPatchEmbed(in_chs[i], embed_dims[i], patch_size=patch_sizes[i], stride=strides[i])
                                           for i in range(4)])
        
        total_depth = sum(depths)
        dpr = [r.item() for r in torch.linspace(0, drop_path_rate, total_depth)]
 
        self.stages = nn.ModuleList()
        block_idx = 0
        for i in range(4):
            stage = nn.ModuleList([_TransformerBlock(dim=embed_dims[i], 
                                                     num_heads=num_heads[i], 
                                                     sr_ratio=sr_ratios[i], 
                                                     mlp_ratio=mlp_ratio,
                                                     drop=drop_rate, 
                                                     attn_drop=attn_drop_rate, 
                                                     drop_path=dpr[block_idx + j]) 
                                   for j in range(depths[i])])
            self.stages.append(stage)
            block_idx += depths[i]
 
        self.norms = nn.ModuleList([nn.LayerNorm(d, eps=1e-6) for d in embed_dims])
 
    def forward_features(self, x: torch.Tensor):
        """
        Extract 4 multi-scale feature maps from the MiT backbone.
        Can be called directly to get intermediate representations, e.g. for feature visualisation.
        Returns: [f_stride4, f_stride8, f_stride16, f_stride32]
        """
        features = []
        for i in range(4):
            x, H, W = self.patch_embeds[i](x)
            for block in self.stages[i]:
                x = block(x, H, W)
            x = self.norms[i](x)
            B, _, C = x.shape
            x = x.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()  # (B, C, H, W)
            features.append(x)
        return features   # [f4, f8, f16, f32]
 
    def forward(self, x: torch.Tensor):

        return self.forward_features(x)
 
 
# All-MLP Decoder head
 
class _MLPDecoder(nn.Module):
    """
    Lightweight All-MLP decoder head.
    1. Project each feature map to a common embed_dim via a linear layer.
    2. Upsample all to the size of the finest feature map (stride 4).
    3. Concatenate (coarse to fine) and fuse with a final MLP.
    """
 
    def __init__(self, in_channels: list, embed_dim: int, num_classes: int, drop: float = 0.1):
        super().__init__()
        
        self.linear_layers = nn.ModuleList([nn.Linear(c, embed_dim) for c in in_channels])
        self.linear_fuse = nn.Sequential(nn.Conv2d(embed_dim * len(in_channels), embed_dim, kernel_size=1, bias=False),
                                         nn.BatchNorm2d(embed_dim),              # before: SyncBatchNorm
                                         nn.ReLU(inplace=True))
        
        self.dropout = nn.Dropout2d(drop)
        self.classifier = nn.Conv2d(embed_dim, num_classes, kernel_size=1)
 
    def forward(self, features: list) -> torch.Tensor:
        # features: [f4, f8, f16, f32]
        target_H, target_W = features[0].shape[2], features[0].shape[3]
        projected = []
        for i, f in enumerate(features):
            B, C, H, W = f.shape

            # 1)
            f = f.flatten(2).transpose(1, 2)        # (B, H*W, C)
            f = self.linear_layers[i](f)            # (B, H*W, embed_dim)
            f = f.transpose(1, 2).reshape(B, -1, H, W)
            
            # 2)
            f = F.interpolate(f, size=(target_H, target_W), mode='bilinear', align_corners=False)
            projected.append(f)

        # 3)
        x = torch.cat(projected[::-1], dim=1)    # (B, embed_dim*4, H, W)
        x = self.linear_fuse(x)
        x = self.dropout(x)
        x = self.classifier(x)             # (B, num_classes, H/4, W/4)

        return x
 
 
# SegFormer
 
# Configs (see the paper)
_VARIANTS = {"B0": dict(embed_dims=[32,  64,  160, 256], depths=[2, 2,  2,  2], num_heads=[1, 2, 5, 8], decoder_dim=256),
             "B1": dict(embed_dims=[64,  128, 320, 512], depths=[2, 2,  2,  2], num_heads=[1, 2, 5, 8], decoder_dim=256),
             "B2": dict(embed_dims=[64,  128, 320, 512], depths=[3, 4,  6,  3], num_heads=[1, 2, 5, 8], decoder_dim=768),
             "B3": dict(embed_dims=[64,  128, 320, 512], depths=[3, 4, 18,  3], num_heads=[1, 2, 5, 8], decoder_dim=768),
             "B4": dict(embed_dims=[64,  128, 320, 512], depths=[3, 8, 27,  3], num_heads=[1, 2, 5, 8], decoder_dim=768),
             "B5": dict(embed_dims=[64,  128, 320, 512], depths=[3, 6, 40,  3], num_heads=[1, 2, 5, 8], decoder_dim=768)}

# Sequence reduction ratios per stage (fixed across all variants)
_SR_RATIOS = [8, 4, 2, 1]
 
 
class SegFormer(nn.Module):
    """
    Args:
      - n_channels: Number of input channels (e.g. 2 for SAR VV+VH, 3 for RGB)
      - n_classes: Number of output segmentation classes
      - variant: MiT backbone size — one of B0..B5 (default: "B4")
      - drop_rate: Dropout rate in FFN layers
      - attn_drop: Dropout rate in attention layers
      - drop_path_rate: Stochastic depth max rate, linearly scaled across blocks
      - decoder_drop: Dropout rate before the classifier head
        
    The output logits are at 1/4 of the input resolution.
    Upsample to full resolution with F.interpolate(..., mode='bilinear').
    """
 
    def __init__(self, n_channels: int = 2, n_classes: int = 2, variant: str = "B4", drop_rate: float = 0.0,
                 attn_drop: float = 0.0, drop_path_rate: float = 0.1, decoder_drop: float = 0.1):
        super().__init__()

        assert variant in _VARIANTS, f"variant must be one of {list(_VARIANTS.keys())}"
        cfg = _VARIANTS[variant]
 
        self.encoder = _MiTEncoder(in_channels=n_channels,
                                   embed_dims=cfg["embed_dims"],
                                   depths=cfg["depths"],
                                   num_heads=cfg["num_heads"],
                                   sr_ratios=_SR_RATIOS,
                                   drop_rate=drop_rate,
                                   attn_drop_rate=attn_drop,
                                   drop_path_rate=drop_path_rate)
 
        self.decoder = _MLPDecoder(in_channels=cfg["embed_dims"],
                                   embed_dim=cfg["decoder_dim"],
                                   num_classes=n_classes,
                                   drop=decoder_drop)
 
        self.apply(_init_weights)
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
          - x: Input image tensor (B, n_channels, H, W)
        Returns:
          - logits: Upsampled to full image resolution (B, n_classes, H, W)
        """
        H, W = x.shape[2], x.shape[3]
        features = self.encoder(x)          # 4 feature maps at strides 4/8/16/32
        logits   = self.decoder(features)   # (B, n_classes, H/4, W/4)
        logits   = F.interpolate(logits, size=(H, W), mode='bilinear', align_corners=False)

        return logits