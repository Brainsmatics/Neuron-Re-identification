# model.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from oml.models import ViTUnicomExtractor

class LocalSpatialAttention(nn.Module):
    """
    A local spatial attention module that applies a learned attention map
    to the input feature map.
    """
    def __init__(self, in_channels: int = 3):
        super().__init__()
        # 3x3 + 1x1 convolution structure to enhance attention learning ability
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 1, kernel_size=1)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.relu(self.conv1(x))
        attn = torch.sigmoid(self.conv2(attn))
        return x * attn

class CrossModalViT(nn.Module):
    """
    A cross-modal Vision Transformer that processes local and global features
    from an image and fuses them using a learnable gating mechanism.
    """
    def __init__(
        self,
        base_model_name: str = "vitb16_unicom",
        local_size: int = 60,
        embedding_dim: int = 768,
        dropout_p: float = 0.2,
    ):
        super().__init__()
        self.local_size = local_size
        self.embedding_dim = embedding_dim

        # Local & global feature extractors
        self.local_attn = LocalSpatialAttention(in_channels=3)
        self.local_vit = ViTUnicomExtractor.from_pretrained(base_model_name)
        self.global_attn = LocalSpatialAttention(in_channels=3)
        self.global_vit = ViTUnicomExtractor.from_pretrained(base_model_name)

        # Gating mechanism to generate fusion weight alpha
        self.gate_fc = nn.Linear(self.embedding_dim * 2, 1)

        # Post-fusion processing
        self.norm = nn.LayerNorm(self.embedding_dim)
        self.dropout = nn.Dropout(p=dropout_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # 1. Local feature extraction
        start_h = (H - self.local_size) // 2
        start_w = (W - self.local_size) // 2
        local_x = x[:, :, start_h : start_h + self.local_size, start_w : start_w + self.local_size]
        local_x = self.local_attn(local_x)
        local_x = F.interpolate(local_x, size=(H, W), mode='bilinear', align_corners=False)
        local_emb = self.local_vit(local_x)

        # 2. Global feature extraction
        global_x = self.global_attn(x)
        global_emb = self.global_vit(global_x)

        # 3. Gated fusion
        concat_emb = torch.cat([local_emb, global_emb], dim=1)
        alpha = torch.sigmoid(self.gate_fc(concat_emb))

        # 4. Interpolated fusion and post-processing
        fused = alpha * local_emb + (1. - alpha) * global_emb
        fused = self.norm(fused)
        fused = self.dropout(fused)

        return fused