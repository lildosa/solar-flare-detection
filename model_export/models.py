"""Model architectures for Solar Flare Prediction.

PRD 4.2 & 4.3 Specifications:
  - CNN: 4 convolutional blocks producing a per-frame embedding.
  - BiLSTM: single layer over the frame embeddings.
  - SHARP fusion: standardized parameter vector -> dense layer -> concatenated with BiLSTM output.
  - PIL attention: PIL mask used as soft spatial weighting on CNN feature maps.
  - Head: dense layer + sigmoid.
  - Variant A: Single-frame CNN (latest frame only)
  - Variant B: CNN + BiLSTM
  - Variant C: B + scalar SHARP feature fusion
  - Variant D: C + PIL-guided spatial attention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Convolutional block: Conv2D -> BatchNorm -> ReLU -> MaxPool2D."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.relu(self.bn(self.conv(x))))


class PILSpatialAttention(nn.Module):
    """PIL-guided spatial attention on CNN feature maps."""

    def __init__(self, channels: int):
        super().__init__()
        self.mask_conv = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, feat: torch.Tensor, pil_mask: torch.Tensor) -> torch.Tensor:
        # Resize pil_mask to feature map spatial dimensions (H, W)
        h, w = feat.shape[-2:]
        pil_resized = F.interpolate(pil_mask, size=(h, w), mode="bilinear", align_corners=False)
        attn_weight = self.mask_conv(pil_resized)
        # Soft spatial weighting: feature * (1 + attention_weight)
        return feat * (1.0 + attn_weight)


class FrameCNN(nn.Module):
    """4-block CNN encoder for magnetogram images."""

    def __init__(self, in_channels: int = 1, embed_dim: int = 128, use_pil: bool = False):
        super().__init__()
        self.use_pil = use_pil
        self.block1 = ConvBlock(in_channels, 32)
        self.block2 = ConvBlock(32, 64)
        self.block3 = ConvBlock(64, 128)
        self.block4 = ConvBlock(128, 128)

        if use_pil:
            self.pil_attn = PILSpatialAttention(channels=128)

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, embed_dim)

    def forward(self, x: torch.Tensor, pil_mask: torch.Tensor = None) -> torch.Tensor:
        # x: (B, 1, H, W)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        if self.use_pil and pil_mask is not None:
            x = self.pil_attn(x, pil_mask)

        x = self.global_pool(x)  # (B, 128, 1, 1)
        x = torch.flatten(x, 1)  # (B, 128)
        return self.fc(x)        # (B, embed_dim)


class SolarFlarePredictor(nn.Module):
    """Unified architecture configurable for Variants A, B, C, D."""

    def __init__(
        self,
        variant: str = "B",
        cnn_embed_dim: int = 128,
        lstm_hidden_dim: int = 64,
        sharp_in_dim: int = 18,
        sharp_embed_dim: int = 32,
        use_sharp_fusion: bool = False,
        use_pil_attention: bool = False,
    ):
        super().__init__()
        self.variant = variant.upper()
        self.use_sharp = use_sharp_fusion or (self.variant in ["C", "D"])
        self.use_pil = use_pil_attention or (self.variant == "D")
        self.is_single_frame = (self.variant == "A")

        self.cnn = FrameCNN(in_channels=1, embed_dim=cnn_embed_dim, use_pil=self.use_pil)

        self.lstm_hidden_dim = lstm_hidden_dim
        if not self.is_single_frame:
            # Single-layer BiLSTM over frame embeddings
            self.bilstm = nn.LSTM(
                input_size=cnn_embed_dim,
                hidden_size=lstm_hidden_dim,
                num_layers=1,
                bidirectional=True,
                batch_first=True,
            )
            seq_out_dim = lstm_hidden_dim * 2
        else:
            self.bilstm = None
            seq_out_dim = cnn_embed_dim

        if self.use_sharp:
            self.sharp_fc = nn.Sequential(
                nn.Linear(sharp_in_dim, sharp_embed_dim),
                nn.ReLU(inplace=True),
            )
            fusion_dim = seq_out_dim + sharp_embed_dim
        else:
            self.sharp_fc = None
            fusion_dim = seq_out_dim

        # Final classification head
        self.head = nn.Linear(fusion_dim, 1)

    def forward(
        self,
        images: torch.Tensor,
        sharp: torch.Tensor = None,
        pil: torch.Tensor = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            images: Tensor of shape (B, T, 1, H, W)
            sharp: Tensor of shape (B, 18)
            pil: Tensor of shape (B, T, 1, H, W) if PIL attention enabled
        """
        b, t, c, h, w = images.shape

        if self.is_single_frame:
            # Variant A: latest frame only (t = -1)
            latest_img = images[:, -1]  # (B, 1, H, W)
            latest_pil = pil[:, -1] if (self.use_pil and pil is not None and pil.dim() == 5) else None
            frame_feats = self.cnn(latest_img, latest_pil)  # (B, embed_dim)
            seq_feat = frame_feats
        else:
            # Variants B, C, D: encode each frame in sequence
            images_flat = images.view(b * t, c, h, w)
            pil_flat = pil.view(b * t, pil.shape[2], h, w) if (self.use_pil and pil is not None and pil.dim() == 5) else None
            frame_feats = self.cnn(images_flat, pil_flat)  # (B * T, embed_dim)
            frame_feats = frame_feats.view(b, t, -1)        # (B, T, embed_dim)

            # Pass through BiLSTM
            lstm_out, _ = self.bilstm(frame_feats)          # (B, T, 2 * hidden_dim)
            forward_terminal = lstm_out[:, -1, :self.lstm_hidden_dim]
            backward_terminal = lstm_out[:, 0, self.lstm_hidden_dim:]
            seq_feat = torch.cat(
                [forward_terminal, backward_terminal],
                dim=1,
            )                                              # (B, 2 * hidden_dim)

        if self.use_sharp and sharp is not None:
            sharp_feat = self.sharp_fc(sharp)              # (B, sharp_embed_dim)
            combined = torch.cat([seq_feat, sharp_feat], dim=1)
        else:
            combined = seq_feat

        logits = self.head(combined).squeeze(-1)           # (B,)
        return logits
