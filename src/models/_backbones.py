"""Backbones for Experiments."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.layers.weight_init import trunc_normal_

from models._swin_layers import InputProjection, SwinEncoderLayer


class Exp_0_backbone(nn.Module):
    """Swin Transformer Backbone for Experinment 0 and 1."""

    def __init__(
        self,
        hrlc_num_classes: dict[str, int] = dict(micro=1000),
        in_chans: int = 10,
        embed_dim: int = 96,
        depths: list = [2, 2, 2],
        num_heads: list = [8, 8, 8],
        num_frames: int = 12,
        window_sizes: list = [(3, 3), (3, 3), (3, 3)],
        mlp_ratio: float = 2.0,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        norm_layer=nn.LayerNorm,
        patch_size: int = 9,
        hrlc_trans_matrices: list = [None, None, None],
    ):
        super(Exp_0_backbone, self).__init__()

        self.num_enc_layers = len(depths)
        self.scale = 1  # 2 ** (self.num_enc_layers - 1)
        self.embed_dim = embed_dim
        self.num_in_frames = num_frames
        self.hrlc_num_classes = hrlc_num_classes

        enc_dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))
        ]  # Stochastic depth

        # Input Projection
        self.input_proj = InputProjection(
            in_channels=in_chans,
            embed_dim=embed_dim,
            kernel_size=3,
            stride=1,
            act_layer=nn.LeakyReLU,
        )

        # Encoder
        self.encoder_layers = nn.ModuleList()
        for i_layer in range(self.num_enc_layers):
            encoder_layer = SwinEncoderLayer(
                dim=embed_dim,
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                num_frames=num_frames,
                window_size=window_sizes[i_layer],
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=enc_dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                norm_layer=norm_layer,
            )
            self.encoder_layers.append(encoder_layer)

        self.head_hrlc_fine = nn.Conv2d(
            self.embed_dim * self.num_in_frames,
            self.hrlc_num_classes["fine"],
            kernel_size=1,
        )
        self.head_hrlc_inter = nn.Conv2d(
            self.embed_dim * self.num_in_frames,
            self.hrlc_num_classes["inter"],  # T12
            kernel_size=1,
        )
        self.head_hrlc_coarse = nn.Conv2d(
            self.embed_dim * self.num_in_frames,
            self.hrlc_num_classes["coarse"],
            kernel_size=1,
        )

        self.hrlc_trans_matrices = torch.nn.ParameterList(
            [
                torch.nn.Parameter(hrlc_trans_matrices[0].double().log()),
                torch.nn.Parameter(hrlc_trans_matrices[1].double().log()),
                torch.nn.Parameter(hrlc_trans_matrices[2].double().log()),
            ]
        )

        self.layer_norm = nn.LayerNorm(num_frames * patch_size * patch_size * in_chans)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):

        # Normalization + Projection
        B, D, C, H, W = (
            x.size()
        )  # B Batch size, D num_frames, C channels, H height, W width
        x = x.view(B, -1)
        x = self.layer_norm(x)
        x = x.view(B, D, C, H, W)
        x = self.input_proj(x)  # B, D, E, H, W

        # Pad the input to be divisible by the scale factor
        Hp = int(np.ceil(H / self.scale)) * self.scale
        Wp = int(np.ceil(W / self.scale)) * self.scale
        x = F.pad(x, (0, Wp - W, 0, Hp - H))

        # Encoder
        for i_layer in range(self.num_enc_layers):
            x = self.encoder_layers[i_layer](x)

        # Reshape for the classification heads
        _, _, C, h, w = x.size()
        x = x[:, :, :, :H, :W].contiguous()
        x = rearrange(x, "b t c h w -> b (t c) h w")

        # Classification heads
        fine = self.head_hrlc_fine(x)  # H3
        inter = self.head_hrlc_inter(x)  # H2
        coarse = self.head_hrlc_coarse(x)  # H1

        return {"hrlc_coarse": coarse, "hrlc_inter": inter, "hrlc_fine": fine}


class Exp_2_backbone(nn.Module):
    """Swin Transformer Backbone for Experinment 2 and 3."""

    def __init__(
        self,
        hrlc_num_classes: dict[str, int] = dict(micro=1000),
        wc_num_classes: dict[str, int] = dict(micro=1000),
        in_chans: int = 10,
        embed_dim: int = 96,
        depths: list = [2, 2, 2],
        num_heads: list = [8, 8, 8],
        num_frames: int = 12,
        window_sizes: list = [(3, 3), (3, 3), (3, 3)],
        mlp_ratio: float = 2.0,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        norm_layer=nn.LayerNorm,
        patch_size: int = 9,
        hrlc_trans_matrices: list = [None, None, None],
        wc_trans_matrices: list = [None, None, None],
        hrlc_wc_align_matrices: list = [None, None, None],
    ):
        super(Exp_2_backbone, self).__init__()

        self.num_enc_layers = len(depths)
        self.scale = 1  # 2 ** (self.num_enc_layers - 1)
        self.embed_dim = embed_dim
        self.num_in_frames = num_frames
        self.hrlc_num_classes = hrlc_num_classes
        self.wc_num_classes = wc_num_classes

        enc_dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))
        ]  # Stochastic depth

        # Input Projection
        self.input_proj = InputProjection(
            in_channels=in_chans,
            embed_dim=embed_dim,
            kernel_size=3,
            stride=1,
            act_layer=nn.LeakyReLU,
        )

        # Encoder
        self.encoder_layers = nn.ModuleList()
        for i_layer in range(self.num_enc_layers):
            encoder_layer = SwinEncoderLayer(
                dim=embed_dim,
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                num_frames=num_frames,
                window_size=window_sizes[i_layer],
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=enc_dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                norm_layer=norm_layer,
            )
            self.encoder_layers.append(encoder_layer)

        # Heads HRLC
        self.head_hrlc_fine = nn.Conv2d(
            self.embed_dim * self.num_in_frames,
            self.hrlc_num_classes["fine"],
            kernel_size=1,
        )
        self.head_hrlc_inter = nn.Conv2d(
            self.embed_dim * self.num_in_frames,
            self.hrlc_num_classes["inter"],  # T12
            kernel_size=1,
        )
        self.head_hrlc_coarse = nn.Conv2d(
            self.embed_dim * self.num_in_frames,
            self.hrlc_num_classes["coarse"],
            kernel_size=1,
        )

        # Heads WC
        self.head_wc_fine = nn.Conv2d(
            self.embed_dim * self.num_in_frames,
            self.wc_num_classes["fine"],
            kernel_size=1,
        )
        self.head_wc_inter = nn.Conv2d(
            self.embed_dim * self.num_in_frames,
            self.wc_num_classes["inter"],  # T12
            kernel_size=1,
        )
        self.head_wc_coarse = nn.Conv2d(
            self.embed_dim * self.num_in_frames,
            self.wc_num_classes["coarse"],
            kernel_size=1,
        )

        # HRLC Transition Matrices
        self.hrlc_trans_matrices = torch.nn.ParameterList(
            [
                torch.nn.Parameter(hrlc_trans_matrices[0].double().log()),
                torch.nn.Parameter(hrlc_trans_matrices[1].double().log()),
                torch.nn.Parameter(hrlc_trans_matrices[2].double().log()),
            ]
        )

        # WC Transition Matrices
        self.wc_trans_matrices = torch.nn.ParameterList(
            [
                torch.nn.Parameter(wc_trans_matrices[0].double().log()),
                torch.nn.Parameter(wc_trans_matrices[1].double().log()),
                torch.nn.Parameter(wc_trans_matrices[2].double().log()),
            ]
        )

        # WC Transition Matrices
        self.hrlc_wc_align_matrices = torch.nn.ParameterList(
            [
                torch.nn.Parameter(hrlc_wc_align_matrices[0].double().log()),
                torch.nn.Parameter(hrlc_wc_align_matrices[1].double().log()),
                torch.nn.Parameter(hrlc_wc_align_matrices[2].double().log()),
            ]
        )

        self.layer_norm = nn.LayerNorm(num_frames * patch_size * patch_size * in_chans)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):

        # Normalization + Projection
        B, D, C, H, W = (
            x.size()
        )  # B Batch size, D num_frames, C channels, H height, W width
        x = x.view(B, -1)
        x = self.layer_norm(x)
        x = x.view(B, D, C, H, W)
        x = self.input_proj(x)  # B, D, E, H, W

        # Pad the input to be divisible by the scale factor
        Hp = int(np.ceil(H / self.scale)) * self.scale
        Wp = int(np.ceil(W / self.scale)) * self.scale
        x = F.pad(x, (0, Wp - W, 0, Hp - H))

        # Encoder
        for i_layer in range(self.num_enc_layers):
            x = self.encoder_layers[i_layer](x)

        # Reshape for the classification heads
        _, _, C, h, w = x.size()
        x = x[:, :, :, :H, :W].contiguous()
        x = rearrange(x, "b t c h w -> b (t c) h w")

        # HRLC Classification heads
        hrlc_fine = self.head_hrlc_fine(x)
        hrlc_inter = self.head_hrlc_inter(x)
        hrlc_coarse = self.head_hrlc_coarse(x)

        # WC Classification heads
        wc_fine = self.head_wc_fine(x)
        wc_inter = self.head_wc_inter(x)
        wc_coarse = self.head_wc_coarse(x)

        return {
            "hrlc_coarse": hrlc_coarse,
            "hrlc_inter": hrlc_inter,
            "hrlc_fine": hrlc_fine,
            "wc_coarse": wc_coarse,
            "wc_inter": wc_inter,
            "wc_fine": wc_fine,
        }


class Exp_backbone(nn.Module):
    """Swin Transformer Backbone for Experinment 2 and 3."""

    def __init__(
        self,
        hrlc_n_classes: dict[str, int] = dict(micro=1000),
        wc_n_classes: dict[str, int] = dict(micro=1000),
        bm_n_classes: dict[str, int] = dict(micro=1000),
        hrlc_trans_matrices: list = [None, None, None],
        wc_trans_matrices: list = [None, None, None],
        bm_trans_matrices: list = [None, None, None],
        hrlc_wc_align_matrices: list = [None, None, None],
        hrlc_bm_align_matrices: list = [None, None, None],
        wc_bm_align_matrices: list = [None, None, None],
        ch_align_matrices: list = [None, None, None],
        in_chans: int = 10,
        embed_dim: int = 96,
        depths: list = [2, 2, 2],
        num_heads: list = [8, 8, 8],
        num_frames: int = 12,
        window_sizes: list = [(3, 3), (3, 3), (3, 3)],
        mlp_ratio: float = 2.0,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        norm_layer=nn.LayerNorm,
        patch_size: int = 9,
    ):
        super(Exp_backbone, self).__init__()

        self.num_enc_layers = len(depths)
        self.scale = 1  # 2 ** (self.num_enc_layers - 1)
        self.embed_dim = embed_dim
        self.num_in_frames = num_frames
        self.hrlc_n_classes = hrlc_n_classes
        self.wc_n_classes = wc_n_classes
        self.bm_n_classes = bm_n_classes

        enc_dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))
        ]  # Stochastic depth

        # Input Projection
        self.input_proj = InputProjection(
            in_channels=in_chans,
            embed_dim=embed_dim,
            kernel_size=3,
            stride=1,
            act_layer=nn.LeakyReLU,
        )

        # Encoder
        self.encoder_layers = nn.ModuleList()
        for i_layer in range(self.num_enc_layers):
            encoder_layer = SwinEncoderLayer(
                dim=embed_dim,
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                num_frames=num_frames,
                window_size=window_sizes[i_layer],
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=enc_dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                norm_layer=norm_layer,
            )
            self.encoder_layers.append(encoder_layer)

        # Heads HRLC
        self.head_hrlc_fine = nn.Conv2d(
            self.embed_dim * self.num_in_frames,
            self.hrlc_n_classes["fine"],
            kernel_size=1,
        )
        self.head_hrlc_inter = nn.Conv2d(
            self.embed_dim * self.num_in_frames,
            self.hrlc_n_classes["inter"],  # T12
            kernel_size=1,
        )
        self.head_hrlc_coarse = nn.Conv2d(
            self.embed_dim * self.num_in_frames,
            self.hrlc_n_classes["coarse"],
            kernel_size=1,
        )

        # Heads WC
        self.head_wc_fine = nn.Conv2d(
            self.embed_dim * self.num_in_frames,
            self.wc_n_classes["fine"],
            kernel_size=1,
        )
        self.head_wc_inter = nn.Conv2d(
            self.embed_dim * self.num_in_frames,
            self.wc_n_classes["inter"],  # T12
            kernel_size=1,
        )
        self.head_wc_coarse = nn.Conv2d(
            self.embed_dim * self.num_in_frames,
            self.wc_n_classes["coarse"],
            kernel_size=1,
        )

        # Heads BM
        self.head_bm_fine = nn.Conv2d(
            self.embed_dim * self.num_in_frames,
            self.bm_n_classes["fine"],
            kernel_size=1,
        )
        self.head_bm_inter = nn.Conv2d(
            self.embed_dim * self.num_in_frames,
            self.bm_n_classes["inter"],  # T12
            kernel_size=1,
        )
        self.head_bm_coarse = nn.Conv2d(
            self.embed_dim * self.num_in_frames,
            self.bm_n_classes["coarse"],
            kernel_size=1,
        )

        # Head CH
        self.head_ch = nn.Sequential(
            nn.Conv2d(
                self.embed_dim * self.num_in_frames,
                1,
                kernel_size=1,
            )
        )

        # HRLC Transition Matrices
        self.hrlc_trans_matrices = torch.nn.ParameterList(
            [
                torch.nn.Parameter(hrlc_trans_matrices[0].double().log()),
                torch.nn.Parameter(hrlc_trans_matrices[1].double().log()),
                torch.nn.Parameter(hrlc_trans_matrices[2].double().log()),
            ]
        )

        # WC Transition Matrices
        self.wc_trans_matrices = torch.nn.ParameterList(
            [
                torch.nn.Parameter(wc_trans_matrices[0].double().log()),
                torch.nn.Parameter(wc_trans_matrices[1].double().log()),
                torch.nn.Parameter(wc_trans_matrices[2].double().log()),
            ]
        )

        # BM Transition Matrices
        self.bm_trans_matrices = torch.nn.ParameterList(
            [
                torch.nn.Parameter(bm_trans_matrices[0].double().log()),
                torch.nn.Parameter(bm_trans_matrices[1].double().log()),
                torch.nn.Parameter(bm_trans_matrices[2].double().log()),
            ]
        )

        # HRLC - WC Alignment Matrices
        self.hrlc_wc_align_matrices = torch.nn.ParameterList(
            [
                torch.nn.Parameter(hrlc_wc_align_matrices[0].double().log()),
                torch.nn.Parameter(hrlc_wc_align_matrices[1].double().log()),
                torch.nn.Parameter(hrlc_wc_align_matrices[2].double().log()),
            ]
        )

        # HRLC - BM Alignment Matrices
        self.hrlc_bm_align_matrices = torch.nn.ParameterList(
            [
                torch.nn.Parameter(hrlc_bm_align_matrices[0].double().log()),
                torch.nn.Parameter(hrlc_bm_align_matrices[1].double().log()),
                torch.nn.Parameter(hrlc_bm_align_matrices[2].double().log()),
            ]
        )

        # WC - BM Alignment Matrices
        self.wc_bm_align_matrices = torch.nn.ParameterList(
            [
                torch.nn.Parameter(wc_bm_align_matrices[0].double().log()),
                torch.nn.Parameter(wc_bm_align_matrices[1].double().log()),
                torch.nn.Parameter(wc_bm_align_matrices[2].double().log()),
            ]
        )

        # CH Alignment Matrices
        self.ch_align_matrices = torch.nn.ParameterList(
            [
                torch.nn.Parameter(ch_align_matrices[0].double().log()),
                torch.nn.Parameter(ch_align_matrices[1].double().log()),
                torch.nn.Parameter(ch_align_matrices[2].double().log()),
            ]
        )

        self.layer_norm = nn.LayerNorm(num_frames * patch_size * patch_size * in_chans)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):

        # Normalization + Projection
        B, D, C, H, W = (
            x.size()
        )  # B Batch size, D num_frames, C channels, H height, W width
        x = x.view(B, -1)
        x = self.layer_norm(x)
        x = x.view(B, D, C, H, W)
        x = self.input_proj(x)  # B, D, E, H, W

        # Pad the input to be divisible by the scale factor
        Hp = int(np.ceil(H / self.scale)) * self.scale
        Wp = int(np.ceil(W / self.scale)) * self.scale
        x = F.pad(x, (0, Wp - W, 0, Hp - H))

        # Encoder
        for i_layer in range(self.num_enc_layers):
            x = self.encoder_layers[i_layer](x)

        # Reshape for the classification heads
        _, _, C, h, w = x.size()
        x = x[:, :, :, :H, :W].contiguous()
        x = rearrange(x, "b t c h w -> b (t c) h w")

        # HRLC Classification heads
        hrlc_fine = self.head_hrlc_fine(x)
        hrlc_inter = self.head_hrlc_inter(x)
        hrlc_coarse = self.head_hrlc_coarse(x)

        # WC Classification heads
        wc_fine = self.head_wc_fine(x)
        wc_inter = self.head_wc_inter(x)
        wc_coarse = self.head_wc_coarse(x)

        # BM Classification heads
        bm_fine = self.head_bm_fine(x)
        bm_inter = self.head_bm_inter(x)
        bm_coarse = self.head_bm_coarse(x)

        # CH Prediction
        ch = self.head_ch(x)

        return {
            "hrlc_coarse": hrlc_coarse,
            "hrlc_inter": hrlc_inter,
            "hrlc_fine": hrlc_fine,
            "wc_coarse": wc_coarse,
            "wc_inter": wc_inter,
            "wc_fine": wc_fine,
            "bm_coarse": bm_coarse,
            "bm_inter": bm_inter,
            "bm_fine": bm_fine,
            "ch": ch,
        }
