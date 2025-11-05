'''    Swin Transformer layers    '''

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath, trunc_normal_


# --------------------------------------------------------
# Swin Transformer Block [W-MSA + MLP]
# --------------------------------------------------------

class WindowAttention3D(nn.Module):
    """MSA/MCA module with relative position bias and masked attention"""

    def __init__(
        self,
        dim,
        num_frames_q,
        num_frames_kv,
        window_size,
        num_heads,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super(WindowAttention3D, self).__init__()
        self.dim = dim # C
        self.num_frames_q = num_frames_q  # D1
        self.num_frames_kv = num_frames_kv  # D2
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads  # nH    
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5

        # Parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * num_frames_q - 1)* (2 * window_size[0] - 1)* (2 * window_size[1] - 1), num_heads,)
        )  # 2*D1-1 * 2*Wh-1 * 2*Ww-1, nH

        # Pair-wise relative position index for each token inside the window
        coords_d_q = torch.arange(self.num_frames_q)
        coords_d_kv = torch.arange(0, self.num_frames_q, int((self.num_frames_q + 1) // self.num_frames_kv))
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords_q = torch.stack(torch.meshgrid([coords_d_q, coords_h, coords_w]))  # 3, D1, Wh, Ww
        coords_kv = torch.stack(torch.meshgrid([coords_d_kv, coords_h, coords_w]))  # 3, D2, Wh, Ww
        coords_q_flatten = torch.flatten(coords_q, 1)  # 3, D1*Wh*Ww
        coords_kv_flatten = torch.flatten(coords_kv, 1)  # 3, D2*Wh*Ww
        relative_coords = (coords_q_flatten[:, :, None] - coords_kv_flatten[:, None, :])  # 3, D1*Wh*Ww, D2*Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # D1*Wh*Ww, D2*Wh*Ww, 3
        relative_coords[:, :, 0] += self.num_frames_q - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[0] - 1
        relative_coords[:, :, 2] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= (2 * self.window_size[0] - 1) * (2 * self.window_size[1] - 1)
        relative_coords[:, :, 1] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # D1*Wh*Ww, D2*Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        # Linear layers for query, key and value
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        # Initialize the relative position bias table
        trunc_normal_(self.relative_position_bias_table, std=0.02)

        # Softmax layer for attention scores
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, q, kv=None, mask=None):

        # q, kv are the stack of images [B, D1*Wh*Ww, C] and [B, D2*Wh*Ww, C] from which computing queries and keys/values 
        kv = q if kv is None else kv
        B_, N1, C = q.shape  # N1 = D1*Wh*Ww, B_ = B*nW
        B_, N2, C = kv.shape  # N2 = D2*Wh*Ww, B_ = B*nW

        # Compute queries, keys and values and get the attention scores
        q = (self.q(q).reshape(B_, N1, 1, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4))
        kv = (self.kv(kv).reshape(B_, N2, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4))
        q, k, v = q[0], kv[0], kv[1]  # B_, nH, N1(2), C
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)  # B_, nH, N1, N2

        # Add relative position bias
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(N1, N2, -1)  # D1*Wh*Ww, D2*Wh*Ww, nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, D1*Wh*Ww, D2*Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)  # B_, nH, D1*Wh*Ww, D2*Wh*Ww

        # Mask the attention scores if a mask is provided
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N1, N2) + mask.unsqueeze(1).unsqueeze(0)  # B, nW, nH, D1*Wh*Ww, D2*Wh*Ww
            attn = attn.view(-1, self.num_heads, N1, N2)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        # Compute the output by multiplying attention scores with values and projecting the result
        x = (attn @ v).transpose(1, 2).reshape(B_, N1, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, attn


class Mlp(nn.Module):
    """MLP module with two linear layers and an activation function"""

    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super(Mlp, self).__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def get_window_size(x_size, window_size, shift_size=None):
    """Adjust window size and shift size based on the size of the input."""
    use_window_size = list(window_size)
    if shift_size is not None:
        use_shift_size = list(shift_size)
    for i in range(len(x_size)):
        if x_size[i] <= window_size[i]:
            use_window_size[i] = x_size[i]
            if shift_size is not None:
                use_shift_size[i] = 0

    if shift_size is None:
        return tuple(use_window_size)
    else:
        return tuple(use_window_size), tuple(use_shift_size)


def window_partition(x, window_size):
    """Partition the input frame stack into windows along spatial
    dimensions. (B, D, H, W, C) --> (B*nW, D, Wh, Ww, C)"""
    B, D, H, W, C = x.shape
    x = x.view(B, D, H // window_size[0], window_size[0], W // window_size[1], window_size[1], C) # B, D, num_Hwin, Wh, num_Wwin, Ww, C
    windows = (x.permute(0, 2, 4, 1, 3, 5, 6) .contiguous() .view(-1, D, window_size[0], window_size[1], C))
    return windows


def window_reverse(windows, window_size, B, D, H, W):
    """Reverse window partition [B*nW, D, Wh, Ww, C] --> [B, D, H, W, C]"""
    x = windows.view(B, H // window_size[0], W // window_size[1], D, window_size[0], window_size[1], -1)  # B, num_Hwin, num_Wwin, D, Wh, Ww, C
    x = x.permute(0, 3, 1, 4, 2, 5, 6).contiguous().view(B, D, H, W, -1) # B, D, H, W, C
    return x


class SwinTransformer(nn.Module):
    """Swin Transformer model"""

    def __init__(
        self,
        dim,
        num_heads,
        num_frames=4,
        window_size=(8, 8),
        shift_size=(0, 0),
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
    ):
        super(SwinTransformer, self).__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.num_frames = num_frames
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        assert (
            0 <= self.shift_size[0] < self.window_size[0]
        ), "shift_size must in 0-win_size"
        assert (
            0 <= self.shift_size[1] < self.window_size[1]
        ), "shift_size must in 0-win_size"
        assert (
            dim % num_heads == 0
        ), "dim must be divisible by num_heads"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention3D(
            dim,
            num_frames_q=self.num_frames,
            num_frames_kv=self.num_frames,
            window_size=self.window_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

    def forward(self, x, mask_matrix):

        B, D, H, W, C = x.shape
        window_size, shift_size = get_window_size((H, W), self.window_size, self.shift_size)
        shortcut = x
        x = self.norm1(x)

        # Padding (make the input size divisible by the window size) [B, D, H, W, C] --> [B, D, Hp, Wp, C]
        pad_b = (window_size[0] - H % window_size[0]) % window_size[0]
        pad_r = (window_size[1] - W % window_size[1]) % window_size[1]
        x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b, 0, 0))
        _, _, Hp, Wp, _ = x.shape

        # cyclic shift
        if any(i > 0 for i in shift_size):
            shifted_x = torch.roll(
                x, shifts=(-shift_size[0], -shift_size[1]), dims=(2, 3)
            )
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None

        # partition image into windows [B, D, Hp, Wp, C] --> [nW*B, D*window_size[0]*window_size[1], C]
        x_windows = window_partition(shifted_x, window_size)  # nW*B, D, window_size, window_size, C
        x_windows = x_windows.view(-1, D * window_size[0] * window_size[1], C)  # nW*B, D*window_size*window_size, C

        # W-MSA/SW-MSA
        attn_windows = self.attn(x_windows, mask=attn_mask)[0]  # nW*B, D*window_size*window_size, C

        # merge windows [nW*B, D*window_size*window_size, C] --> [B, D, Hp, Wp, C]
        attn_windows = attn_windows.view(-1, D, window_size[0], window_size[1], C)  # nW*B, D, Wh, Ww, C
        shifted_x = window_reverse(attn_windows, window_size, B, D, Hp, Wp)  # B, D, H, W, C

        # reverse cyclic shift
        if any(i > 0 for i in shift_size):
            x = torch.roll(shifted_x, shifts=(shift_size[0], shift_size[1]), dims=(2, 3))
        else:
            x = shifted_x

        # Remove padding
        if pad_r > 0 or pad_b > 0:
            x = x[:, :, :H, :W, :].contiguous()

        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


# --------------------------------------------------------
# Swin Encoder Layer
# --------------------------------------------------------

class SwinEncoderLayer(nn.Module):
    """Swin Transformer Encoder Layer"""

    def __init__(
        self,
        dim,  # C
        depth,  # number of SwinTransformer blocks
        num_heads,  # nH
        num_frames,  # D
        window_size=(8, 8),  # Wh, Ww
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path: float | list = 0.0,
        norm_layer=nn.LayerNorm,
    ):
        super(SwinEncoderLayer, self).__init__()
        self.window_size = window_size
        self.shift_size = tuple(i // 2 for i in window_size)
        self.depth = depth
        self.blocks = nn.ModuleList(
            [
                SwinTransformer(
                    dim=dim,
                    num_heads=num_heads,
                    num_frames=num_frames,
                    window_size=window_size,
                    shift_size=(0, 0) if (i % 2 == 0) else self.shift_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=(
                        drop_path[i] if isinstance(drop_path, list) else drop_path
                    ),
                    norm_layer=norm_layer,
                )
                for i in range(depth)
            ]
        )

    def forward(self, x):

        # Compute the attention mask for the windows 
        B, D, C, H, W = x.shape
        x = x.permute(0, 1, 3, 4, 2)  # B, D, H, W, C
        window_size, shift_size = get_window_size((H, W), self.window_size, self.shift_size)
        Hp = int(np.ceil(H / window_size[0])) * window_size[0]  # Pad height to be multiple of window size
        Wp = int(np.ceil(W / window_size[1])) * window_size[1]  # Pad width to be multiple of window size
        img_mask = torch.zeros((1, D, Hp, Wp, 1), device=x.device)  # 1, D, Hp, Wp, 1
        h_slices = (
            slice(0, -window_size[0]),
            slice(-window_size[0], -shift_size[0]),
            slice(-shift_size[0], None),
        )
        w_slices = (
            slice(0, -window_size[1]),
            slice(-window_size[1], -shift_size[1]),
            slice(-shift_size[1], None),
        )
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, :, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, window_size)  # nW, D, Wh, Ww, 1
        mask_windows = mask_windows.view(-1, D * window_size[0] * window_size[1])  # nW, D*Wh*Ww
        # Generate the attention mask for the windows [nW, D*Wh*Ww, D*Wh*Ww]
        # Window, position in the window, attention mask for that position
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)  # nW, D*Wh*Ww, D*Wh*Ww
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

        # Pass through the Swin Transformer blocks
        for blk in self.blocks:
            x = blk(x, attn_mask)

        x = x.permute(0, 1, 4, 2, 3)  # B, D, C, H, W

        return x


# --------------------------------------------------------
# Auxiliary layers
# --------------------------------------------------------

class InputProjection(nn.Module):
    """Projects the input to a specified embedding dimension."""

    def __init__(
        self,
        in_channels=3,
        embed_dim=32,
        kernel_size=3,
        stride=1,
        norm_layer=None,
        act_layer=nn.LeakyReLU,
    ):
        super(InputProjection, self).__init__()
        self.embed_dim = embed_dim
        self.proj = nn.Sequential(
            nn.Conv2d(
                in_channels,
                embed_dim,
                kernel_size=kernel_size,
                stride=stride,
                padding=kernel_size // 2,
            ),
            act_layer(inplace=True),
        )
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        B, D, C, H, W = x.shape
        x = x.view(-1, C, H, W)  # B*D, C, H, W
        x = self.proj(x).view(B, D, -1, H, W)  # B, D, C, H, W
        if self.norm is not None:
            x = x.permute(0, 1, 3, 4, 2)  # B, D, H, W, C
            x = self.norm(x)
            x = x.permute(0, 1, 4, 2, 3)  # B, D, C, H, W
        return x

