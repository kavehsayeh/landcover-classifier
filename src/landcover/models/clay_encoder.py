"""Clay v1.5 encoder, vendored from the Clay Foundation model repository.

Source: https://github.com/Clay-foundation/model at f14e698 (claymodel/model.py, factory.py,
backbone.py, utils.py). Copyright Clay Foundation, Apache License 2.0. The Transformer comes from
Phil Wang's vit-pytorch (MIT) and the dynamic embedding from the DOFA paper
(https://arxiv.org/abs/2403.15356), as credited in the original files.

Why vendored: the `claymodel` package on PyPI pins torch==2.4.0 and pulls in wandb, geopandas and
other packages that training does not need. Only the encoder is copied, with module and parameter
names unchanged so the official checkpoint's `model.encoder.*` weights load as they are. Masking
(used only in pretraining) is left out. The maths is unchanged, including the gsd-scaled position
encoding, so inputs reach the transformer exactly as they did in pretraining.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import nn

# ---------------------------------------------------------------------------------------------
# utils.py


def posemb_sincos_2d_with_gsd(h, w, dim, gsd=1.0, temperature: int = 10000,
                              dtype=torch.float32):
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    assert (dim % 4) == 0, "feature dimension must be multiple of 4 for sincos emb"

    gsd = gsd.to(x.device)
    omega = torch.arange(dim // 4) / (dim // 4 - 1)
    omega = 1.0 / (temperature ** (2 * omega / dim)) * (gsd / 1.0)

    y = y.flatten()[:, None] * omega[None, :]
    x = x.flatten()[:, None] * omega[None, :]
    pe = torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim=1)
    return pe.type(dtype)


def posemb_sincos_1d(waves, dim, temperature: int = 10000, dtype=torch.float32):
    assert dim % 2 == 0, "Feature dimension must be a multiple of 2 for sincos embedding"
    waves = torch.arange(waves) if isinstance(waves, int) else waves

    omega = torch.arange(dim // 2, device=waves.device) / (dim // 2 - 1)
    omega = 1.0 / (temperature**omega)

    scaled_waves = waves[:, None] * omega[None, :]
    pe = torch.cat((scaled_waves.sin(), scaled_waves.cos()), dim=1)
    return pe.type(dtype)


# ---------------------------------------------------------------------------------------------
# factory.py (dynamic, wavelength-conditioned patch embedding)


class FCBlock(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.l1 = nn.Linear(size, size)
        self.l2 = nn.Linear(size, size)

    def forward(self, x):
        y = F.gelu(self.l1(x))
        y = F.gelu(self.l2(y))
        return x + y


class WavesTransformer(nn.Module):
    def __init__(self, wave_dim, output_dim, num_latent_tokens, embed_dim, is_decoder,
                 num_heads=4, num_layers=1):
        super().__init__()
        self.num_latent_tokens = num_latent_tokens
        self.is_decoder = is_decoder
        layer = nn.TransformerEncoderLayer(
            d_model=wave_dim, nhead=num_heads, activation="gelu", dropout=0,
            norm_first=False, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers)

        self.fc_weight = nn.Linear(wave_dim, output_dim)
        self.fc_bias = None if self.is_decoder else nn.Linear(wave_dim, embed_dim)

        self.weight_tokens = nn.Parameter(torch.randn(self.num_latent_tokens, wave_dim) * 0.02)
        self.bias_token = nn.Parameter(torch.randn(1, wave_dim) * 0.02)

    def forward(self, x):
        x = torch.cat([self.weight_tokens, x, self.bias_token], dim=0)
        out = self.encoder(x)
        weights = self.fc_weight(out[self.num_latent_tokens:-1] + x[self.num_latent_tokens:-1])
        bias = None if self.is_decoder else self.fc_bias(out[-1])
        return weights, bias


class DynamicEmbedding(nn.Module):
    def __init__(self, wave_dim, num_latent_tokens, patch_size, embed_dim, is_decoder=False):
        super().__init__()
        self.wave_dim = wave_dim
        self.num_latent_tokens = num_latent_tokens
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.is_decoder = is_decoder
        self.output_dim = (patch_size**2) * embed_dim

        self.weight_generator = WavesTransformer(
            wave_dim, self.output_dim, self.num_latent_tokens, self.embed_dim, is_decoder,
        )
        self.fclayer = FCBlock(self.wave_dim)

        self.initialize_weights()

    def forward(self, batch, waves):
        waves = posemb_sincos_1d(waves, self.wave_dim)
        waves = waves.to(batch.device)
        waves = self.fclayer(waves)
        weight, bias = self.weight_generator(waves)

        # Encoder branch only (is_decoder=False in this project)
        dynamic_weight = rearrange(
            weight, "cin (cout k1 k2) -> cout cin k1 k2", k1=self.patch_size, k2=self.patch_size,
        )
        if bias is not None:
            bias = rearrange(bias, "b -> (b)")
        dynamic_out = F.conv2d(batch, dynamic_weight * 0.02, bias=bias, stride=self.patch_size)
        x = rearrange(dynamic_out, "b c h w -> b (h w) c")
        return x, waves

    def initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


# ---------------------------------------------------------------------------------------------
# backbone.py


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, dim),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, fused_attn=True):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head**-0.5
        self.norm = nn.LayerNorm(dim)
        self.fused_attn = fused_attn

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, x):
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in qkv)
        if self.fused_attn:
            x = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        else:
            attn = (torch.matmul(q, k.transpose(-1, -2)) * self.scale).softmax(dim=-1)
            x = torch.matmul(attn, v)
        x = rearrange(x, "b h n d -> b n (h d)")
        return self.to_out(x)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, fused_attn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads=heads, dim_head=dim_head, fused_attn=fused_attn),
                FeedForward(dim, mlp_dim),
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


# ---------------------------------------------------------------------------------------------
# model.py (Encoder, without pretraining-time masking)


class Encoder(nn.Module):
    def __init__(self, patch_size=8, dim=1024, depth=24, heads=16, dim_head=64, mlp_ratio=4.0):
        super().__init__()
        self.patch_size = patch_size
        self.dim = dim
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        self.patch_embedding = DynamicEmbedding(
            wave_dim=128, num_latent_tokens=128, patch_size=patch_size, embed_dim=dim,
            is_decoder=False,
        )
        self.transformer = Transformer(
            dim=dim, depth=depth, heads=heads, dim_head=dim_head, mlp_dim=int(dim * mlp_ratio),
            fused_attn=True,
        )

    def to_patch_embed(self, cube, waves):
        patches, waves_encoded = self.patch_embedding(cube, waves)  # [B L D]
        return patches, waves_encoded

    def add_encodings(self, patches, time, latlon, gsd):
        B, L, _ = patches.shape
        grid_size = int(L**0.5)
        pos_encoding = posemb_sincos_2d_with_gsd(
            h=grid_size, w=grid_size, dim=(self.dim - 8), gsd=gsd,
        ).to(patches.device).detach()  # [L (D - 8)]
        time_latlon = torch.hstack((time, latlon)).to(patches.device).detach()  # [B 8]
        pos_encoding = repeat(pos_encoding, "L D -> B L D", B=B)
        time_latlon = repeat(time_latlon, "B D -> B L D", L=L)
        # Not cast to patches.dtype: under bf16 autocast the sum must promote to float32, as in Clay's
        # code, so the residual stream through all the blocks is kept in float32.
        return patches + torch.cat((pos_encoding, time_latlon), dim=-1)

    def forward_features(self, pixels, time, latlon, gsd, waves, layers):
        """Run the encoder and return patch tokens after each block in `layers` (1-based).

        The final block's output gets the transformer's closing LayerNorm, as in Clay's own
        forward. Returns a list of [B L D] tensors (class token removed), in `layers` order.
        """
        patches, _ = self.to_patch_embed(pixels, waves)
        patches = self.add_encodings(patches, time, latlon, gsd)
        cls_tokens = repeat(self.cls_token, "1 1 D -> B 1 D", B=patches.shape[0])
        x = torch.cat((cls_tokens.to(patches.dtype), patches), dim=1)

        wanted = set(layers)
        depth = len(self.transformer.layers)
        out = {}
        for i, (attn, ff) in enumerate(self.transformer.layers, start=1):
            x = attn(x) + x
            x = ff(x) + x
            if i in wanted:
                out[i] = self.transformer.norm(x) if i == depth else x
            if i >= max(wanted):
                break
        return [out[i][:, 1:, :] for i in layers]
