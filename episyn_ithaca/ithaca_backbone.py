"""Exact PyTorch replica of Google DeepMind's Ithaca (Nature 2022) architecture.

Faithfully matches google-deepmind/ithaca:
- char_emb (34 x 256) + word_emb (35888 x 256) + trainable pos_emb (768 x 256) -> 768
- 8 BigBirdBlock layers (num_heads=4, qkv_dim=512, head_dim=128, mlp_dim=2048,
  block_size=64, num_rand_blocks=3, connectivity_seed=lyr, gelu-tanh, LN eps=1e-12)
- Output heads: mask (768->512->256 tied with char_emb), nsp (768->512->2),
  date (768->512->160), subregion (768->512->85)
- Supports exact official Flax checkpoint loading, --list_params, and hidden-state export.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_block_rand_mask(m: int, n: int, wm: int, wn: int, r: int, last_idx: int = -1) -> np.ndarray:
    """Exact port of ithaca/models/bigbird_attention.py:get_block_rand_mask."""
    num_blocks = m // wm
    rand_attn = np.zeros((num_blocks - 2, r), dtype=np.int64)
    a = np.array(range(1, n // wn - 1))
    last = (m // wn) - 1
    if last_idx > (2 * wn):
        last = (last_idx // wn) - 1
    for i in range(1, num_blocks - 1):
        start = i - 2
        end = i
        if i == 1:
            rand_attn[i - 1, :] = np.random.permutation(a[2:last])[:r]
        elif i == 2:
            rand_attn[i - 1, :] = np.random.permutation(a[3:last])[:r]
        elif i == num_blocks - 3:
            rand_attn[i - 1, :] = np.random.permutation(a[: max(0, last - 4)])[:r]
        elif i == num_blocks - 2:
            rand_attn[i - 1, :] = np.random.permutation(a[: max(0, last - 3)])[:r]
        else:
            if start > last:
                start = last
                rand_attn[i - 1, :] = np.random.permutation(a[:start])[:r]
            elif (end + 1) == last:
                rand_attn[i - 1, :] = np.random.permutation(a[:start])[:r]
            else:
                rand_attn[i - 1, :] = np.random.permutation(
                    np.concatenate((a[:start], a[end + 1 : last]))
                )[:r]
    return rand_attn


def build_bigbird_block_mask(
    seq_len: int,
    num_heads: int,
    block_size: int,
    num_rand_blocks: int,
    connectivity_seed: int,
) -> torch.Tensor:
    """Build exact boolean connectivity mask [num_heads, seq_len, seq_len] matching BigBird."""
    assert seq_len % block_size == 0
    num_blocks = seq_len // block_size
    block_mask = np.zeros((num_heads, num_blocks, num_blocks), dtype=bool)
    if num_blocks <= 7:
        # At <= 448 tokens (<= 7 blocks of 64), BigBird random block pool has < 3 non-adjacent blocks,
        # so exact full attention (all blocks attending to all blocks) is both exact and fast!
        block_mask[:, :, :] = True
        tok_mask = np.repeat(np.repeat(block_mask, block_size, axis=1), block_size, axis=2)
        return torch.from_numpy(tok_mask)
    rng_state = np.random.get_state()
    np.random.seed(connectivity_seed)
    try:
        rand_list = [
            get_block_rand_mask(
                seq_len,
                seq_len,
                block_size,
                block_size,
                num_rand_blocks,
                last_idx=min(seq_len, 1024),
            )
            for _ in range(num_heads)
        ]
    finally:
        np.random.set_state(rng_state)

    for h in range(num_heads):
        # Global first and last blocks attend to all blocks
        block_mask[h, 0, :] = True
        block_mask[h, -1, :] = True
        # Second block: {0, 1, 2, -1} + rand[0]
        block_mask[h, 1, [0, 1, 2, num_blocks - 1]] = True
        block_mask[h, 1, rand_list[h][0]] = True
        # Middle blocks: {0, l-1, l, l+1, -1} + rand[l-1]
        for l in range(2, num_blocks - 2):
            block_mask[h, l, [0, l - 1, l, l + 1, num_blocks - 1]] = True
            block_mask[h, l, rand_list[h][l - 1]] = True
        # Second last block: {0, -3, -2, -1} + rand[-1]
        block_mask[h, num_blocks - 2, [0, num_blocks - 3, num_blocks - 2, num_blocks - 1]] = True
        block_mask[h, num_blocks - 2, rand_list[h][-1]] = True

    # Expand block mask to token mask [H, L, L]
    tok_mask = np.repeat(np.repeat(block_mask, block_size, axis=1), block_size, axis=2)
    return torch.from_numpy(tok_mask)


@dataclass
class IthacaConfig:
    vocab_char_size: int = 34
    vocab_word_size: int = 35888
    word_char_emb_dim: int = 256
    emb_dim: int = 512
    qkv_dim: int = 512
    mlp_dim: int = 2048
    num_layers: int = 8
    num_heads: int = 4
    max_len: int = 768
    block_size: int = 64
    num_rand_blocks: int = 3
    output_subregions: int = 85
    output_date: int = 160
    dropout_rate: float = 0.1
    attention_dropout_rate: float = 0.1
    region_date_pooling: str = "first"
    use_output_mlp: bool = True
    ln_eps: float = 1e-12
    gelu_approximate: str = "tanh"
    init_std: float = 0.02
    pos_init_scale: float = 0.02
    use_bool_attn_mask: bool = True

    @property
    def d_model(self) -> int:
        # char (256) + word (256) + pos (256) = 768
        return self.word_char_emb_dim * 3


class IthacaMlpBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        mlp_dim: int,
        out_dim: int,
        dropout_rate: float = 0.1,
        out_dropout: bool = True,
        gelu_approximate: str = "tanh",
    ):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, out_dim)
        self.dropout_rate = dropout_rate
        self.out_dropout = out_dropout
        self.gelu_approximate = gelu_approximate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x, approximate=self.gelu_approximate)
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        x = self.fc2(x)
        if self.out_dropout:
            x = F.dropout(x, p=self.dropout_rate, training=self.training)
        return x


class BigBirdSelfAttentionPT(nn.Module):
    def __init__(
        self,
        d_model: int,
        qkv_dim: int,
        num_heads: int,
        block_size: int = 64,
        num_rand_blocks: int = 3,
        connectivity_seed: int = 0,
        attention_dropout_rate: float = 0.1,
        use_bool_attn_mask: bool = True,
    ):
        super().__init__()
        assert qkv_dim % num_heads == 0
        self.d_model = d_model
        self.qkv_dim = qkv_dim
        self.num_heads = num_heads
        self.head_dim = qkv_dim // num_heads
        self.block_size = block_size
        self.num_rand_blocks = num_rand_blocks
        self.connectivity_seed = connectivity_seed
        self.attention_dropout_rate = attention_dropout_rate
        self.use_bool_attn_mask = use_bool_attn_mask

        self.query = nn.Linear(d_model, qkv_dim, bias=False)
        self.key = nn.Linear(d_model, qkv_dim, bias=False)
        self.value = nn.Linear(d_model, qkv_dim, bias=False)
        self.out = nn.Linear(qkv_dim, d_model, bias=False)
        self._mask_cache: dict[tuple[int, torch.device], torch.Tensor] = {}

    def _get_conn_mask(self, padded_len: int, device: torch.device) -> torch.Tensor:
        key = (padded_len, device)
        if key not in self._mask_cache:
            m = build_bigbird_block_mask(
                padded_len,
                self.num_heads,
                self.block_size,
                self.num_rand_blocks,
                self.connectivity_seed,
            ).to(device=device)
            self._mask_cache[key] = m
        return self._mask_cache[key]

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D], padding_mask: [B, L] with 1 for valid, 0 for pad
        b, orig_len, _ = x.shape
        extra_len = self.block_size - (orig_len % self.block_size)
        padded_len = orig_len + extra_len

        x_pad = F.pad(x, (0, 0, 0, extra_len), value=0.0)
        # Match official BigBirdAttention: pad padding_mask with 0 (blocks padded tokens in softmax)
        pm_pad = F.pad(padding_mask.to(x.dtype), (0, extra_len), value=0.0)  # [B, P]

        q = self.query(x_pad).view(b, padded_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(x_pad).view(b, padded_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x_pad).view(b, padded_len, self.num_heads, self.head_dim).transpose(1, 2)

        conn_mask = self._get_conn_mask(padded_len, x.device)  # [H, P, P] bool
        # Key validity: [B, 1, 1, P]
        kv_valid = pm_pad[:, None, None, :] > 0.5
        # Official BigBird: attention allowed iff (conn_mask AND kv_valid)
        # Wait: for padded query positions we zero output at the end; avoid NaN in softmax by
        # ensuring global block 0 (at least token 0=<SOS>) is always valid.
        attn_allowed = conn_mask.unsqueeze(0) & kv_valid  # [B, H, P, P]

        # Pass boolean mask directly to SDPA to avoid allocating large float bias tensors per layer
        if self.use_bool_attn_mask:
            ctx = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_allowed,
                dropout_p=self.attention_dropout_rate if self.training else 0.0,
                is_causal=False,
            )
        else:
            attn_bias = torch.where(
                attn_allowed,
                torch.zeros((), dtype=q.dtype, device=q.device),
                torch.full((), -1e4, dtype=q.dtype, device=q.device),
            )
            ctx = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_bias,
                dropout_p=self.attention_dropout_rate if self.training else 0.0,
                is_causal=False,
            )  # [B, H, P, D_h]
        ctx = ctx.transpose(1, 2).contiguous().view(b, padded_len, self.qkv_dim)
        ctx = ctx * pm_pad.unsqueeze(-1)
        out = self.out(ctx)
        return out[:, :orig_len, :]


class BigBirdBlockPT(nn.Module):
    def __init__(self, cfg: IthacaConfig, layer_idx: int):
        super().__init__()
        d = cfg.d_model
        self.ln1 = nn.LayerNorm(d, eps=cfg.ln_eps)
        self.attn = BigBirdSelfAttentionPT(
            d_model=d,
            qkv_dim=cfg.qkv_dim,
            num_heads=cfg.num_heads,
            block_size=cfg.block_size,
            num_rand_blocks=cfg.num_rand_blocks,
            connectivity_seed=layer_idx,
            attention_dropout_rate=cfg.attention_dropout_rate,
            use_bool_attn_mask=cfg.use_bool_attn_mask,
        )
        self.ln2 = nn.LayerNorm(d, eps=cfg.ln_eps)
        self.mlp = IthacaMlpBlock(
            in_dim=d,
            mlp_dim=cfg.mlp_dim,
            out_dim=d,
            dropout_rate=cfg.dropout_rate,
            out_dropout=True,
            gelu_approximate=cfg.gelu_approximate,
        )
        self.dropout_rate = cfg.dropout_rate

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        h = self.attn(h, padding_mask)
        h = F.dropout(h, p=self.dropout_rate, training=self.training)
        x = x + h
        y = self.ln2(x)
        y = self.mlp(y)
        return x + y


def sinusoidal_pe(max_len: int, d_feature: int) -> torch.Tensor:
    pe = np.zeros((max_len, d_feature), dtype=np.float32)
    position = np.arange(0, max_len)[:, np.newaxis]
    div_term = np.exp(np.arange(0, d_feature, 2) * -(math.log(10000.0) / d_feature))
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)
    return torch.from_numpy(pe[np.newaxis, :, :])


class IthacaPyTorch(nn.Module):
    def __init__(self, cfg: Optional[IthacaConfig] = None):
        super().__init__()
        self.cfg = cfg or IthacaConfig()
        c = self.cfg
        self.char_emb = nn.Embedding(c.vocab_char_size, c.word_char_emb_dim)
        self.word_emb = nn.Embedding(c.vocab_word_size, c.word_char_emb_dim)
        self.pos_emb = nn.Parameter(sinusoidal_pe(c.max_len, c.word_char_emb_dim) * c.pos_init_scale)
        nn.init.normal_(self.char_emb.weight, std=c.init_std)
        nn.init.normal_(self.word_emb.weight, std=c.init_std)

        self.blocks = nn.ModuleList([BigBirdBlockPT(c, i) for i in range(c.num_layers)])
        self.encoder_norm = nn.LayerNorm(c.d_model, eps=c.ln_eps)

        self.mask_head = IthacaMlpBlock(
            c.d_model, c.emb_dim, c.word_char_emb_dim, c.dropout_rate, out_dropout=False, gelu_approximate=c.gelu_approximate
        )
        self.nsp_head = IthacaMlpBlock(
            c.d_model, c.emb_dim, 2, c.dropout_rate, out_dropout=False, gelu_approximate=c.gelu_approximate
        )
        self.date_head = IthacaMlpBlock(
            c.d_model, c.emb_dim, c.output_date, c.dropout_rate, out_dropout=False, gelu_approximate=c.gelu_approximate
        )
        self.region_head = IthacaMlpBlock(
            c.d_model, c.emb_dim, c.output_subregions, c.dropout_rate, out_dropout=False, gelu_approximate=c.gelu_approximate
        )
        self._init_linear_weights()

    def _init_linear_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode(
        self,
        text_char: torch.Tensor,
        text_word: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        return_all_layers: bool = False,
        return_input_cw: bool = False,
    ):
        if padding_mask is None:
            padding_mask = (text_char > 0).to(torch.float32)
        b, seq_len = text_char.shape
        x_c = self.char_emb(text_char)
        x_w = self.word_emb(text_word)
        x_cw = torch.cat([x_c, x_w], dim=-1)
        pe = self.pos_emb[:, :seq_len, :].expand(b, -1, -1)
        x = torch.cat([x_cw, pe], dim=-1)
        x = F.dropout(x, p=self.cfg.dropout_rate, training=self.training)

        all_hidden = []
        for blk in self.blocks:
            x = blk(x, padding_mask)
            if return_all_layers:
                all_hidden.append(x)
        x = self.encoder_norm(x)
        if return_all_layers:
            if return_input_cw:
                return x, all_hidden, padding_mask, x_cw
            return x, all_hidden, padding_mask
        if return_input_cw:
            return x, padding_mask, x_cw
        return x, padding_mask

    def forward(
        self,
        text_char: torch.Tensor,
        text_word: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ):
        x, pm = self.encode(text_char, text_word, padding_mask, return_all_layers=False)
        x_mask = self.mask_head(x)
        ce_w = F.dropout(self.char_emb.weight, p=self.cfg.dropout_rate, training=self.training)
        logits_mask = torch.matmul(x_mask, ce_w.transpose(0, 1))
        logits_nsp = self.nsp_head(x)

        if self.cfg.region_date_pooling == "first":
            pooled = x[:, 0, :]
        elif self.cfg.region_date_pooling == "average":
            denom = pm.sum(dim=1, keepdim=True).clamp(min=1.0)
            pooled = (x * pm.unsqueeze(-1)).sum(dim=1) / denom
        elif self.cfg.region_date_pooling == "sum":
            pooled = (x * pm.unsqueeze(-1)).sum(dim=1)
        else:
            raise ValueError(f"Unknown pooling: {self.cfg.region_date_pooling}")

        pred_date = self.date_head(pooled)
        logits_region = self.region_head(pooled)
        return pred_date, logits_region, logits_mask, logits_nsp

    def count_params(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        torso = sum(p.numel() for p in self.blocks.parameters()) + self.encoder_norm.weight.numel() + self.encoder_norm.bias.numel()
        emb = self.char_emb.weight.numel() + self.word_emb.weight.numel() + self.pos_emb.numel()
        heads = total - torso - emb
        return {"total": total, "embeddings": emb, "torso": torso, "heads": heads}


class IthacaWideHeadPT(IthacaPyTorch):
    """Parameter-matched wider-head baseline control (same unaltered [SOS] pooling & independent heads)."""

    def __init__(self, cfg: Optional[IthacaConfig] = None, wide_mlp_dim: int = 3840):
        super().__init__(cfg)
        c = self.cfg
        self.wide_mlp_dim = wide_mlp_dim
        self.mask_head = IthacaMlpBlock(
            c.d_model, wide_mlp_dim, c.word_char_emb_dim, c.dropout_rate, out_dropout=False, gelu_approximate=c.gelu_approximate
        )
        self.date_head = IthacaMlpBlock(
            c.d_model, wide_mlp_dim, c.output_date, c.dropout_rate, out_dropout=False, gelu_approximate=c.gelu_approximate
        )
        self.region_head = IthacaMlpBlock(
            c.d_model, wide_mlp_dim, c.output_subregions, c.dropout_rate, out_dropout=False, gelu_approximate=c.gelu_approximate
        )


def load_official_weights(model: IthacaPyTorch, pt_path: str) -> None:
    sd = torch.load(pt_path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"Loaded official weights: missing={len(missing)}, unexpected={len(unexpected)}")
    if missing:
        print("  Missing:", missing[:10])
    if unexpected:
        print("  Unexpected:", unexpected[:10])


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--list_params", action="store_true")
    args = ap.parse_args()
    if args.list_params:
        m = IthacaPyTorch()
        print("IthacaPyTorch params:", m.count_params())
        mw = IthacaWideHeadPT()
        print("IthacaWideHeadPT params:", mw.count_params())
