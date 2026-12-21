"""EpiSyn-Ithaca: Spatio-Temporal Synergistic Multi-Scale Epigraphic Network.

Implements modular, ablatable enhancements over the unaltered Ithaca (Nature 2022) torso:
1. Multi-Layer Epigraphic Feature Pyramid (learnable softmax mixing over 8 Transformer layers)
2. Task-Disentangled Multi-Query Attentive Pooling (separate dialect/region & dating queries)
3. Bidirectional Spatio-Temporal Cross-Conditioning + FiLM-Guided Restoration Decoder
4. Local Morphological Multi-Scale Depthwise Conv Residual Branch for Lacuna Boundaries
5. Optional diagnostic/rejected AutoSOTA variant: heavy_cross_attn_head (over-parameterized)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ithaca_backbone import IthacaConfig, IthacaMlpBlock, IthacaPyTorch


@dataclass
class EpiSynConfig:
    use_layer_pyramid: bool = True
    use_disentangled_pooling: bool = True
    use_spatiotemporal_film: bool = True
    use_local_morph_conv: bool = True
    num_pool_queries: int = 4
    cond_dim: int = 256
    film_scale: float = 0.25
    use_heavy_cross_attn: bool = False  # C6 diagnostic variant
    layer_dropout: float = 0.0
    dropout_rate: float = 0.1
    warm_start: bool = False  # True when loading official checkpoint_v1.pkl


class MultiQueryAttentivePool(nn.Module):
    """Task-specific multi-query attentive pooling over valid sequence tokens."""

    def __init__(
        self,
        d_model: int,
        num_queries: int = 4,
        out_dim: int = 768,
        dropout: float = 0.1,
        init_gate: float = 0.0,
        warm_start: bool = False,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.q_proj = nn.Parameter(torch.randn(num_queries, d_model) * 0.02)
        self.k_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.v_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.out_proj = nn.Linear(num_queries * d_model, out_dim)
        if warm_start:
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
        self.gate = nn.Parameter(torch.tensor(init_gate))  # Smooth residual from [SOS] token
        self.dropout = dropout

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor, return_attn: bool = False):
        # x: [B, L, D], padding_mask: [B, L]
        sos = x[:, 0, :]
        k = self.k_norm(x)
        v = self.v_norm(x)
        scores = torch.einsum("bld,qd->bql", k, self.q_proj) / (x.shape[-1] ** 0.5)
        scores = scores.masked_fill(padding_mask.unsqueeze(1) <= 0.5, -1e4)
        attn = F.softmax(scores, dim=-1)
        attn_drop = F.dropout(attn, p=self.dropout, training=self.training)
        pooled = torch.einsum("bql,bld->bqd", attn_drop, v).reshape(x.shape[0], -1)
        pooled = self.out_proj(pooled)
        alpha = torch.sigmoid(self.gate)
        out = sos + alpha * pooled
        if return_attn:
            return out, attn.mean(dim=1)  # [B, L]
        return out


class LocalMorphConvBranch(nn.Module):
    """Multi-scale depthwise conv + direct raw (char, word) morphological stem for lacuna boundaries."""

    def __init__(self, d_model: int, cw_dim: int = 512, dropout: float = 0.1, warm_start: bool = False):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, eps=1e-6)
        self.dw3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.dw5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.pw_deep = nn.Linear(d_model * 2, d_model)

        # Direct shift-invariant morphological stem on raw (char_emb, word_emb)
        self.stem_norm = nn.LayerNorm(cw_dim, eps=1e-6)
        self.stem_c3 = nn.Conv1d(cw_dim, 256, kernel_size=3, padding=1)
        self.stem_c5 = nn.Conv1d(cw_dim, 256, kernel_size=5, padding=2)
        self.stem_d2 = nn.Conv1d(512, 256, kernel_size=5, padding=4, dilation=2)
        self.stem_out = nn.Linear(256, d_model)

        if warm_start:
            nn.init.zeros_(self.pw_deep.weight)
            nn.init.zeros_(self.pw_deep.bias)
            nn.init.zeros_(self.stem_out.weight)
            nn.init.zeros_(self.stem_out.bias)

        self.gate = nn.Parameter(torch.tensor(-1.0 if warm_start else 0.0))
        self.dropout = dropout

    def forward(self, x: torch.Tensor, x_cw: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        pm = padding_mask.unsqueeze(-1).to(x.dtype)
        h = self.norm(x) * pm
        ht = h.transpose(1, 2)
        c3 = F.gelu(self.dw3(ht), approximate="tanh")
        c5 = F.gelu(self.dw5(ht), approximate="tanh")
        deep_out = self.pw_deep(torch.cat([c3, c5], dim=1).transpose(1, 2))

        xcw = (self.stem_norm(x_cw) * pm).transpose(1, 2)
        s3 = F.gelu(self.stem_c3(xcw), approximate="tanh")
        s5 = F.gelu(self.stem_c5(xcw), approximate="tanh")
        sd = F.gelu(self.stem_d2(torch.cat([s3, s5], dim=1)), approximate="tanh").transpose(1, 2)
        morph_out = self.stem_out(sd)

        out = F.dropout(deep_out + morph_out, p=self.dropout, training=self.training) * pm
        return x + torch.sigmoid(self.gate) * out


class EpiSynIthaca(nn.Module):
    """Spatio-Temporal Synergistic Multi-Scale Epigraphic Network."""

    def __init__(self, ithaca_cfg: Optional[IthacaConfig] = None, syn_cfg: Optional[EpiSynConfig] = None):
        super().__init__()
        self.ithaca_cfg = ithaca_cfg or IthacaConfig()
        self.syn_cfg = syn_cfg or EpiSynConfig()
        c = self.ithaca_cfg
        s = self.syn_cfg
        d = c.d_model

        # Exact Ithaca backbone (compatible with official checkpoint_v1.pkl!)
        self.backbone = IthacaPyTorch(c)

        # 1. Task-specific Multi-Layer Epigraphic Feature Pyramid
        if s.use_layer_pyramid:
            init_w = torch.zeros(c.num_layers)
            if s.warm_start:
                # Favor top layer strongly so warm-start begins cleanly at Ithaca-Official
                init_w[-1] = 8.0
            self.layer_logits_mask = nn.Parameter(init_w.clone())
            self.layer_logits_region = nn.Parameter(init_w.clone())
            self.layer_logits_date = nn.Parameter(init_w.clone())
            self.pyr_inter_norms = nn.ModuleList(
                [nn.LayerNorm(d, eps=c.ln_eps) for _ in range(c.num_layers - 1)]
            )
            self.pyr_norm_mask = nn.LayerNorm(d, eps=c.ln_eps)
            self.pyr_norm_region = nn.LayerNorm(d, eps=c.ln_eps)
            self.pyr_norm_date = nn.LayerNorm(d, eps=c.ln_eps)
            init_scale = 0.0 if s.warm_start else 0.1
            self.pyr_scale_mask = nn.Parameter(torch.tensor(init_scale))
            self.pyr_scale_region = nn.Parameter(torch.tensor(init_scale))
            self.pyr_scale_date = nn.Parameter(torch.tensor(init_scale))

        # 2. Task-Disentangled Multi-Query Attentive Pooling
        if s.use_disentangled_pooling:
            g_init = -2.0 if s.warm_start else 0.0
            self.pool_region = MultiQueryAttentivePool(d, s.num_pool_queries, d, s.dropout_rate, init_gate=g_init, warm_start=s.warm_start)
            self.pool_date = MultiQueryAttentivePool(d, s.num_pool_queries, d, s.dropout_rate, init_gate=g_init, warm_start=s.warm_start)

        # 3. Local Morphological Conv Residual Branch (restoration stream)
        if s.use_local_morph_conv:
            self.morph_conv = LocalMorphConvBranch(d, cw_dim=c.word_char_emb_dim * 2, dropout=s.dropout_rate, warm_start=s.warm_start)

        # 4. Bidirectional Spatio-Temporal Cross-Conditioning + FiLM-Guided Restoration
        if s.use_spatiotemporal_film:
            self.reg_to_date = nn.Sequential(
                nn.Linear(d, s.cond_dim),
                nn.GELU(approximate="tanh"),
                nn.Dropout(s.dropout_rate),
                nn.Linear(s.cond_dim, d),
            )
            self.date_to_reg = nn.Sequential(
                nn.Linear(d, s.cond_dim),
                nn.GELU(approximate="tanh"),
                nn.Dropout(s.dropout_rate),
                nn.Linear(s.cond_dim, d),
            )
            if s.warm_start:
                nn.init.zeros_(self.reg_to_date[-1].weight)
                nn.init.zeros_(self.reg_to_date[-1].bias)
                nn.init.zeros_(self.date_to_reg[-1].weight)
                nn.init.zeros_(self.date_to_reg[-1].bias)
            self.cross_gate_r = nn.Parameter(torch.tensor(-2.0))
            self.cross_gate_d = nn.Parameter(torch.tensor(-2.0))

            # FiLM conditioning of restoration hidden states using inferred (region, date)
            self.film_net = nn.Sequential(
                nn.Linear(d * 2, s.cond_dim),
                nn.GELU(approximate="tanh"),
                nn.Dropout(s.dropout_rate),
                nn.Linear(s.cond_dim, d * 2),
            )
            nn.init.zeros_(self.film_net[-1].weight)
            nn.init.zeros_(self.film_net[-1].bias)
            # Auxiliary posterior projection from predicted region/date logits
            self.prior_emb_r = nn.Linear(c.output_subregions, s.cond_dim // 2)
            self.prior_emb_d = nn.Linear(c.output_date, s.cond_dim // 2)
            self.prior_film = nn.Linear(s.cond_dim, d)
            nn.init.zeros_(self.prior_film.weight)
            nn.init.zeros_(self.prior_film.bias)

        # 5. Optional diagnostic negative variant: heavy extra cross-attention decoder block
        if s.use_heavy_cross_attn:
            self.heavy_attn = nn.MultiheadAttention(d, num_heads=8, dropout=s.dropout_rate, batch_first=True)
            self.heavy_ffn = IthacaMlpBlock(d, d * 4, d, s.dropout_rate, out_dropout=True)
            self.heavy_ln1 = nn.LayerNorm(d, eps=1e-6)
            self.heavy_ln2 = nn.LayerNorm(d, eps=1e-6)

    def load_official_ithaca(self, pt_path: str) -> None:
        sd = torch.load(pt_path, map_location="cpu", weights_only=True)
        missing, unexpected = self.backbone.load_state_dict(sd, strict=False)
        print(f"Loaded official weights into EpiSynIthaca.backbone: missing={len(missing)}, unexpected={len(unexpected)}")

    def _mix_layers(self, all_hidden: list[torch.Tensor], logits: torch.Tensor, norm: nn.Module, final_x: torch.Tensor) -> torch.Tensor:
        # Stack [L_layers, B, T, D]; replace top raw hidden with encoder_norm output so warm-start == exact Ithaca
        stack = torch.stack(all_hidden[:-1] + [final_x], dim=0)
        w = F.softmax(logits, dim=0).view(-1, 1, 1, 1)
        mixed = (stack * w).sum(dim=0)
        # Keep pure identity when top weight ~ 1.0 (avoid extra LN distortion on warm-start)
        return 0.5 * mixed + 0.5 * norm(mixed) if self.training else (0.5 * mixed + 0.5 * norm(mixed))

    def get_layer_weights(self) -> dict[str, list[float]]:
        if not self.syn_cfg.use_layer_pyramid:
            return {}
        return {
            "mask": F.softmax(self.layer_logits_mask, dim=0).detach().cpu().tolist(),
            "region": F.softmax(self.layer_logits_region, dim=0).detach().cpu().tolist(),
            "date": F.softmax(self.layer_logits_date, dim=0).detach().cpu().tolist(),
        }

    def forward(
        self,
        text_char: torch.Tensor,
        text_word: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        return_extras: bool = False,
    ):
        s = self.syn_cfg
        c = self.ithaca_cfg
        enc = self.backbone.encode(
            text_char, text_word, padding_mask, return_all_layers=s.use_layer_pyramid, return_input_cw=s.use_local_morph_conv
        )
        if s.use_layer_pyramid and s.use_local_morph_conv:
            final_x, all_hidden, pm, x_cw = enc
        elif s.use_layer_pyramid:
            final_x, all_hidden, pm = enc
            x_cw = None
        elif s.use_local_morph_conv:
            final_x, pm, x_cw = enc
            all_hidden = None
        else:
            final_x, pm = enc
            all_hidden = None
            x_cw = None

        # 1. Layer pyramid representations
        if s.use_layer_pyramid:
            # LayerNorm intermediate layers before mixing; keep final_x exact for smooth warm-start parity
            normed_inter = [ln(h) for ln, h in zip(self.pyr_inter_norms, all_hidden[:-1])]
            stack = torch.stack(normed_inter + [final_x], dim=0)
            wm = F.softmax(self.layer_logits_mask, dim=0)
            wr = F.softmax(self.layer_logits_region, dim=0)
            wd = F.softmax(self.layer_logits_date, dim=0)
            h_mask = (stack * wm.view(-1, 1, 1, 1)).sum(dim=0)
            h_reg = (stack * wr.view(-1, 1, 1, 1)).sum(dim=0)
            h_date = (stack * wd.view(-1, 1, 1, 1)).sum(dim=0)
            h_mask = h_mask + self.pyr_scale_mask * self.pyr_norm_mask(h_mask)
            h_reg = h_reg + self.pyr_scale_region * self.pyr_norm_region(h_reg)
            h_date = h_date + self.pyr_scale_date * self.pyr_norm_date(h_date)
        else:
            h_mask = h_reg = h_date = final_x

        # 2. Task-disentangled pooling for Region & Date
        attn_reg = attn_date = None
        if s.use_disentangled_pooling:
            if return_extras:
                z_reg, attn_reg = self.pool_region(h_reg, pm, return_attn=True)
                z_date, attn_date = self.pool_date(h_date, pm, return_attn=True)
            else:
                z_reg = self.pool_region(h_reg, pm)
                z_date = self.pool_date(h_date, pm)
        else:
            z_reg = h_reg[:, 0, :]
            z_date = h_date[:, 0, :]

        # 3. Bidirectional Spatio-Temporal Cross-Conditioning
        if s.use_spatiotemporal_film:
            gr = torch.sigmoid(self.cross_gate_r)
            gd = torch.sigmoid(self.cross_gate_d)
            z_reg_c = z_reg + gr * self.date_to_reg(z_date)
            z_date_c = z_date + gd * self.reg_to_date(z_reg)
        else:
            z_reg_c, z_date_c = z_reg, z_date

        # Region & Date logits
        logits_region = self.backbone.region_head(z_reg_c)
        pred_date = self.backbone.date_head(z_date_c)

        # 4. Local Morph-Conv + FiLM-Guided Restoration Decoder
        if s.use_local_morph_conv:
            h_mask = self.morph_conv(h_mask, x_cw, pm)

        film_norm = None
        if s.use_spatiotemporal_film:
            ctx_rd = torch.cat([z_reg_c, z_date_c], dim=-1)
            gb = self.film_net(ctx_rd)
            gamma, beta = gb.chunk(2, dim=-1)
            gamma = torch.tanh(gamma) * s.film_scale
            beta = torch.tanh(beta) * s.film_scale
            # Posterior feedback from (region_prob, date_prob)
            p_r = F.softmax(logits_region, dim=-1)
            p_d = F.softmax(pred_date, dim=-1)
            pr_shift = self.prior_film(torch.cat([self.prior_emb_r(p_r), self.prior_emb_d(p_d)], dim=-1))
            h_mask = h_mask * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1) + s.film_scale * torch.tanh(pr_shift).unsqueeze(1)
            if return_extras:
                film_norm = (gamma.norm(dim=-1) + beta.norm(dim=-1)).detach()

        if s.use_heavy_cross_attn:
            q_h = self.heavy_ln1(h_mask)
            attn_out, _ = self.heavy_attn(q_h, q_h, q_h, key_padding_mask=(pm <= 0.5))
            h_mask = h_mask + attn_out
            h_mask = h_mask + self.heavy_ffn(self.heavy_ln2(h_mask))

        # Exact tied character prediction head
        x_mask = self.backbone.mask_head(h_mask)
        ce_w = F.dropout(self.backbone.char_emb.weight, p=c.dropout_rate, training=self.training)
        logits_mask = torch.matmul(x_mask, ce_w.transpose(0, 1))
        logits_nsp = self.backbone.nsp_head(final_x)

        outputs = (pred_date, logits_region, logits_mask, logits_nsp)
        if return_extras:
            extras = {
                "attn_region": attn_reg,
                "attn_date": attn_date,
                "film_norm": film_norm,
                "layer_weights": self.get_layer_weights(),
            }
            return outputs, extras
        return outputs

    def count_params(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        base = self.backbone.count_params()
        return {
            **base,
            "episyn_total": total,
            "added_params": total - base["total"],
            "added_pct": round(100.0 * (total - base["total"]) / base["total"], 2),
        }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--list_params", action="store_true")
    args = ap.parse_args()
    if args.list_params:
        m = EpiSynIthaca()
        print("EpiSynIthaca params:", m.count_params())
        m_heavy = EpiSynIthaca(syn_cfg=EpiSynConfig(use_heavy_cross_attn=True))
        print("EpiSynIthaca (heavy_cross_attn) params:", m_heavy.count_params())
