"""Shared Ithaca / EpiSyn-Ithaca data encoding, loss functions, and exact metrics."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

WORD_RE = re.compile(r"\w+")
DATE_MIN = -800
DATE_MAX = 800
DATE_INTERVAL = 10
DATE_BINS = 160
DATE_CENTERS = np.arange(DATE_MIN + DATE_INTERVAL / 2.0, DATE_MAX + DATE_INTERVAL / 2.0, DATE_INTERVAL, dtype=np.float32)


class IthacaVocab:
    def __init__(self, meta_path: Path | str):
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        a = meta["alphabet"]
        self.char2idx: dict[str, int] = a["char2idx"]
        self.idx2char: list[str] = a["idx2char"]
        self.word2idx: dict[str, int] = a["word2idx"]
        self.idx2word: list[str] = a["idx2word"]
        self.pad_idx: int = int(a["pad_idx"])
        self.sos_idx: int = int(a["sos_idx"])
        self.unk_idx: int = int(a["unk_idx"])
        self.missing_idx: int = self.char2idx[a["missing"]]
        self.space_idx: int = self.char2idx[a["space"]]
        self.dot_idx: int = self.char2idx["."]
        self.alphabet_start_idx: int = int(a["alphabet_start_idx"])
        self.alphabet_end_idx: int = int(a["alphabet_end_idx"])
        self.missing: str = a["missing"]
        self.space: str = a["space"]
        self.sos: str = a["sos"]
        self.pad: str = a["pad"]
        self.region_sub_names: dict[int, str] = {
            int(k): v for k, v in meta["region_map"]["sub"]["names_inv"].items()
        }
        # Allowed restoration character indices: space + alphabet + numerals (5..32)
        self.valid_restore_ids = [self.space_idx] + list(range(self.alphabet_start_idx, self.alphabet_end_idx + 1))

    def encode(self, text: str, max_len: int = 768, prepend_sos: bool = True) -> tuple[np.ndarray, np.ndarray, int]:
        """Encode cleaned Greek inscription (brackets removed) to padded char/word indices."""
        if prepend_sos:
            full = self.sos + text[: max_len - 1]
        else:
            full = text[:max_len]
        L = len(full)
        c_arr = np.full(max_len, self.pad_idx, dtype=np.int64)
        w_arr = np.full(max_len, self.pad_idx, dtype=np.int64)
        w_arr[:L] = self.unk_idx
        c_map = self.char2idx
        unk = self.unk_idx
        for i, ch in enumerate(full):
            c_arr[i] = c_map.get(ch, unk)
        w_map = self.word2idx
        for m in WORD_RE.finditer(full):
            wid = w_map.get(m.group())
            if wid is not None:
                w_arr[m.start() : m.end()] = wid
        return c_arr, w_arr, L

    def decode(self, idxs: np.ndarray | list[int], strip_sos: bool = True, strip_pad: bool = True) -> str:
        out = []
        for idx in idxs:
            ii = int(idx)
            if strip_pad and ii == self.pad_idx:
                break
            if strip_sos and ii == self.sos_idx:
                continue
            out.append(self.idx2char[ii])
        return "".join(out)


def date_range_to_dist(
    date_min: float,
    date_max: float,
    num_bins: int = DATE_BINS,
    d_min: int = DATE_MIN,
    d_max: int = DATE_MAX,
    interval: int = DATE_INTERVAL,
) -> np.ndarray:
    """Uniform probability distribution across overlapping 10-year bins."""
    dist = np.zeros(num_bins, dtype=np.float32)
    b_min = int(np.floor((date_min - d_min) / interval))
    b_max = int(np.floor((date_max - d_min) / interval))
    b_min = max(0, min(num_bins - 1, b_min))
    b_max = max(b_min, min(num_bins - 1, b_max))
    dist[b_min : b_max + 1] = 1.0
    s = dist.sum()
    if s > 0:
        dist /= s
    return dist


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def compute_date_distance_np(pred_years: np.ndarray, target_min: np.ndarray, target_max: np.ndarray) -> np.ndarray:
    """Exact Nature 2022 Years distance to ground-truth interval [min, max]."""
    return np.maximum(0.0, np.maximum(target_min - pred_years, pred_years - target_max))


def compute_crps_np(pred_probs: np.ndarray, target_dist: np.ndarray) -> np.ndarray:
    """Discrete Ranked Probability Score (CRPS) across ordered decade bins."""
    cdf_p = np.cumsum(pred_probs, axis=-1)
    cdf_t = np.cumsum(target_dist, axis=-1)
    return np.sum((cdf_p - cdf_t) ** 2, axis=-1)


def compute_ece_np(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=-1)
    preds = probs.argmax(axis=-1)
    correct = (preds == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += abs(correct[mask].mean() - conf[mask].mean()) * (mask.sum() / n)
    return float(ece)


def ordinal_date_loss(
    date_logits: torch.Tensor,
    target_dist: torch.Tensor,
    date_min: torch.Tensor,
    date_max: torch.Tensor,
    date_available: torch.Tensor,
    emd_weight: float = 0.0,
    interval_l1_weight: float = 0.0,
) -> torch.Tensor:
    """KL divergence (Ithaca baseline) + optional CDF-EMD (RPS) + expected-year interval L1."""
    log_q = F.log_softmax(date_logits, dim=-1)
    q = log_q.exp()
    p = target_dist.clamp(min=0.0)
    p_sum = p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    p = p / p_sum
    log_p = torch.where(p > 0, torch.log(p.clamp(min=1e-12)), torch.zeros_like(p))
    kl = F.relu((p * (log_p - log_q)).sum(dim=-1))

    loss = kl
    if emd_weight > 0.0:
        cdf_p = torch.cumsum(p, dim=-1)
        cdf_q = torch.cumsum(q, dim=-1)
        # Mean L2 / RPS on CDF (scaled by 1/10 so magnitude matches KL nicely)
        emd = ((cdf_p - cdf_q) ** 2).sum(dim=-1)
        loss = loss + emd_weight * emd
    if interval_l1_weight > 0.0:
        centers = torch.arange(
            DATE_MIN + DATE_INTERVAL / 2.0,
            DATE_MAX + DATE_INTERVAL / 2.0,
            DATE_INTERVAL,
            device=date_logits.device,
            dtype=date_logits.dtype,
        )
        pred_year = (q * centers).sum(dim=-1)
        l1 = F.relu(date_min - pred_year) + F.relu(pred_year - date_max)
        loss = loss + interval_l1_weight * (l1 / 100.0)

    avail = date_available.to(loss.dtype)
    return (loss * avail).sum() / avail.sum().clamp(min=1.0)


@torch.no_grad()
def gpu_nonseq_beam_search(
    model,
    vocab: IthacaVocab,
    text: str,
    mask_positions: list[int],
    beam_width: int = 20,
    device: torch.device | str = "cuda",
    max_len: int = 768,
) -> list[tuple[str, float]]:
    """Exact vectorized GPU port of Ithaca's non-sequential beam search (beam_search_batch_2d).

    mask_positions: 0-based indices into `text` (without SOS). Returns top-`beam_width`
    predicted strings for the masked slice (in original order) and their log-probs.
    """
    valid_ids = torch.tensor(vocab.valid_restore_ids, device=device, dtype=torch.long)
    # Build initial masked text (with SOS at position 0)
    full_chars = list(vocab.sos + text[: max_len - 1])
    for mp in mask_positions:
        full_chars[mp + 1] = vocab.missing
    base_str = "".join(full_chars)
    orig_len = len(base_str)

    # Represent each beam entry as (char_ids_tensor[max_len], word_ids_tensor[max_len], str, remaining_mask_positions_1based, logprob)
    # CRITICAL: Always pad to max_len=768 so BigBird connectivity graph (13 blocks) matches official training identically!
    init_c, init_w, _ = vocab.encode(base_str, max_len=max_len, prepend_sos=False)
    rem0 = tuple(mp + 1 for mp in mask_positions)
    beam = [(init_c, init_w, base_str, rem0, 0.0)]
    completed: dict[tuple[int, ...], float] = {}
    ordered_pos = [mp + 1 for mp in sorted(mask_positions)]

    for _step in range(len(mask_positions)):
        if not beam:
            break
        c_batch = np.stack([x[0] for x in beam], axis=0)
        w_batch = np.stack([x[1] for x in beam], axis=0)
        c_t = torch.from_numpy(c_batch).to(device=device, dtype=torch.long)
        w_t = torch.from_numpy(w_batch).to(device=device, dtype=torch.long)
        pm_t = (c_t > 0).to(torch.float32)

        _, _, mask_logits, _ = model(c_t, w_t, pm_t)
        log_probs = F.log_softmax(mask_logits.float(), dim=-1)  # [B, L, V]
        # Restrict strictly to valid restoration characters (space + Greek alphabet + numerals)
        valid_lp = log_probs[:, :, valid_ids].cpu().numpy()  # [B, L, V_valid]
        valid_ids_np = vocab.valid_restore_ids

        next_candidates: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray, str, tuple[int, ...], float]] = {}
        for bi, (c_arr, _w_arr, s_cur, rem, lp_cur) in enumerate(beam):
            # Score (pos, char) pairs over remaining mask positions, pick top beam_width*2 globally
            rem_list = list(rem)
            sub_lp = valid_lp[bi, rem_list, :]  # [R, V_valid]
            flat = sub_lp.ravel()
            k_take = min(len(flat), max(beam_width, 20))
            top_flat = np.argpartition(-flat, k_take - 1)[:k_take]
            top_flat = top_flat[np.argsort(-flat[top_flat])]

            for fi in top_flat:
                ri = int(fi // len(valid_ids_np))
                vi = int(fi % len(valid_ids_np))
                pos = rem_list[ri]
                cid = valid_ids_np[vi]
                new_lp = float(lp_cur + sub_lp[ri, vi])

                new_c = c_arr.copy()
                new_c[pos] = cid
                key = tuple(int(new_c[p]) for p in ordered_pos)
                new_rem = tuple(p for p in rem_list if p != pos)

                if not new_rem:
                    prev_lp = completed.get(key)
                    if prev_lp is None or new_lp > prev_lp:
                        completed[key] = new_lp
                else:
                    prev_cand = next_candidates.get(key)
                    if prev_cand is None or new_lp > prev_cand[4]:
                        new_s = s_cur[:pos] + vocab.idx2char[cid] + s_cur[pos + 1 :]
                        _, new_w, _ = vocab.encode(new_s, max_len=max_len, prepend_sos=False)
                        next_candidates[key] = (new_c, new_w, new_s, new_rem, new_lp)

        if next_candidates:
            beam = sorted(next_candidates.values(), key=lambda x: x[4], reverse=True)[:beam_width]
        else:
            beam = []

    top_items = sorted(completed.items(), key=lambda kv: kv[1], reverse=True)[:beam_width]
    return ["".join(vocab.idx2char[c] for c in key) for key, _ in top_items], [lp for _, lp in top_items]
