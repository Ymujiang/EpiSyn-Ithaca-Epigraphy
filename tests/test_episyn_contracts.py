"""Unit tests verifying anti-leakage split contracts, determinism, shapes, and losses."""
import json
from pathlib import Path
import torch
from episyn_ithaca import EpiSynConfig, EpiSynIthaca, IthacaConfig, IthacaPyTorch
from episyn_ithaca.epigraphy_utils import ordinal_date_loss

ROOT = Path(__file__).resolve().parent.parent


def test_split_manifests_zero_leakage():
    sp = ROOT / "data" / "splits" / "iphi_sandbox_cluster_disjoint.json"
    d = json.loads(sp.read_text(encoding="utf-8"))
    tr = set(d["train_sub_ids"])
    va = set(d["val_cluster_disjoint_ids"])
    assert len(tr & va) == 0, "Sandbox train_sub and val_cluster_disjoint overlap!"

    ff = json.loads((ROOT / "data" / "splits" / "iphi_5fold_cluster_disjoint.json").read_text(encoding="utf-8"))
    folds = [set(f) for f in ff["folds"]]
    for i in range(5):
        for j in range(i + 1, 5):
            assert len(folds[i] & folds[j]) == 0, f"Folds {i} and {j} overlap!"

    ts = json.loads((ROOT / "data" / "splits" / "iphi_official_test_subsets.json").read_text(encoding="utf-8"))
    assert len(set(ts["test_strict_disjoint_ids"]) & set(ts["test_near_dup_overlap_ids"])) == 0


def test_forward_shapes_and_determinism():
    cfg = IthacaConfig(num_layers=2, max_len=128, vocab_word_size=256)
    torch.manual_seed(0)
    m1 = EpiSynIthaca(cfg, EpiSynConfig()).eval()
    torch.manual_seed(0)
    m2 = EpiSynIthaca(cfg, EpiSynConfig()).eval()
    c = torch.randint(1, 30, (2, 128))
    w = torch.randint(1, 200, (2, 128))
    pm = torch.ones((2, 128))
    out1 = m1(c, w, pm)
    out2 = m2(c, w, pm)
    assert out1[0].shape == (2, 160)
    assert out1[1].shape == (2, 85)
    assert out1[2].shape == (2, 128, 34)
    assert out1[3].shape == (2, 128, 2)
    assert torch.allclose(out1[0], out2[0], atol=1e-6)
    assert torch.allclose(out1[1], out2[1], atol=1e-6)


def test_ordinal_date_loss_nonnegative_and_monotonic():
    logits = torch.zeros((2, 160))
    target = torch.zeros((2, 160))
    target[:, 40:45] = 0.2
    dmin = torch.tensor([-400.0, -400.0])
    dmax = torch.tensor([-350.0, -350.0])
    avail = torch.tensor([True, True])
    loss_emd = ordinal_date_loss(logits, target, dmin, dmax, avail, emd_weight=0.08, interval_l1_weight=0.25)
    assert loss_emd.item() >= 0.0
    # Peak at exact decade should beat peak 500 years away
    near = torch.full((1, 160), -10.0); near[0, 42] = 10.0
    far = torch.full((1, 160), -10.0); far[0, 110] = 10.0
    l_near = ordinal_date_loss(near, target[:1], dmin[:1], dmax[:1], avail[:1], emd_weight=0.08, interval_l1_weight=0.25)
    l_far = ordinal_date_loss(far, target[:1], dmin[:1], dmax[:1], avail[:1], emd_weight=0.08, interval_l1_weight=0.25)
    assert l_near.item() < l_far.item()


def test_layer_weights_sum_to_one():
    cfg = IthacaConfig(num_layers=4, max_len=128, vocab_word_size=256)
    m = EpiSynIthaca(cfg, EpiSynConfig())
    lw = m.get_layer_weights()
    for head in ("mask", "region", "date"):
        assert len(lw[head]) == 4
        assert abs(sum(lw[head]) - 1.0) < 1e-5


def test_warm_start_zero_init_identity():
    cfg = IthacaConfig(num_layers=4, max_len=128, vocab_word_size=256)
    m = EpiSynIthaca(cfg, EpiSynConfig(warm_start=True)).eval()
    assert torch.allclose(m.pool_region.out_proj.weight, torch.zeros_like(m.pool_region.out_proj.weight))
    assert torch.allclose(m.pool_date.out_proj.weight, torch.zeros_like(m.pool_date.out_proj.weight))
    assert torch.allclose(m.morph_conv.stem_out.weight, torch.zeros_like(m.morph_conv.stem_out.weight))
    assert torch.allclose(m.morph_conv.pw_deep.weight, torch.zeros_like(m.morph_conv.pw_deep.weight))
    assert torch.allclose(m.film_net[-1].weight, torch.zeros_like(m.film_net[-1].weight))
    assert torch.allclose(m.prior_film.weight, torch.zeros_like(m.prior_film.weight))
    assert torch.allclose(m.reg_to_date[-1].weight, torch.zeros_like(m.reg_to_date[-1].weight))
    assert torch.allclose(m.date_to_reg[-1].weight, torch.zeros_like(m.date_to_reg[-1].weight))


def test_athenian_blacklist_complete_62_ids():
    bl = json.loads((ROOT / "data" / "splits" / "iphi_athenian_decrees_blacklist.json").read_text(encoding="utf-8"))
    assert len(bl["extended_blacklist_ids"]) == 62
    assert len(bl["present_extended_ids"]) == 58
    assert len(bl["core_decrees"]) == 21


def test_track3c_convergence_ledger_valid():
    t3c_path = ROOT / "results" / "track3c_fold0_convergence.json"
    if not t3c_path.is_file():
        return
    d = json.loads(t3c_path.read_text(encoding="utf-8"))
    assert d["fold"] == 0 and d["epochs"] == 8
    for mk in ("Ithaca-Scratch", "Ithaca-Scratch-Wide", "EpiSyn-Scratch"):
        eps = d["models"][mk]["epochs"]
        assert len(eps) == 8
        assert [e["epoch"] for e in eps] == list(range(1, 9))
        assert len(d["posthoc_logit_adjustment"][mk]) == 7
