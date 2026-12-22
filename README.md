# EpiSyn-Ithaca: 防泄漏古希腊铭文 AutoSOTA 评测沙箱与时空协同模型

**Leak-Free Evaluation Sandbox & Spatio-Temporal Synergistic Network (`EpiSyn-Ithaca`) for Ancient Epigraphic Restoration and Attribution**

## 简介 / Overview
本仓库为基于 *Nature* 2022 标杆模型 **Ithaca** (`10.1038/s41586-022-04448-z`) 的可复现开源研究发布，包含：
1. **纯 PyTorch 1:1 复刻主干** (`episyn_ithaca/ithaca_backbone.py`)：精确对齐 BigBird 块稀疏随机图与官方 Flax 权重（49,022,967 参数，零缺失）。
2. **I.PHI 防泄漏簇隔离审计与切分清单** (`data/splits/`)：揭示官方 `PHI ID % 10` 划分中 **35.11%（2,741/7,808）** 的近重复/长子串重叠与性能虚高。
3. **EpiSyn-Ithaca 时空协同架构** (`episyn_ithaca/modeling_episyn.py`)：跨层铭文特征金字塔、任务解耦多查询汇聚、双向时空门控互耦 + FiLM 补全调制、局部形态卷积残差分支及序数 CDF-EMD 年代损失。
4. **全流程实验账本与契约测试** (`results/*.json`, `tests/test_episyn_contracts.py`)。

## 核心实证结果 / Key Results (NVIDIA RTX 5080, 100% Same-Hardware)
- **Gate 0 官权复现**：Region Top-1 `71.20%` (pub `70.8%`), Top-3 `82.38%` (`82.1%`), Date Mean `29.13y` (`29.3y`), Median `2.98y` (`3.0y`), Restor Top-20 `78.50%` (`78.3%`), no-guess CER `26.63%` (`26.3%`).
- **隐性泄漏剖析**：官方 `id%10` 测试集含 `35.11%` (2,741/7,808) 近重复/稀缺子串重叠；严格簇隔离子集 Region Top-1 下降 `23.19 pp` (`86.25% -> 63.06%`), Date Mean 恶化 `+20.30y` (`16.94y -> 37.24y`).
- **Track 3B 五折严格簇隔离从头交叉验证 (`n=78,608`)**：`EpiSyn-Scratch` (58.67M) 全面优于 `Ithaca-Scratch` (49.02M) 与参数对齐 `Ithaca-Scratch-Wide` (58.37M)：Restor `26.34%` vs `14.28%/14.28%` (`+12.06 pp`), RegT1 `31.09%` vs `25.27%/27.05%`, RegMF1 `7.35%` vs `4.37%/5.40%`, Date `66.55y` vs `88.60y/85.32y`, CRPS `5.634` vs `7.189/6.883` (`McNemar χ²=1971.0, OR=2.516`).
- **Track 3C Fold-0 长周期收敛曲线 (`8 Epochs = 4× Track 3B`) & 后验轻度 Logit 调整**：验证更长训练预算下 `EpiSyn-Scratch` 与基线及参数对齐宽头对照的渐近收敛差距，以及仅使用训练集经验先验 `π_train` 的后验温度扫描 (`τ∈[0, 1]`)，完整账本见 `results/track3c_fold0_convergence.json`。
- **Track 4 古典雅典争议法令重断代**（严格排除官方 62 个黑名单中全部 58 件在库铭文）：21 件核心法令距学界新断代平均误差 `EpiSyn-Scratch-AthExcl` `22.74y` vs `Ithaca-Scratch-AthExcl` `33.39y` vs 传统 PHI `23.17y`.

## 快速开始 / Quick Start
```bash
pip install -r requirements.txt
pytest tests/test_episyn_contracts.py
python -m episyn_ithaca.profile_cli --list_params --profile
```

数据获取与许可说明详见 [`data/DATA_README.md`](data/DATA_README.md)。

## 致谢与许可 / Acknowledgements & License
Code is released under MIT License. Ancient Greek inscription metadata derives from the Packard Humanities Institute (https://inscriptions.packhum.org/) and I.PHI (Apache 2.0).
