# Data Acquisition & Licensing

In compliance with open-science copyright and provenance standards, this repository does **not** redistribute the full Packard Humanities Institute (PHI) / I.PHI inscription corpus or large model checkpoints.

## Official Sources
1. **PHI Searchable Greek Inscriptions**: https://inscriptions.packhum.org/
2. **I.PHI Processing Pipeline** (Apache 2.0): https://github.com/sommerschield/iphi
3. **Preprocessed I.PHI Parquet Mirror** (Apache 2.0): https://huggingface.co/datasets/GBaker/I.PHI
4. **Official Ithaca Weights** (CC BY-SA 4.0): `https://storage.googleapis.com/ithaca-resources/models/checkpoint_v1.pkl`

## Included SHA-256 Anti-Leakage Split Manifests
- `splits/iphi_official_test_subsets.json`: Official `id%10==3` test split annotated into `test_strict_disjoint` vs `test_near_dup_overlap`.
- `splits/iphi_sandbox_cluster_disjoint.json`: Track 2 AutoSOTA sandbox split strictly inside official `train`.
- `splits/iphi_5fold_cluster_disjoint.json`: Track 3B full 5-fold strictly cluster-disjoint cross-validation manifest.
- `splits/iphi_athenian_decrees_blacklist.json`: Track 4 disputed Classical Athenian decrees blacklist (official 62-ID list from google-deepmind/ithaca, 58 present in I.PHI; 21 core decrees from Extended Data Table 3).
