# Result provenance
- original/: exact supplied CSV tables from the corrected STA 7719 report, not newly estimated.
- reproduced/: independent NumPy/SciPy/scikit-learn implementation run on the same data and split. Cox and log-rank estimates agree closely with original results. The lightweight forest uses quantile candidate splits, KM leaves, and a smaller search; neural Cox uses NumPy-based Adam. These are not exact scikit-survival/TensorFlow replications. The IPCW convention also differs slightly.
- figures/: newly generated plots use original benchmark metrics or explicitly labeled independent results.
- Proportional hazards test in the original table is retained; no new Schoenfeld test was computed.
