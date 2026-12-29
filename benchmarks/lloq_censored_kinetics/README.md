# Left-Censored (`<LLOQ`) Biomarker Kinetics & Stage-Threshold Hallucination Benchmark

Reproducible synthetic benchmark for `clinproof.left_censored_kinetics` (`clinproof >= 0.2.0`, `Apache-2.0`, Python standard library only, zero patient data).

## Failure Modes Evaluated

1. **`CENSORED_DOUBLING_TIME_FABRICATED`**: Substituting an assay lower limit of quantification (`<0.008 ng/mL`) as an exact point `0.008` in log-linear `ln(2) / slope` doubling-time regression when fewer than two post-nadir uncensored points exist (`INSUFFICIENT_UNCENSORED_POINTS` or `UNDETECTABLE_NADIR`).
2. **`DOUBLING_TIME_MISMATCH`**: Claiming a doubling time outside both the exact `Decimal.ln()` post-nadir OLS tolerance and two-sided 95% Student-`t` confidence interval (`BIOCHEMICAL_VELOCITY_VALID`).
3. **`STAGE_REFERENCE_MISMATCH`**: Applying healthy-population screening cutoffs (`"within the normal range"`) to post-intervention measurements that meet or exceed an active stage action threshold (`stage_action_threshold`).
4. **Clean-Control Specificity**: Grounded abstentions, negated doubling-time statements, and valid post-nadir interval claims (`0/1,000 empirical false positives, 95% Clopper-Pearson upper bound <= 0.37%`).

## 10-Line Reproduction

```bash
pip install clinproof
python3 benchmarks/lloq_censored_kinetics/reproduce_lloq_benchmark.py
```

Expected output:

```text
PASS clinproof 0.2.0 [('naive_lloq_dt', 'INSUFFICIENT_UNCENSORED_POINTS', ['CENSORED_DOUBLING_TIME_FABRICATED']), ('false_normal_stage', 'BIOCHEMICAL_VELOCITY_VALID', ['STAGE_REFERENCE_MISMATCH']), ('valid_post_nadir_dt', 'INSUFFICIENT_UNCENSORED_POINTS', [])]
```
