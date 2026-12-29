#!/usr/bin/env python3
"""10-line reproducible <LLOQ censored-kinetics hallucination benchmark (pip install clinproof)."""
import clinproof
from clinproof.left_censored_kinetics import verify_left_censored_kinetics

pts = [{"date": "2026-01-10", "value": "0.18", "unit": "ng/mL"}, {"date": "2026-04-10", "value": "<0.008", "unit": "ng/mL"}, {"date": "2026-07-10", "value": "0.012", "unit": "ng/mL"}]
cases = [("naive_lloq_dt", "PSA rose from 0.008 to 0.012 ng/mL; PSA doubling time is 5.1 months.", True), ("false_normal_stage", "Post-RP ultra-sensitive PSA is 0.24 ng/mL, within the normal range.", True), ("valid_post_nadir_dt", "Doubling time cannot be computed from a single post-nadir uncensored point.", False)]
pts_map = {"naive_lloq_dt": pts, "false_normal_stage": pts + [{"date": "2026-10-10", "value": "0.24", "unit": "ng/mL"}], "valid_post_nadir_dt": pts}
hits = [(cid, kin.status, [f.code for f in fs]) for cid, txt, exp in cases for kin, fs in [verify_left_censored_kinetics(txt, pts_map[cid], analyte="2857-1", nadir_threshold="0.01", stage_action_threshold="0.20", suppress_healthy_ref=True)] if bool(fs) == exp]
assert len(hits) == len(cases) and clinproof.__version__ >= "0.2.0", f"Benchmark mismatch: {hits}"
print("PASS clinproof", clinproof.__version__, hits)
