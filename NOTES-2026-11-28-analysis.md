
## 2026-11-28 Analysis code finished (before the main analysis)

The analysis code is complete before I run it on the main results. It is
tested and was tried on the pilot results only. It is tagged analysis-plan
before analyse.py touches results/main.

**New tables in analyse.py** (secondary and descriptive, no verdicts, exposé §4.7):
- robustness.csv: SF-QL gap, QL-SF churn, HWF-SF Gini in the robustness cell,
  next to the same contrasts in main n = 40 balanced.
- undersupplied_contrasts.csv and undersupplied_arms.csv: the same contrasts
  and the mean outcomes per arm in the under-supplied cell.
- sensitivity.csv: every arm of main n = 40 balanced (WQS lam 1, 2, 4 and
  HWF alpha 1/2, 1, 2) compared with SF on gap, churn, Gini, total burden and
  binding rate.
- binding_rates.csv: mean binding rate per cell, size, profile and arm.
- acceptance_summary.csv and lambda0_distribution.csv: acceptance per size
  class, and the Lambda*_0 distribution of the under-supplied class.
- fallback.csv: how often P1, P2 and P3 events needed the fallback rule.
- rq2_exploratory.csv: D before restoration, persistence P_1,6 and the share
  of sequences with the lock-in indicator.

How they are computed:
- Intervals use the same bootstrap over base instances as H1-H3 (same seed).
- Everything is averaged within instance first; the instance is the unit.
- Since every sequence is certified, primary and secondary analysis are the
  same; no quality-gap bounds are needed (see 2026-11-28 above).

**Figures (scripts/figures.py).** Five figures, drawn only from the CSV
tables: H1, H2 (with total burden), H3, the step-by-step gap and churn per
arm (main, n = 40), and the sensitivity grid. PDF for the thesis, PNG to look
at. matplotlib is an optional extra ("figures"), so the packages the runs
used are unchanged in uv.lock (only new packages were added).
