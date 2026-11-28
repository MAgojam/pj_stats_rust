# Validation and scope — 1.2.0

## Independent numerical evidence

- reference_audit.R/.json: base R 4.6.0, 252 noncentral-t and 420 noncentral-F cases,
  large-margin Fisher, noncentral-t Hedges CIs, Shapiro and OLS/HC3/leverage.
- reference_extensions.R/.json: range distribution, all-pairs comparisons, 48 t
  power cases, ANOVA power, wide-data t tests, robust descriptives/median CIs.
- reference_range_scipy.py/.json: SciPy 1.18.1, 129 independent range CDF cases,
  including df=1. Original R ptukey values are retained separately: some low-df
  or large-k cases have approximation errors. The k=2 exact identity is
  P(Q<=q)=P(abs(t_df)<=q/sqrt(2)). R qtukey documents four-decimal quantile accuracy.
- Existing 24 repeated-measures base R designs; exact permutations independently
  enumerated with Python itertools; fixed-seed thread-count equivalence.

Frozen references require no statistical Python package at test/runtime. Their
regeneration requires R/jsonlite or SciPy. Tests establish their stated cases and
tolerances, not universal 1e-15 accuracy or clinical validity.

## Defects corrected in the incoming update

- Effects/noncentral/resampling Rust files were not declared/exported, so did
  not compile or execute in the original test run.
- Fisher log-Gamma subtraction lost accuracy for huge margins and short support;
  adjacent-probability ratios remove the cancellation.
- Kendall products of differences underflowed; direct order comparisons preserve
  invariance under positive scaling.
- NaN values became category labels or affected numeric-column quotas; explicit
  missing handling now preserves alignment and literal string labels.
- Translation could change user variable/group labels; only known presentation
  fields are translated now.
- Rust unit tests were absent from the build runner. They exposed an ambiguous
  test literal, cancellation in a chi-square test reference, and cancellation
  at lnGamma(1/2). Exact constants are used for common shapes.
- macOS CI with CPython 3.13 exposed cancellation in NormalDist.cdf used by a
  test oracle (returning zero at -30). The reference now uses erfc; numerical
  tolerances are unchanged. The native nonzero tail was not the defect.
- Build provenance now covers nested fixtures/examples, rejects input mutation,
  avoids attributing nested snapshots to ancestor Git repositories, and hashes
  the tested Python layer delivered with the binary.
- File ordering in source digests uses explicit POSIX names, independent of
  Windows case-insensitive Path ordering. Tested Python layers use LF on all
  platforms, so their checksums can be compared directly across artifacts.

## Compatibility and statistical limits

Historical bootstrap generators are unchanged. Raw results are full f64 values;
no general four-decimal rounding was reproduced. Historical Mann-Whitney remains
tie/continuity-corrected asymptotic, Spearman asymptotic on midranks. Neither gets
a silent new exact-test default. New permutation routines have explicit limits.

Shapiro-Wilk: n=3..5000. Levene defaults to median Brown-Forsythe. Hedges CIs use
noncentral t; Cliff/rank-biserial CIs are asymptotic. Tukey-Kramer assumes common
within-group variance; Games-Howell requires positive variance in every group.
Post-hoc support: 2..100 groups. Range API: df>=1, including positive infinity.

Median CI is equal-tailed binomial order statistics. For small n, no bounded CI
may attain requested coverage: None boundaries, ci_bounded=False, rank=0 and
coverage=1 describe the unbounded interval, rather than a lower-coverage substitute.
Modes report all tied maxima; an all-unique sample has no singled-out mode.

Wide-data t tests omit missing values per column, retain invalid-column error
rows and adjust p over valid columns only. Their CIs are unadjusted. No paired
or Welch-power claim: power routines cover balanced common-SD t and fixed-effects
one-way ANOVA. Sample-size search checks the previous integer and caps n at 10^7.

## Platform scope

BUILD_NATIVE.json and CI logs record real per-target outcomes. Windows tests do
not establish macOS behavior. Install-name/ad-hoc verification is not a browser
quarantine test; real macOS desktop sideload remains a separate outstanding check.

References: https://stat.ethz.ch/R-manual/R-devel/library/stats/html/Tukey.html
https://stat.ethz.ch/R-manual/R-devel/library/stats/html/power.t.test.html
https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.studentized_range.html
