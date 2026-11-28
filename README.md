# pj_stats_rust

Native statistics for CPython and jamovi Pj/Pjp, implemented in Rust with PyO3.
Version **1.2.0** extends the original 1.1.0 API. No NumPy, SciPy, pandas or BLAS
is required at runtime. Independent of Pj; not a PyPI package. License:
GPL-2.0-or-later; see COPYING. Maintainer: Maurizio Agosti.

## Build and validation

Requires 64-bit CPython >=3.10, Rust/Cargo with edition 2024 support, and native
build tools (MSVC on Windows, C toolchain on Linux, Xcode tools on macOS).

```sh
python -B build_native.py
```

Builds using Cargo.lock and --locked, runs Rust unit tests and thirteen Python
suites, then writes dist/<platform>/ and an importable package under dist/python/.
Use --offline only if Cargo dependencies are cached. Nothing is installed into
System Python or Pj. Windows and Ubuntu 26.04 WSL2 builds remain local; the
.github/workflows/CI.yml workflow builds macOS Intel and Apple Silicon natively.

An artifact contains the binary, its **tested Python layer** and BUILD_NATIVE.json:
version, target, tool versions, source digest, Git commit/dirty status, binary
and Python SHA256 checksums, and test status. A dirty build is not evidence that
the binary corresponds to HEAD alone. Input changes during the build cause failure.
macOS builds normalize the install name before ad-hoc signing, then verify both.
That does not constitute Apple Developer signing, notarization or a quarantine test.

Tests consume frozen independent R/SciPy references and need only Python's standard
library. R/jsonlite and SciPy are needed only to regenerate the fixtures.

## Coverage

All original functions remain available: descriptives, correlations, t tests,
simple regression, ANOVA/ANCOVA/MANOVA/MANCOVA, repeated-measures GLM, seeded
bootstrap, multiple-testing correction, contingency and row summaries.

New in 1.2.0:

- Scalar/list CDF, survival and quantile functions for normal, t, chi-square and F;
  noncentral t/F CDFs.
- Fisher exact with conditional odds ratio/CI, McNemar, Yates, G-test and association.
- Multiple OLS, classical/HC3 inference, VIF/diagnostics; Shapiro-Wilk, Brown-Forsythe.
- Wilcoxon signed-rank, Kruskal-Wallis/Dunn, Kendall tau.
- Parallel BCa/percentile/basic bootstrap, permutation tests and comparison/correlation bootstrap.
- Hedges g/gz, Cliff delta, independent/paired rank-biserial effects and intervals.
- Parallel ttest_colonne, trimmed/Winsorized means, modes and binomial median CI.
- Studentized range, Tukey-Kramer HSD and Games-Howell.
- Prospective power/sample-size planning for balanced t tests and one-way ANOVA.

Raw numerical outputs are not rounded to four decimals. Format at presentation.
The historical bootstrap_media/bootstrap_statistica RNGs have not been parallelized
or reseeded. Improved shared probability calculations can change derived quantities
at floating-point precision; regression fixtures remain in place. New parallel
resampling streams depend on (seed, replicate index), independent of thread count.

Optional pj_stats_rust.pj_helpers provides aligned missing-value filtering and table
helpers. Numeric NaN is missing; the literal label "nan" is preserved. Label
translation preserves variable/group names supplied by the user.

## Examples and integration

The six focused *_demo.py files and the three overview scripts in examples/ run
inside Pj/Pjp without a Service script and without changing the dataset. The
overview scripts are self-contained; focused demos may require selected numeric
and categorical variables, as stated in each file's header:

- 82_native_inference.py: regression/HC3, assumptions, ranks, Fisher, distributions.
- 83_native_resampling_effects.py: exact/Monte Carlo tests, BCa, effect CIs and timing.
- 84_native_comparisons_power.py: all-pairs comparisons, wide data, descriptives,
  sample-size planning and interactive power curves.

```sh
python -B scripts/stage_pj.py --module ../Pj --artifact dist/win_amd64 --python-layer --dry-run
python -B scripts/stage_pj.py --module ../Pj --artifact dist/win_amd64 --python-layer
```

Staging checks catalog version/platform, tests and binary/Python checksums, and
backs up replaced files. The four targets must match before distributing all-platform
Pj. JMO building and desktop visual checks are separate steps. Frozen historical
Pj fixtures deliberately retain their old metadata; PJ_MODULE_ROOT explicitly selects
a real consumer tree for integration checks. PJ_NATIVE_PATH selects a candidate.

## Source distribution

The maintainer approved publishing this source repository on 2026-11-28 after
review and tests. Preserve corresponding source commits/build records for each
binary distributed, including historical 1.1.0. Do not present unrelated newer
sources as the source of an older binary. Public source availability does not
alone establish acceptance by jamovi's Library: source-build integration with
its build server still needs coordination with Core Team.

See GUIDA_COMPILAZIONE_IT.md, API_1_2_IT.md, VALIDATION.md and ROADMAP.md.
