# pj_stats_rust

Private, independent development project for the pj_stats_rust 1.1.0 native
statistics library. Python is the calling interface; numerical algorithms run
in Rust through PyO3. The project is unfinished and will evolve independently
of Pj. It is not published to PyPI.

## Build policy

Windows x64 and Ubuntu 26.04 WSL2 builds/tests remain local on the maintainer's
PC. GitHub Actions builds macOS Intel and Apple Silicon on their native runners
in this private repository. The workflow uploads only compiled binaries and
provenance reports. It does not publish packages, source archives or releases.

Requires 64-bit CPython >=3.10, Rust/Cargo with edition 2024 support, and native
build tools (MSVC on Windows; C toolchain on Linux; Xcode tools on macOS).
Cargo.lock is committed; builds use --locked. Python numerical tests require
only the standard library. Base R/jsonlite is needed only to regenerate the
independent reference fixtures, not to use or compile the library.

```sh
python -B build_native.py
```

The command builds the current platform, runs both numerical suites, and places
validated binaries/reports in dist/<platform>/. An importable package is also
prepared in dist/python/. It does not install into System Python, Pj or a JMO.
Use --offline only when all locked Cargo dependencies are already cached.

## Pj integration

Pj is a consumer, not the parent of this repository. Frozen integration fixtures
from Pj 1.6.1 are included under tests/fixtures/pj so a clone can test itself
without accessing or downloading Pj. PJ_MODULE_ROOT can explicitly select a
real Pj tree for integration tests. PJ_NATIVE_PATH selects a candidate package.
The Pj loader is retained under python/pj_stats_rust.

```sh
python -B scripts/stage_pj.py --module ../Pj --artifact dist/win_amd64 --dry-run
python -B scripts/stage_pj.py --module ../Pj --artifact dist/win_amd64
```

The explicit staging step checks test status, SHA256, platform and Pj catalog
version. It backs up the previous binary locally. Rebuilding and testing the
Pj JMO is a separate operation. Foreign binaries, caches, the virtualenv and
Rust sources must never be included in a Pj JMO. Pj's existing published
binaries are not replaced merely by moving this project.

The previous encrypted temporary source-transfer method through the public Pj
repository is historical. The normal Apple build path now uses this private
repository's own CI; no cross-repository secret or source transport is needed.

## Scope and validation

Classical descriptives, correlations, hypothesis tests, linear regression,
ANOVA/ANCOVA/MANOVA/MANCOVA, bootstrap, multiple testing and contingency/batch
helpers are available. Repeated-measures GLM supports one within-subject
factor, optional groups and time-invariant covariates, GG/HF corrections and
joint multivariate tests. Reference fixtures include 24 independent repeated-
measures designs generated in base R. Mixed models and time-varying covariates
are not implemented; see ROADMAP.md.

Exported functions:

- `descrittive_complete`
- `quantili`
- `frequenze`
- `correlazione_pearson`
- `correlazione_spearman`
- `matrice_correlazione`
- `ttest_campione_singolo`
- `ttest_indipendente`
- `ttest_appaiato`
- `mann_whitney_u`
- `regressione_lineare`
- `anova_robusta`
- `ancova_robusta`
- `manova_robusta`
- `mancova_robusta`
- `bootstrap_media`
- `calcola_media`
- `calcola_somma`
- `correggi_p`
- `contingenza`
- `statistiche_righe`
- `bootstrap_statistica`
- `rm_anova`
- `rm_ancova`
- `rm_manova`
- `rm_mancova`

See [the Italian operational guide](GUIDA_OPERATIVA_IT.md). Statistical usage
and examples remain documented in the Pj library manuals. Algorithm changes
must be validated against independent references before staging a new binary.

License: GPL-2.0-or-later; see COPYING. Maintainer: Maurizio Agosti.
