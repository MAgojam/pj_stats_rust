# Roadmap

## 1.2.0

Reviewed B1-B7 additions, B8-B9, studentized range, Tukey-Kramer, Games-Howell,
balanced t/ANOVA power planning, raw precision and deterministic parallel streams.
Independent reference fixtures and checksummed binary/Python artifacts.

## Limits and follow-up

- Real macOS browser-download/quarantine JMO sideload remains separate from CI.
- Agree Library source-build integration with jamovi Core Team.
- Historical Mann-Whitney and Spearman keep asymptotic p-values; changing their
  small-sample defaults requires a separate compatibility decision.
- Repeated-measures GLM is not LMM; incomplete repeated measures/time-varying
  covariates and mixed-model inference remain outside its implementation.
- Power planning covers balanced common-SD t and fixed-effects one-way ANOVA,
  not Welch, survival, mixed-model or multiplicity-aware power.
- Rank-effect intervals are asymptotic, not exact distribution-free CIs.
- Extend references for reported discrepancies. No universal 1e-15 tail claim.
