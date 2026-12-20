# Changelog

## Unreleased

### Bug fixes

- `FAMD.transform()` and `FAMD.row_coordinates()` now code the categorical modalities with the proportions seen in `fit` (new attribute `proportions_`). Before, they used the proportions of the rows passed in, so the coordinates of a row changed with the other rows in the input, and a single row lost its categorical part. Coordinates of the full training table do not change. Rows transformed without the full training table get new coordinates.

## 0.24.0 — 2026-12-01

### New features

- `PCA.plot()` and `FAMD.plot()` now take a `show_row_ellipses` parameter. This draws a shaded ellipse around each group of rows set by `color_rows_by`, sized to cover about 95% of the group's rows. `show_row_group_means` also marks the mean of each group. See [#207](https://github.com/MaxHalford/prince/issues/207).

### Bug fixes

- Passing a zero `column_weight` to `PCA.fit` no longer pollutes `row_coordinates` (and every other output derived from `V`) with `NaN`. The column-weight unscaling in `svd.compute_svd` now guards against zeros, mirroring the existing row-weight guard.

## 0.23.1 — 2026-10-28

### Bug fixes

- `PCA.row_coordinates()` and `transform()` no longer raise `ValueError: output array is read-only` with `copy=False` when the input is read-only (a pandas 3 DataFrame, a Polars DataFrame, or a non-writeable NumPy array) and no rescaling is applied.

## 0.23.0 — 2026-10-24

### Security

- Updated the locked test dependency graph to Pillow 13, which includes fixes for the open Pillow
  security advisories reported by Dependabot. Pillow is pulled in by the geomstats reference tests
  and is not a runtime dependency of Prince.

### Compatibility

- Python 3.10 is no longer supported. Prince now requires Python 3.11 or later because Pillow 13,
  required by the secured test dependency graph, does not support Python 3.10.

## 0.22.2 — 2026-10-23

### API changes

- `PCA.get_feature_names_out()` and `FAMD.get_feature_names_out()` now use scikit-learn's
  standard prefixed component names (`pca0`, `famd0`, and so on). Added in
  [#262](https://github.com/MaxHalford/prince/pull/262).

### Bug fixes

- `PCA.inverse_transform()` now preserves the fitted active column labels, including for
  Narwhals-supported DataFrames and fits with supplementary columns. Fixed in
  [#261](https://github.com/MaxHalford/prince/pull/261).
- PCA now uses scikit-learn's validation path before NumPy conversion while retaining Narwhals
  support across its implemented row methods. Fixed in
  [#262](https://github.com/MaxHalford/prince/pull/262).

## 0.22.1 — 2026-10-22

### API changes

- Removed the unimplemented `MFA.column_coordinates(X)` method. Fitted MFA column coordinates
  remain available through the `column_coordinates_` attribute. Closes
  [#241](https://github.com/MaxHalford/prince/issues/241).

## 0.22.0 — 2026-10-22

### New features

- PCA accepts pandas DataFrames, Polars DataFrames, and NumPy arrays through Narwhals. Existing
  calls still return pandas DataFrames by default; use `set_output(transform="polars")` for Polars
  results.

### Bug fixes

- CA and MCA row cosine similarities now keep input row order and support duplicate labels.
  Column outputs support duplicate labels when fitted rows keep their original order. Ambiguous
  row alignments now raise an error.
- PCA and MFA row standard coordinates now divide principal coordinates by the square roots of the eigenvalues, giving unit variance along nonzero components.
- PCA can be fitted again with a different number of observations. Row contributions now use the current input index instead of the previous fit index.
- **PCA, FAMD, and MFA: `fit_transform` ignored fit parameters**. `fit_transform(X, **fit_params)` called `fit(X)` without them, so `sample_weight`, `column_weight`, and `supplementary_columns` were silently dropped and `MFA.fit_transform(X, groups=...)` raised `ValueError`. They are now passed on to `fit`. Fixes [#252](https://github.com/MaxHalford/prince/pull/252).
- **MCA: Greenacre-corrected `percentage_of_variance_` depended on `n_components`**. The adjusted total inertia summed the squares of the computed eigenvalues only, instead of all the principal inertias, so the percentages were wrong (even above 100% or negative) whenever `n_components` was smaller than the number of dimensions. The sum now covers all the principal inertias. Fixes [#253](https://github.com/MaxHalford/prince/pull/253).

## 0.21.0 — 2026-09-17

### Bug fixes

- **PCA, MCA, and FAMD: `get_feature_names_out()` raised `AttributeError` after fitting**. It now returns one name per retained component, matching the width of `transform()` even when the requested component count is capped by the data rank. Fixes [#246](https://github.com/MaxHalford/prince/pull/246).

### New features

- **FAMD: explicit `categorical_columns` constructor argument and `supplementary_columns=` in `fit`**. Supplementary columns are projected onto the factor space without influencing its axes. The default still detects categorical columns by dtype. Added in [#223](https://github.com/MaxHalford/prince/pull/223).
- **FAMD: genuine coordinates for numerical columns and categorical modalities**. `column_coordinates_` now holds one PCA coordinate row per preprocessed column, and `column_contributions_` uses squared coordinates divided by eigenvalues. The original variable-level r²/η² view is available as `variable_coordinates_`, with `variable_contributions_` for its contributions. Resolves the ambiguity in [#215](https://github.com/MaxHalford/prince/issues/215) via [#223](https://github.com/MaxHalford/prince/pull/223).

## 0.20.2 — 2026-08-31

### Bug fixes

- **GPA: `transform` ignored `scale=False`**. `fit(X).transform(X)` now uses the same unscaled Procrustes alignment as `fit_transform(X)`, preserving relative shape size when scaling is disabled. Fixes [#248](https://github.com/MaxHalford/prince/pull/248).

## 0.20.1 — 2026-06-30

### Bug fixes

- **MFA: messy column-output labels with categorical groups and MultiIndex columns**. The index of `column_coordinates_` (and the derived `column_correlations`, `column_contributions_`, `column_cosine_similarities_`) is now a clean 2-level `(group, variable)` `MultiIndex`, consistent with the partial outputs. Categorical indicator labels read `("treatment", "arm__control")` instead of the stringified `"('treatment', 'arm')__control"` tuple prefix that `pandas.get_dummies` produced. Fixes [#242](https://github.com/MaxHalford/prince/issues/242).
- **MFA: `column_coordinates(X)` raised `AttributeError`**. The method delegated to a non-existent `PCA.column_coordinates`. It now raises an explicit `NotImplementedError`. It will be implemented for the next major release.

## 0.20.0 — 2026-06-29

### Bug fixes

- **MCA: incorrect Greenacre correction with subset MCA**. When `one_hot_columns_to_drop` was set, the closed-form Benzécri/Greenacre formula was still applied, but it assumes uniform row sums in the indicator matrix — which subsetting violates. The corrected path uses Greenacre's subset-MCA adjustment (CA in Practice, ch. 21), ported from R's `ca::mjca(lambda='adjusted', subsetcat=...)`. The non-subset path is unchanged. Fixes [#206](https://github.com/MaxHalford/prince/issues/206).
- **PCA: supplementary column coordinates were missing a factor of √n**. Coordinates exceeded [-1, 1] instead of being correlations with the principal components. The standardization of `X_sup` and `_column_dist` also ignored `sample_weight`, making them inconsistent with the active-variable treatment. The fix now matches FactoMineR's `pca$quanti.sup$coord` and propagates to MFA supplementary groups.
- **SVD: `random_state` was ignored with `engine='fbpca'`**. Output was deterministic regardless of the user-supplied seed. The seed is now passed through to fbpca, and the fbpca path no longer mutates the global numpy RNG state.

### New features

- **MFA: categorical groups**. Categorical groups are now fitted with MCA (indicator columns centered and divided by √(p_j·(1-p_j)), with column weight (1-p_j)/(λ₁·Q)). This allows numeric and categorical groups to be mixed in a single MFA. Adds `prince.datasets.load_poison()`. Closes [#231](https://github.com/MaxHalford/prince/issues/231).
- **MCA: faster `fit`**. The indicator matrix is now built directly as a scipy CSC sparse matrix (factorize columns, build COO from offsets) instead of going through a dense intermediate, with a single densification at the end. Materially faster on wide categorical datasets.
- **`prince.__version__`**. The package version is now exposed as `prince.__version__`.

## 0.19.0 — 2026-05-05

### Bug fixes

- **MFA: `column_cosine_similarities_` was not callable**. Calling `mfa.column_cosine_similarities_(X)` raised `TypeError: 'DataFrame' object is not callable` because a method override was trying to call the parent class's `@property`. The override was removed — the inherited property works correctly. Reported in [#218](https://github.com/MaxHalford/prince/issues/218).
- **MFA: `partial_row_coordinates` broken with supplementary groups**. The method crashed with a shape mismatch when supplementary groups were specified, because column weights and the data matrix had incompatible dimensions.
- **MFA: `partial_row_coordinates` used wrong scaling with supplementary rows**. The method recomputed mean/std from the input data (including supplementary rows) instead of using the fitted scaler parameters, producing incorrect results.

### New features

- **MFA: group-level results**. Added `group_coordinates_`, `group_contributions_`, and `group_cosine_similarities_` properties. These summarize how each group of variables relates to the global MFA components, corresponding to FactoMineR's `result$group$coord`, `result$group$contrib`, and `result$group$cos2`. Requested in [#217](https://github.com/MaxHalford/prince/issues/217).
- **MFA: partial axes results**. Added `partial_correlations_` and `partial_contributions_` properties. These describe how each group's own PCA axes relate to the global MFA axes, corresponding to FactoMineR's `result$partial.axes$cor` and `result$partial.axes$contrib`. Requested in [#217](https://github.com/MaxHalford/prince/issues/217).
- **MFA: partial axes correlation plot**. Added `plot_partial` method. Produces a correlation circle showing how each group's PCA axes project onto the global MFA plane, corresponding to FactoMineR's `plot.MFA(res, choix="axes")`.

## 0.18.0 — 2026-05-04

### Bug fixes

- **FAMD: fix categorical variable normalization**. The proportions used to normalize one-hot encoded columns were computed as `n_k / (n * num_cat_vars) * 2` instead of `n_k / n`. This only produced correct results when the dataset had exactly 2 categorical variables. Reported in [#215](https://github.com/MaxHalford/prince/issues/215).

### New features

- **FAMD: `column_correlations` property**. Returns the signed Pearson correlations between standardized quantitative variables and principal components (corresponding to FactoMineR's `quanti.var$coord`). These are the values plotted in a correlation circle. For qualitative variables, η² values are returned (same as `column_coordinates_`).
