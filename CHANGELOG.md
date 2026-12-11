# Changelog

All notable changes to pyfdm are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
Versioning follows [Semantic Versioning](https://semver.org/).

---

## [1.2.3] — 2026

### Fixed

- `fMAIRCA` and `fSPOTIS` ranked alternatives in descending order of their scores, although lower scores are better for both methods, so the best alternative was ranked last.
- `fMOORA` lost the sign of `Sp - Sm`, so an alternative with larger cost than benefit sums got a high score and reversing the criteria types did not change the ranking.
- `fERVD` reversed the ideal and anti-ideal solutions for cost criteria twice, so cost criteria acted as benefit criteria.
- `fMAIRCA` raises `ValueError` for cost criteria combined with vector, SAW or sqrt normalization, which ignore the criteria types.
- `fWSM` and `fWPM` raise `ValueError` for cost criteria without normalization instead of treating them as benefit criteria.
- Documentation of the scores returned by `fWSM`, `fWPM` and `fWASPAS`: higher scores are better.
- `SyntaxWarning` about the invalid escape sequence `\m` when importing `pyfdm.graphs` on Python 3.12+.
- `fAROMAN` follows Čubranić-Dobrodolac et al. (2023): normalization No. 1 is the same for both criteria types, normalization No. 2 divides by the fuzzy norm, `lambda` is the share of the weights of the cost criteria and `A - L` is a fuzzy subtraction. The example of Gottwald et al. (2024) is now reproduced (Tables 8-10 and 13-15).
- `fCOCOSO` no longer halves the final score (Eq. 28 of Ulutaş et al., 2021); the ranking is unchanged.
- `fERVD` decides from the modal values whether a TFN is a gain or a loss, so a TFN that straddles the reference point gives a valid TFN.
- `fRIM` without a reference ideal used the 45th-55th percentiles of the decision matrix and ignored the criteria types. As in pymcdm's RIM, the reference ideal is now the upper bound of the range for benefit criteria and the lower bound for cost criteria; a range derived from the decision matrix is reported with a `UserWarning`.
- `fCOCOSO` raises an error naming an alternative with the worst value on every criterion, for which the fb strategy divides by zero, instead of returning NaN scores.
- `sum_normalization` divided each criterion by the column sums of the criteria in reversed order (c1 by the sums of the last criterion), and for cost criteria it took `1/x` as `(1/l, 1/m, 1/u)`, which is not a TFN. It now computes `(l / sum(u), m / sum(m), u / sum(l))` per criterion and `1/x = (1/u, 1/m, 1/l)`, and reproduces Table 9 of Fu et al. (2021). This changes the scores of `fARAS`.
- `fARAS` with a normalization that takes the criteria types into account (the default `sum_normalization`) still used the largest value as the optimal alternative for cost criteria; it now uses the smallest lower bound for cost criteria (Eq. (3) of Fu et al., 2021).
- `max_normalization` divided each TFN component by its own maximum and did not reorder the complement for cost criteria, so cost criteria gave `(u, m, l)` values. It now divides by the largest upper bound of the criterion and returns `(1 - u/c, 1 - m/c, 1 - l/c)` for cost criteria. This changes the scores of `fCODAS` (the ranking of its test example is unchanged).
- `fCODAS` uses the weighted Euclidean and weighted Hamming distances by default (Eqs. (25) and (27) of Kundakci and Arman, 2023), and its docstring describes it as the triangular form of the fuzzy CODAS of Keshavarz Ghorabaee et al. (2017) given by Kundakci and Arman, whose example (Tables 15-20) it reproduces, and lists the three steps in which it differs from the trapezoidal original. The unweighted distances can still be passed as `distance_1` and `distance_2`.
- `fCOPRAS` divided the TFNs of Eq. (13) component by component, which gave relative significances with `l > u`, and the centre of area subtracted `m - u` instead of adding `m - l`. Eq. (13) now uses TFN arithmetic and Eq. (14) is `(l + m + u) / 3`, which reproduces Tables 8 and 9 of Narang et al. (2021). A zero sum of the weighted cost criteria raises an error naming the alternative instead of returning 0. The defuzzified Q is logged as an intermediate result; the returned score is still Q / max(Q). `fCOPRAS` raises `ValueError` for a normalization that already reverses cost criteria (sum, max, linear, minmax, WASPAS, CoCoSo), since Eq. (13) would reverse them a second time.
- `fEDAS` did not reorder the normalized negative distances after `1 - x` (Eq. (23)), which gave `(u, m, l)` TFNs. The crisp scores do not change. The fuzzy appraisal scores are logged as an intermediate result.
- `fMARCOS` chose the anti-ideal and ideal solutions as whole TFNs by their lower or upper bound, so they could be (1, 1, 3) or (7, 7, 9) instead of (1, 1, 1) and (7, 9, 9); they are now taken componentwise, which reproduces Tables 4-6 of Stanković et al. (2020). Cost criteria were normalized with the anti-ideal instead of the ideal solution (Eq. (22)). An integer decision matrix no longer gives NaN scores.
- `fOCRA` divided the TFNs of Eqs. (19) and (21) component by component. TFN division now reproduces all fuzzy ratings of Table 7 of Ulutaş (2019); the crisp scores do not change.
- `fPIV` uses `sqrt_normalization` by default, which reduces to Eq. (9) of Seraj et al. (2019) for crisp data; `vector_normalization` gave the scores of the paper divided by `sqrt(3)`, with the same ranking.
- `waspas_normalization` returned `(u, m, l)` TFNs for cost criteria; it now reorders `min(l) / x`.
- Documentation of `vector_normalization` and `sqrt_normalization`: both divide by a norm taken over all three TFN components, not component by component.

### Changed

- The tests of `fARAS`, `fAROMAN`, `fCOCOSO`, `fCODAS`, `fCOPRAS`, `fEDAS`, `fERVD`, `fMABAC`, `fMAIRCA`, `fMARCOS`, `fMOORA`, `fOCRA`, `fPIV`, `fRAFSI`, `fRIM`, `fSPOTIS`, `fTOPSIS`, `fVIKOR`, `fWASPAS`, `fWPM`, `fWSM`, `max_normalization` and `sum_normalization` compare the intermediate and final values with the published tables using `np.testing.assert_allclose`, and fix input and reference values that were mistyped from the papers.
- The docstrings and the README list the papers the tests are checked against: Keshavarz Ghorabaee et al. (2017) and Kundakci and Arman (2023) for `fCODAS`, Gottwald et al. (2024) for `fAROMAN`, Yılmaz and Atan (2021) for `fEDAS`, Bozanic et al. (2018) for `fMABAC`, Opricovic (2011) for `fVIKOR` and Rasoanaivo et al. (2024) for `fCOCOSO`. The README references give the DOI of every paper that has one, and the reference columns of the README tables are aligned as in pymcdm.

### Added

- Dominance tests run for every ranking method: an alternative that is the best on every criterion has to be ranked first and one that is the worst on every criterion has to be ranked last, for the criteria types and for the reversed types.

## [1.2.2] — 2026

### Fixed

- **fTOPSIS**: Criterion types (`types`) were ignored when using type-agnostic normalizations (`vector_normalization`, `saw_normalization`, `sqrt_normalization`). Positive and negative ideal solutions are now constructed depending on criterion direction for these normalizations, while type-aware normalizations retain the classical ones/zeros reference points.
- **fCODAS**: Negative solution (NS) was always computed as the column-wise minimum, which produced incorrect rankings for cost criteria under type-agnostic normalizations. NS is now type-dependent when the selected normalization does not invert cost criteria.
- **fMABAC**: Cost criteria were treated as benefit criteria after type-agnostic normalization. Cost columns are now inverted after normalization when needed, so that higher values consistently represent better performance before computing the Border Approximation Area.
- **fARAS**: The ideal alternative row was always built using maximum values, and cost criteria were not handled correctly with type-agnostic normalizations (leading to preference scores > 1 and unchanged rankings). The ideal row is now type-aware, and cost columns are inverted after normalization when required so that the ideal alternative has the highest utility.

## [1.2.1] — 2026

### Fixed

- Inclusion of the `CHANGELOG.md` file in build

## [1.2.0] — 2026

### Added

**Core architecture**

- `BaseFuzzyMethod` abstract base class (`pyfdm.methods.BaseFuzzyMethod`): all 21 MCDA method classes now inherit from it, providing a shared `rank()` implementation, consistent `__repr__`, and a `method_name` property.
- `rank_alternatives()` standalone ranking utility (`pyfdm.utils.rank_alternatives`): computes a ranking from any 1-D score vector with five tie-breaking strategies — `'average'` (default, identical to old `helpers.rank()` behaviour), `'min'`, `'max'`, `'dense'`, `'ordinal'`. Full input validation: raises on NaN, Inf, empty arrays, non-1-D input, non-numeric data. Runs in O(n log n).
- `StepLogger` class (`pyfdm.step_logger.StepLogger`): captures every intermediate matrix and vector computed by an MCDA method or subjective weighting method. Activated by passing a `StepLogger` instance as `logger=` in any method's `__init__`. Supports console tables, JSON, CSV, and Excel output, individually or combined.
- `logger=` keyword argument added to `__init__` on all 21 MCDA method classes. Accepts a `StepLogger` or `None`; raises `TypeError` on any other value.
- `intermediate_results` now are included in both fuzzy MCDA methods and fuzzy subjective weighting methods. Can be used to verify and check partial results from the calculation process.

**Validator improvements**

- `validate_matrix_shape`: now explicitly checks `m >= 2` alternatives and `n >= 1` criteria.
- `validate_tfn`: new check — every TFN `(l, m, u)` must satisfy `l <= m <= u`; NaN and Inf are rejected with descriptive messages.
- `validate_weights`: new check — 1-D weights must be non-negative; 2-D TFN weights must each satisfy `l <= m <= u`.
- `validate_types`: new check — values must be in `{1, −1}`.
- `validate_input`: explicit dimension-mismatch check between matrix, weights, and types.
- `validate_comparison_matrix`: new method for subjective weighting inputs (square `(n, n, 3)` TFN matrices).
- `validate_param_range`: new method to check if given parameter is in the required range.
- `validate_vectors`: new method to check rankings given as parameters for correlation and similarity coefficients.
- several functions for method-specific input data validation: `validate_ervd_input`, `validate_rim_input`, `validate_rafsi_input`, `validate_spotis_input`, `validate_lmaw_input`, `validate_bwm_input`

**New MCDA methods (6)**

- `fAROMAN` — fuzzy Alternative Ranking Order Method Accounting for two-step Normalization.
- `fERVD` — fuzzy Election based on Relative Value Distances. Supports custom reference points.
- `fMARCOS` — fuzzy Measurement of Alternatives and Ranking according to Compromise Solution.
- `fPIV` — fuzzy Proximity Indexed Value.
- `fRAFSI` — Fuzzy Ranking of Alternatives through Functional mapping of criterion Sub-Intervals into a Single Interval.
- `fRIM` — Fuzzy Reference Ideal Method.

**Subjective weighting methods (6)** — `pyfdm.weights.subjective`

- `fAHP` — Fuzzy Analytic Hierarchy Process with optional Consistency Ratio check.
- `fBWM` — Fuzzy Best-Worst Method with iterative gradient-descent solver.
- `fFUCOM` — Fuzzy Full Consistency Method.
- `fLMAW` — Fuzzy Logarithm Methodology of Additive Weights.
- `fRANCOM` — Fuzzy RANking COMparison; accepts tied rankings.
- `fSWARA` — Fuzzy Step-wise Weight Assessment Ratio Analysis.

**Objective weights reorganization** — `pyfdm.weights.objective`

- Existing functions (`equal_weights`, `shannon_entropy_weights`, `standard_deviation_weights`, `variance_weights`) are now also available under `pyfdm.weights.objective`. Direct imports from `pyfdm.weights` continue to work.

**Expert data collection and export** — `pyfdm.expert`

- `ExpertCollector`: collects per-expert integer ratings, validates them against a linguistic scale, and converts to TFN decision matrices.
- `FuzzyExporter`: exports collected data to CSV, JSON, or Excel (requires `openpyxl`).
- Built-in linguistic scales: `SCALE_1_5`, `SCALE_1_7`, `SCALE_1_9`.
- `get_tfn(rating, scale)` helper for single-value conversion.

**Group aggregation** — `pyfdm.group`

- `aggregate(matrices, method=...)`: geometric mean (recommended for fAHP), arithmetic mean, weighted average, OWA.
- Individual functions exported: `geometric_mean`, `arithmetic_mean`, `weighted_average`, `owa`.

**TFN utilities** — `pyfdm.utils`

- `normalize_weights(weights)`: moved here from `pyfdm.helpers`; old location emits `DeprecationWarning`.
- `crisp_to_tfn_weights(weights)`: expands crisp weights to degenerate TFNs `(w, w, w)`.
- `tfn_to_crisp(weights, method)`: defuzzifies TFN weights; supports `'graded_mean'`, `'mean'`, `'mean_area'`, `'centroid'`.
- `defuzzify_matrix(matrix, method)`: defuzzifies a full `(m, n, 3)` TFN matrix to crisp `(m, n)`.

**Packaging**

- `setup.py`: bumped to version `1.2.0`; added `extras_require = {'excel': ['openpyxl'], 'dev': ['pytest', 'openpyxl']}`.
- `docs/conf.py`: version updated to `1.2.0`, copyright year updated.
- `CHANGELOG.md`: this file added.

### Changed

- `helpers.rank()` now delegates to `rank_alternatives(method='average')`. Behaviour is identical for the default `descending=True` case; a three-way tie now correctly returns `2.0` (average of ranks 1, 2, 3) rather than the previously incorrect value from a broken formula.
- `BaseFuzzyMethod.rank()` delegates to `rank_alternatives` directly instead of re-importing from `helpers`, removing a circular-import risk.
- Sphinx `docs/`: all new packages, submodules, and methods have corresponding `.rst` files; `pyfdm.rst` and `pyfdm.methods.rst` updated to include them in the toctree.

### Deprecated

- `pyfdm.helpers.normalize_weights`: use `from pyfdm.utils import normalize_weights` instead. The old import path raises `DeprecationWarning` and will be removed in v1.3.0.

## [1.1.13] — 2024

Last stable release before the v1.2.0 overhaul. Contains 15 MCDA methods (ARAS, COCOSO, CODAS, COPRAS, EDAS, MABAC, MAIRCA, MOORA, OCRA, SPOTIS, TOPSIS, VIKOR, WASPAS, WPM, WSM), 4 objective weighting functions, 4 correlation coefficients, TFN arithmetic, and Sphinx documentation.
