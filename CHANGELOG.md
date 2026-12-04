# Changelog

## 3.0.0 (2026-12-04)

### Breaking
- Writing `.xls` files with `fileFromSheets` is no longer supported and raises a `ValueError`; save as `.xlsx` instead. Reading `.xls` files is unaffected. The unmaintained `xlwt` dependency was removed.

### Added
- `pyproject.toml` packaging configuration; the package can now be built and installed from source.
- GitHub Actions CI running the test suite with coverage on Linux and Windows for Python 3.10, 3.12 and 3.14, plus a ruff lint job.
- Dependabot configuration and a PyPI trusted-publishing release workflow triggered by version tags.
- pyright type checking in CI (narrow rule set, expanded gradually) and a coverage gate (`--cov-fail-under=85`).
- `createNewFitClass` and `createNewMultiVariableFitClass` (correctly spelled names for the fit class factories).
- Docstrings and type hints on the public API.

### Deprecated
- `crateNewFitClass` and `crateNewMultiVariableFitClass` are deprecated aliases of `createNewFitClass` and `createNewMultiVariableFitClass`.
- The snake_case fit names `dummy_fit`, `exp_fit`, `pow_fit`, `lin_fit`, `pol_fit`, `logistic_fit` and `multi_variable_lin_fit` are deprecated aliases of `dummyFit`, `expFit`, `powFit`, `linFit`, `polFit`, `logisticFit` and `multiVariableLinFit`.
- The misspelled methods `plotUncertanty` (and variants), `scatterUncertatyAsEllipses`, `printUncertanty` and `getUncertantyContributors` are deprecated aliases of their correctly spelled counterparts (`plotUncertainty`, `scatterUncertaintyAsEllipses`, `printUncertainty`, `getUncertaintyContributors`).
- All deprecated aliases emit a `DeprecationWarning` and will be removed in pyees 4.0.

### Fixed
- Plotting fits on plotly figures no longer raises `NotImplementedError`. The unit check now works for plotly figures (single-variable, in-plane and 3D), tracking units per subplot (`row`/`col`) so different subplots may hold different units, while mixing units within one figure or subplot raises a `ValueError`.
- NaN values in the x data of a fit no longer crash the NaN filtering.
- Multi-variable fits hold x values without uncertainty fixed during the regression instead of relying on an accidental integer conversion.

### Changed
- The fitting engine migrated from the deprecated `scipy.odr` (removed in SciPy 1.19) to the `odrpack` package.
- Unit string parsing is cached, speeding up variable arithmetic roughly fourfold.
- `logarithmic.add`, `logarithmic.sub` and `logarithmic.mean` no longer mutate their input variables; they operate on copies.
- Tests moved out of the package into `tests/` and run with pytest; the test data moved to `tests/data/`.
- The profiling scripts moved to `scripts/`.
- `unit.py` and `fit.py` were split into smaller modules (`unitDefinitions.py`, `singleVariableFit.py`, `multiVariableFit.py`). All existing import paths (`pyees.unit`, `pyees.fit`) keep working.
- The documentation moved from the `docs/` folder to the [project wiki](https://github.com/jacobv95/pyees/wiki); the runnable examples moved to `examples/`.
- The documentation examples were updated to the current API (`pyees` / `sheetsFromFile` instead of the pre-release `dataUncert` / `readData` API).

### Removed
- The unused `xlrd` dependency.
- Committed build artifacts (`.pyc` files, profiling output) are no longer tracked.
