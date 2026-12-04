# Changelog

## Unreleased (2.5.0)

### Added
- `pyproject.toml` packaging configuration; the package can now be built and installed from source.
- GitHub Actions CI running the test suite on Linux and Windows for Python 3.10, 3.12 and 3.14, plus a ruff lint job.
- `createNewFitClass` and `createNewMultiVariableFitClass` (correctly spelled names for the fit class factories).

### Deprecated
- `crateNewFitClass` and `crateNewMultiVariableFitClass` are deprecated aliases of `createNewFitClass` and `createNewMultiVariableFitClass`. They emit a `DeprecationWarning` and will be removed in a future release.

### Fixed
- Plotting fits on plotly figures no longer raises `NotImplementedError`. The unit check now works for plotly figures, tracking units per subplot (`row`/`col`) so different subplots may hold different units, while mixing units within one figure or subplot raises a `ValueError`.

### Changed
- `logarithmic.add`, `logarithmic.sub` and `logarithmic.mean` no longer mutate their input variables; they operate on copies.
- Tests moved out of the package into `tests/` and run with pytest; the test data moved to `tests/data/`.
- The profiling scripts moved to `scripts/`.
- `unit.py` and `fit.py` were split into smaller modules (`unitDefinitions.py`, `singleVariableFit.py`, `multiVariableFit.py`). All existing import paths (`pyees.unit`, `pyees.fit`) keep working.
- The documentation examples were updated to the current API (`pyees` / `sheetsFromFile` instead of the pre-release `dataUncert` / `readData` API).

### Removed
- The unused `xlrd` dependency.
- Committed build artifacts (`.pyc` files, profiling output) are no longer tracked.
