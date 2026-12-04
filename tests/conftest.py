# Use a non-interactive matplotlib backend so tests run headless (e.g. in CI).
import matplotlib

matplotlib.use("Agg")

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def isolatedUnitSystem():
    """addNewUnit mutates the module-level unit tables. Snapshot and restore
    them around every test so tests cannot affect each other."""
    from pyees import unitDefinitions as ud
    from pyees.unit import unit

    knownUnits = {k: list(v) for k, v in ud._knownUnits.items()}
    knownUnitsDict = {k: dict(v) for k, v in ud._knownUnitsDict.items()}
    knownCharacters = set(ud._knownCharacters)
    unitPrefixCombinations = list(ud._unitPrefixCombinations)

    yield

    ud._knownUnits.clear()
    ud._knownUnits.update(knownUnits)
    ud._knownUnitsDict.clear()
    ud._knownUnitsDict.update(knownUnitsDict)
    ud._knownCharacters.clear()
    ud._knownCharacters.update(knownCharacters)
    ud._unitPrefixCombinations[:] = unitPrefixCombinations
    unit._parsedUnits.clear()

