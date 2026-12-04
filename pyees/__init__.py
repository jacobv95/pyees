# import the necessary modules
from .fit import (
    crateNewFitClass,
    crateNewMultiVariableFitClass,
    createNewFitClass,
    createNewMultiVariableFitClass,
    dummyFit,
    expFit,
    linFit,
    logisticFit,
    multiVariableLinFit,
    polFit,
    powFit,
)
from .prop import prop
from .sheet import fileFromSheets, sheet, sheetsFromFile
from .solve import solve
from .unit import addNewUnit
from .variable import logarithmic, variable

__all__ = [
    "variable", "logarithmic",
    "dummyFit", "polFit", "linFit", "expFit", "powFit", "logisticFit",
    "createNewFitClass", "multiVariableLinFit", "createNewMultiVariableFitClass",
    # deprecated aliases
    "crateNewFitClass", "crateNewMultiVariableFitClass",
    "sheetsFromFile", "fileFromSheets", "sheet",
    "prop", "solve", "addNewUnit",
]

## deprecated snake_case aliases kept for backwards compatibility
_deprecatedNames = {
    'dummy_fit': dummyFit,
    'exp_fit': expFit,
    'pow_fit': powFit,
    'lin_fit': linFit,
    'pol_fit': polFit,
    'logistic_fit': logisticFit,
    'multi_variable_lin_fit': multiVariableLinFit,
}


def __getattr__(name):
    if name in _deprecatedNames:
        import warnings
        new = _deprecatedNames[name]
        warnings.warn(f"{name} is deprecated; use {new.__name__} instead", DeprecationWarning, stacklevel=2)
        return new
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
