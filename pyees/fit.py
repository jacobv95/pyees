# Aggregator module kept so that `from pyees.fit import ...` keeps working
# after the fitting code was split into singleVariableFit and multiVariableFit.
from .variable import variable, arrayVariable, scalarVariable  # noqa: F401
from .singleVariableFit import (  # noqa: F401
    splitPlotlyKeywordArguments,
    _fit,
    dummyFit,
    expFit,
    powFit,
    linFit,
    polFit,
    logisticFit,
    createNewFitClass,
    crateNewFitClass,
)
from .multiVariableFit import (  # noqa: F401
    _multi_variable_fit,
    multiVariableLinFit,
    createNewMultiVariableFitClass,
    crateNewMultiVariableFitClass,
)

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
