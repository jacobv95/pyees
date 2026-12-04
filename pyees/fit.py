# Aggregator module kept so that `from pyees.fit import ...` keeps working
# after the fitting code was split into singleVariableFit and multiVariableFit.
from .variable import variable, arrayVariable, scalarVariable  # noqa: F401
from .singleVariableFit import (  # noqa: F401
    splitPlotlyKeywordArguments,
    _fit,
    dummy_fit,
    exp_fit,
    pow_fit,
    lin_fit,
    pol_fit,
    logistic_fit,
    createNewFitClass,
    crateNewFitClass,
)
from .multiVariableFit import (  # noqa: F401
    _multi_variable_fit,
    multi_variable_lin_fit,
    createNewMultiVariableFitClass,
    crateNewMultiVariableFitClass,
)
