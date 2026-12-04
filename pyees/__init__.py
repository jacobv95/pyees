# import the necessary modules
from .variable import variable, logarithmic
from .fit import dummy_fit, pol_fit, lin_fit, exp_fit, pow_fit, logistic_fit, crateNewFitClass, multi_variable_lin_fit, crateNewMultiVariableFitClass
from .sheet import sheetsFromFile, fileFromSheets, sheet
from .prop import prop
from .solve import solve
from .unit import addNewUnit

__all__ = [
    "variable", "logarithmic",
    "dummy_fit", "pol_fit", "lin_fit", "exp_fit", "pow_fit", "logistic_fit",
    "crateNewFitClass", "multi_variable_lin_fit", "crateNewMultiVariableFitClass",
    "sheetsFromFile", "fileFromSheets", "sheet",
    "prop", "solve", "addNewUnit",
]
