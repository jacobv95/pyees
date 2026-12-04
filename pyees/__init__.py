# import the necessary modules
from .variable import variable, logarithmic
from .fit import dummy_fit, pol_fit, lin_fit, exp_fit, pow_fit, logistic_fit, createNewFitClass, crateNewFitClass, multi_variable_lin_fit, createNewMultiVariableFitClass, crateNewMultiVariableFitClass
from .sheet import sheetsFromFile, fileFromSheets, sheet
from .prop import prop
from .solve import solve
from .unit import addNewUnit

__all__ = [
    "variable", "logarithmic",
    "dummy_fit", "pol_fit", "lin_fit", "exp_fit", "pow_fit", "logistic_fit",
    "createNewFitClass", "multi_variable_lin_fit", "createNewMultiVariableFitClass",
    # deprecated aliases
    "crateNewFitClass", "crateNewMultiVariableFitClass",
    "sheetsFromFile", "fileFromSheets", "sheet",
    "prop", "solve", "addNewUnit",
]
