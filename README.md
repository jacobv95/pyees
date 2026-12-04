# pyees

[![Test](https://github.com/jacobv95/pyees/actions/workflows/test.yml/badge.svg)](https://github.com/jacobv95/pyees/actions/workflows/test.yml)
[![PyPI version](https://img.shields.io/pypi/v/pyees)](https://pypi.org/project/pyees/)

EES is a nice program with a lot of uses. However, the syntax is poor and it can be quite cumbersome to import and export data and figures. Therefore pyees was created.

pyees is a pure Python package and requires Python 3.10 or newer.

# How to install
Just run ```pip install pyees```

To install from source, clone this repository and run ```pip install .``` from the repository root.

## Quick start

```python
from pyees import variable

c = variable(4.182, 'J/kg-K', uncert=0.13)
rho = variable(1000, 'kg/m3', uncert=0.01)
v_dot = variable(300, 'L/min', uncert=3)
dT = variable(20, 'K', uncert=1.5)

q = c * rho * v_dot * dT
q.convert('kW')
print(q)  # 0.42 +/- 0.03 [kW]
```

## Scope of this package
The scope of this package is to
 - Easily calculate uncertainty propagation
 - Read data with uncertainty from an .xls or .xlsx file
 - Print measurements with the correct number of significant digits based on the uncertainty
 - Plot data with errorbars
 - Perform regression where the regression constants are affected by the uncertainty of the data
 - solve n equations with n variables
 - look up material properties

## Documentation
The documentation is split to parts:
 - [Variables](/docs/Variables/Variables.md)
   - [Units](/docs/Units/Units.md)
     - [Temperature](/docs/Units/Temperature.md)
     - [Add new unit](/docs/Units/Add%20new%20units.md)
     - [Logarithmic units](/docs/Units/Logarithmic%20units.md)
 - [Sheets](/docs/Sheets/Sheet.md)
 - [Single variable fit](/docs/Fitting/Single%20Variable%20Fitting.md)
   - [Create new fit class](/docs/Fitting/Create%20New%20Single%20Variable%20Fit%20Class.md)
 - [Multi variable fit](/docs/Fitting/Multi%20Variable%20Fitting.md)
   - [Create new fit class](/docs/Fitting/Create%20New%20Multi%20Variable%20Fit.md)
 - [Prop](/docs/Prop/Prop.md)
 - [Solving](/docs/Solving/Solving.md)

## Dependencies
numpy, scipy, odrpack, matplotlib, plotly, pyfluids, python-calamine and openpyxl. All are installed automatically by pip.

## Contributing
Set up a development environment with

```
pip install -e .[test]
```

Run the test suite with ```pytest``` and the linter with ```ruff check .``` from the repository root. Both also run automatically on every pull request.
