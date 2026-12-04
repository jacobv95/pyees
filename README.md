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
The documentation lives in the [project wiki](https://github.com/jacobv95/pyees/wiki):
 - [Variables](https://github.com/jacobv95/pyees/wiki/Variables)
   - [Units](https://github.com/jacobv95/pyees/wiki/Units)
     - [Temperature](https://github.com/jacobv95/pyees/wiki/Temperature)
     - [Add new units](https://github.com/jacobv95/pyees/wiki/Add-new-units)
     - [Logarithmic units](https://github.com/jacobv95/pyees/wiki/Logarithmic-units)
 - [Sheets](https://github.com/jacobv95/pyees/wiki/Sheets)
 - [Single variable fit](https://github.com/jacobv95/pyees/wiki/Single-Variable-Fitting)
   - [Create new fit class](https://github.com/jacobv95/pyees/wiki/Create-New-Single-Variable-Fit-Class)
 - [Multi variable fit](https://github.com/jacobv95/pyees/wiki/Multi-Variable-Fitting)
   - [Create new fit class](https://github.com/jacobv95/pyees/wiki/Create-New-Multi-Variable-Fit)
 - [Prop](https://github.com/jacobv95/pyees/wiki/Prop)
 - [Solving](https://github.com/jacobv95/pyees/wiki/Solving)

Runnable examples are found in the [examples folder](/examples).

## Dependencies
numpy, scipy, odrpack, matplotlib, plotly, pyfluids, python-calamine and openpyxl. All are installed automatically by pip.

## Contributing
Set up a development environment with

```
pip install -e .[test]
```

Run the test suite with ```pytest``` and the linter with ```ruff check .``` from the repository root. Both also run automatically on every pull request.
