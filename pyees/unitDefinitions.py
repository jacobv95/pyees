from fractions import Fraction

import numpy as np


class _unitConversion():
    def __init__(self, scale, offset=0) -> None:
        self.scale, self.offset = scale, offset

    @staticmethod
    def staticMul(selfScale, selfOffset, otherScale, otherOffset=0):
        scale = selfScale * otherScale
        offset = selfScale * otherOffset + selfOffset
        return scale, offset

    @staticmethod
    def staticPow(scale, offset, pow, num = None, den = None):
        if pow == 1:
            return scale, offset
        
        if num is None and den is None:
            frac = Fraction(pow).limit_denominator()
            num, den = frac._numerator, frac._denominator
        
        if num != 1:
            offset = offset * sum([scale ** (i) for i in range(num)])
            scale = scale ** pow
        
        if den != 1:
            scale, offset = _unitConversion.staticTruediv(1, 0, scale, offset)
            offset = offset * sum([scale ** (i) for i in range(num)])
            scale = scale ** (-pow)
        
        return scale, offset

    @staticmethod
    def staticTruediv(selfScale, selfOffset, otherScale, otherOffset=0):
        return _unitConversion.staticMul(1 / otherScale, - otherOffset / otherScale, selfScale, selfOffset)

    def convert(self, var, useOffset=True):
        value = var.value
        uncert = var.uncert
        
        val = self.scale * value + useOffset * self.offset
        unc = self.scale * uncert
        
        var._value = val
        var._uncert = unc


class _neperConversion():
    def __init__(self):
        self.linearConverter = _unitConversion(1, 0).convert

    def converterToSignal(self, var, useOffset=True):
        self.linearConverter(var, useOffset=useOffset)
        
        scale = 2*np.exp(2*var._value)
        
        var._uncert = scale * var._uncert
        var._uncertSI = scale * var._uncertSI
        var._value = np.exp(2*var._value)
        
        ## scale the uncertSI of the dependencies
        for dependency in var.dependsOn.values():
            dependency[1] *= scale    

    def converterFromSignal(self, var, useOffset=True):

        scale = 1 / (2*var._value)
        
        var._uncert = scale * var._uncert
        var._uncertSI = scale * var._uncertSI
        var._value = 1/2 * np.log(var._value)
        
        ## scale the uncertSI of the dependencies
        for dependency in var.dependsOn.values():
            dependency[1] *= scale 
        
        self.linearConverter(var, useOffset=useOffset)


class _bellConversion():
    def __init__(self):
        self.linearConverter = _unitConversion(1, 0).convert

    def converterToSignal(self, var, useOffset=True):
        self.linearConverter(var, useOffset=useOffset)
        
        scale = 10**var.value * np.log(10)
        
        var._uncert = scale * var._uncert
        var._uncertSI = scale * var._uncertSI
        var._value = 10**var.value
        
        ## scale the uncertSI of the dependencies
        for dependency in var.dependsOn.values():
            dependency[1] *= scale 




    def converterFromSignal(self, var, useOffset=True):

        scale = 1 / (var._value * np.log(10))
        
        var._uncert = scale *  var._uncert
        var._uncertSI = scale * var._uncertSI
        var._value = np.log10(var._value)
        
        ## scale the uncertSI of the dependencies
        for dependency in var.dependsOn.values():
            dependency[1] *= scale 
                
        self.linearConverter(var, useOffset=useOffset)


class _octaveConversion():
    def __init__(self):
        self.linearConverter = _unitConversion(1, 0).convert

    def converterToSignal(self, var, useOffset=True):
        self.linearConverter(var, useOffset=useOffset)
        
        scale = 2**var._value * np.log(2)
        
        var._uncert = scale * var._uncert
        var._uncertSI = scale * var._uncertSI
        var._value = 2**var._value
        
        ## scale the uncertSI of the dependencies
        for dependency in var.dependsOn.values():
            dependency[1] *= scale 

    def converterFromSignal(self, var, useOffset=True):

        scale = 1 / (var._value * np.log(2))
        
        var._uncert = scale * var._uncert
        var._uncertSI = scale * var._uncertSI
        var._value = np.log2(var._value)
        
        ## scale the uncertSI of the dependencies
        for dependency in var.dependsOn.values():
            dependency[1] *= scale 
        
        self.linearConverter(var, useOffset=useOffset)


_baseUnit = {
    '1': (1, 0),
    '': (1, 0),
    '%': (1e-2, 0)
}

_force = {
    'N': (1, 0)
}

_mass = {
    'g': (1 / 1000, 0)
}

_energy = {
    'J': (1, 0),
}

_power = {
    'W': (1, 0)
}

_pressure = {
    'Pa': (1, 0),
    'bar': (1e5, 0)
}

_temperature = {
    'K': (1, 0),
    'C': (1, 273.15),
    'F': (5 / 9, 273.15 - 32 * 5 / 9)
}

_temperatureDifference = {
    'DELTAK': (1, 0),
    'DELTAC': (1, 0),
    'DELTAF': (5 / 9, 0)
}

_time = {
    's': (1, 0),
    'min': (60, 0),
    'h': (60 * 60, 0),
    'yr': (60 * 60 * 24 * 365, 0)
}

_volume = {
    'm3': (1, 0),
    'L': (1 / 1000, 0)
}

_length = {
    'm': (1, 0),
    'Å': (1e-10, 0),
    'ly': (9460730472580800, 0)
}

_angle = {
    'rad': (1, 0),
    'deg': (np.pi / 180, 0)
}

_current = {
    'A': (1, 0)
}

_voltage = {
    'V': (1, 0)
}

_frequency = {
    'Hz': (1, 0)
}

_resistance = {
    'ohm': (1, 0)
}

_kinematicViscosity = {
    'St': (1e-4, 0)
}

_logrithmicUnits = {
    'Np': (1, 0),
    'B': (1, 0),
    'oct': (1, 0),
    'dec': (1, 0)
}

_conductance = {
    'S': (1, 0)
}

# Create a dictionary of all the si base units of each different type of measurement
# the value of this dictionary is the dictionary representation of the si units
_SIBaseUnits = {
    'Force': {('k','g') : 1 , ('','m') : 1, ('','s') : -2},
    'Pressure': {('k','g') : 1 , ('','m') : -1, ('','s') : -2},
    'Time': {('','s') : 1},
    'Temperature': {('','K') : 1},
    'Volume': {('','m') : 3},
    'Length': {('','m') : 1},
    'Energy': {('k','g') : 1 , ('','m') : 2, ('','s') : -2},
    'Power': {('k','g') : 1 , ('','m') : 2, ('','s') : -3},
    'Mass': {('k','g') : 1 },
    'Current': {('','A') : 1},
    'Voltage': {('k','g') : 1 , ('','m') : 2, ('','s') : -3, ('','A') : -1},
    'BaseUnit': {('','1') : 1},
    'Freqeuncy': {('','s') : -1},
    'Angle': {('','1') : 1},
    'Resistance': {('k','g') : 1 , ('','m') : 2, ('','s') : -3, ('','A') : -2},
    'KinematicViscosity': {('','m') : 2, ('','s') : -1},
    'LogarithmicUnit': {('','Np') : 1},
    'TemperatureDifference': {('','DELTAK') :1},
    'Conductance': {('k','g') : 1 , ('','m') : -2, ('','s') : 3, ('','A') : 2}
}

# create a dictionary of all units for each type of measurement.
# the values of this dictionary is itself a dictionary of (string, conversion) pairs
_knownUnitsDict = {
    'Force':                        _force,
    'Pressure':                     _pressure,
    'Time':                         _time,
    'Temperature':                  _temperature,
    'Volume':                       _volume,
    'Length':                       _length,
    'Energy':                      _energy,
    'Power':                       _power,
    'Mass':                         _mass,
    'Current':                      _current,
    'Voltage':                     _voltage,
    'BaseUnit':                     _baseUnit,
    'Freqeuncy':                    _frequency,
    'Angle':                        _angle,
    'Resistance':                   _resistance,
    'KinematicViscosity':           _kinematicViscosity,
    'LogarithmicUnit':              _logrithmicUnits,
    'TemperatureDifference':        _temperatureDifference,
    'Conductance':                  _conductance
}

# create a dictionary of the known prefixes
_knownPrefixes = {
    'T': 10**12,
    'G': 10**9,
    'M': 10**6,
    'k': 10**3,
    'h': 10**2,
    'da': 10**1,
    '': 1,
    'd': 10**-1,
    'c': 10**-2,
    'm': 10**-3,
    'mu': 10**-6,
    'n': 10**-9,
    'p': 10**-12,
    'µ': 10**-6
}

# create a dictionary of all known units
# the keys of this dictionary is the stringrepresenation of the unit
# the values is a list of two elements:
# the first element is the dictionary representation of the corresponding si unit
# the second element is the conversion from the unit to the corresponding si unit
_knownUnits = {}
for key in _SIBaseUnits.keys():
    sibaseunit = _SIBaseUnits[key]
    for kkey, conversion in _knownUnitsDict[key].items():
        if kkey not in _knownUnits:
            _knownUnits[kkey] = [sibaseunit, conversion]
        else:
            raise Warning(
                f'The unit {kkey} is known in more than one unit system')


# determine the known characters within the unit system
_knownCharacters = list(_knownUnits.keys()) + list(_knownPrefixes.keys())
_knownCharacters = ''.join(_knownCharacters)
_knownCharacters += '-/ 0123456789.()'
_knownCharacters = set(_knownCharacters)

# check if all unit and prefix combinations can be distinguished
_unitPrefixCombinations = []
for u in _knownUnits:
    _unitPrefixCombinations += [u]
    if u not in _baseUnit or u == "%":
        for p in _knownPrefixes:
            if p == '':
                continue
            _unitPrefixCombinations.append(p+u)



hyphen = '-'
slash = '/'
integers = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
