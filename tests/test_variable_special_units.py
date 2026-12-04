import unittest

import numpy as np

from pyees.variable import logarithmic, variable


class test(unittest.TestCase):

    def testAverageBel(self):
        a = variable([66.62, 68.91, 65.22, 63.86, 60.74, 63.36],
                     'dB', [1, 2, 3, 4, 5, 6])
        b = logarithmic.mean(a)
        self.assertAlmostEqual(b.value, 65.53976386561031)
        self.assertEqual(b.unit, 'dB')
        val = 10**(66.62/10) + 10**(68.91/10) + 10 ** (65.22/10) + \
            10**(63.86/10) + 10**(60.74/10) + 10**(63.36/10)
        grads = [
            (10**(66.62/10)) / val,
            (10**(68.91/10)) / val,
            (10**(65.22/10)) / val,
            (10**(63.86/10)) / val,
            (10**(60.74/10)) / val,
            (10**(63.36/10)) / val
        ]

        bUncert = 0
        for i in range(len(grads)):
            bUncert += (grads[i] * a.uncert[i])**2
        bUncert = np.sqrt(bUncert)

        self.assertAlmostEqual(b.uncert, bUncert)

    def testAddBel(self):
        a = variable(11, 'dB', 0.1)
        b = variable(19, 'dB', 1.2)
        c = logarithmic.add(a, b)
        self.assertEqual(
            c.value, 19.638920341433795986775635083534144311728776386508569289294)
        self.assertEqual(c.unit, 'dB')
        gradA = (10**(11/10)) / (10**(19/10) + 10**(11/10))
        gradB = (10**(19/10)) / (10**(19/10) + 10**(11/10))
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

        a = variable(11, 'B', 0.1)
        b = variable(19, 'B', 1.2)
        c = logarithmic.add(a, b)
        self.assertEqual(
            c.value, 19.000000004342944797317794326113524021957351355250018803653068412)
        self.assertEqual(c.unit, 'B')
        gradA = (10**(11)) / (10**(19) + 10**(11))
        gradB = (10**(19)) / (10**(19) + 10**(11))
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

        a = variable(1.1, 'B', 0.1)
        b = variable(19, 'dB', 1.2)
        c = logarithmic.add(a, b)
        self.assertAlmostEqual(
            c.value, 1.9638920341433795986775635083534144311728776386508569289294)
        self.assertEqual(c.unit, 'B')
        gradA = 10**1.1 / (10**(19/10) + 10**1.1)
        gradB = 10**(19/10-1) / (10**(19/10) + 10**1.1)
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

    def testLogarithmicDoesNotMutateInputs(self):
        a = variable(1.1, 'B', 0.1)
        b = variable(19, 'dB', 1.2)
        logarithmic.add(a, b)
        self.assertEqual(a.unit, 'B')
        self.assertEqual(a.value, 1.1)
        self.assertEqual(a.uncert, 0.1)
        self.assertEqual(b.unit, 'dB')
        self.assertEqual(b.value, 19)
        self.assertEqual(b.uncert, 1.2)

        logarithmic.sub(b, a)
        self.assertEqual(a.unit, 'B')
        self.assertEqual(a.value, 1.1)
        self.assertEqual(b.unit, 'dB')
        self.assertEqual(b.value, 19)

        d = variable([11, 19], 'dB', [0.1, 1.2])
        logarithmic.mean(d)
        self.assertEqual(d.unit, 'dB')
        np.testing.assert_array_equal(d.value, [11, 19])

    def testSubtractBel(self):
        a = variable(11, 'dB', 0.1)
        b = variable(19, 'dB', 1.2)
        c = logarithmic.sub(b, a)
        self.assertEqual(
            c.value, 18.250596325673850704123951198937009709734608031896818185442)
        self.assertEqual(c.unit, 'dB')
        gradA = -(10**(11/10)) / (10**(19/10) - 10**(11/10))
        gradB = (10**(19/10)) / (10**(19/10) - 10**(11/10))
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

        a = variable(11, 'B', 0.1)
        b = variable(19, 'B', 1.2)
        c = logarithmic.sub(b, a)
        self.assertEqual(
            c.value, 18.99999999565705515925275748356129104145734723683018994643533534)
        self.assertEqual(c.unit, 'B')
        gradA = -(10**(11)) / (10**(19) - 10**(11))
        gradB = (10**(19)) / (10**(19) - 10**(11))
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

        a = variable(1.1, 'B', 0.1)
        b = variable(19, 'dB', 1.2)
        c = logarithmic.sub(b, a)
        self.assertAlmostEqual(
            c.value, 1.8250596325673850704123951198937009709734608031896818185442)
        self.assertEqual(c.unit, 'B')
        gradA = -10**(1.1+1) / (10**(19/10) - 10**1.1) / 10
        gradB = 10**(19/10) / (10**(19/10) - 10**1.1) / 10
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

    def testAddNeper(self):
        a = variable(1.1, 'Np', 1.2)
        b = variable(1.9, 'Np', 0.1)
        c = logarithmic.add(a, b)
        gradA = np.exp(2*1.1) / (np.exp(2*1.1) + np.exp(2*1.9))
        gradB = np.exp(2*1.9) / (np.exp(2*1.1) + np.exp(2*1.9))
        self.assertAlmostEqual(c.value, 1.9919503704442)
        self.assertEqual(c.unit, 'Np')
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * 1.2)**2 + (gradB * 0.1)**2))

        a = variable(11, 'dNp', 0.1)
        b = variable(19, 'dNp', 1.2)
        c = logarithmic.add(a, b)
        self.assertEqual(
            c.value, 19.919503704441694148537476059644226712824512622876065)
        self.assertEqual(c.unit, 'dNp')
        gradA = np.exp(11/5) / ((np.exp(11/5) + np.exp(19/5)))
        gradB = np.exp(19/5) / ((np.exp(11/5) + np.exp(19/5)))
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

        a = variable(1.1, 'B', 0.2)
        b = variable(1.9, 'Np', 0.1)
        c = logarithmic.add(a, b)
        self.assertAlmostEqual(
            c.value, 2.0240668721868840255988083259625703882692927909254311205261)
        self.assertEqual(c.unit, 'Np')
        gradA = 2**(1.1-1) * 5 ** 1.1 * np.log(10) / \
            (10 ** 1.1 + np.exp(2*1.9))
        gradB = np.exp(2*1.9) / (10 ** 1.1 + np.exp(2*1.9))
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

    def testSubtractNeper(self):
        a = variable(1.1, 'Np', 1.2)
        b = variable(1.9, 'Np', 0.1)
        c = logarithmic.sub(b, a)
        gradA = -np.exp(2*1.1) / (-np.exp(2*1.1) + np.exp(2*1.9))
        gradB = np.exp(2*1.9) / (-np.exp(2*1.1) + np.exp(2*1.9))
        self.assertAlmostEqual(
            c.value, 1.7872414933794011376350282497774605052189199203232206053472)
        self.assertEqual(c.unit, 'Np')
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * 1.2)**2 + (gradB * 0.1)**2))

        a = variable(11, 'dNp', 0.1)
        b = variable(19, 'dNp', 1.2)
        c = logarithmic.sub(b, a)
        self.assertEqual(
            c.value, 17.872414933794011376350282497774605052189199203232206053472)
        self.assertEqual(c.unit, 'dNp')
        gradA = -np.exp(11/5) / ((-np.exp(11/5) + np.exp(19/5)))
        gradB = np.exp(19/5) / ((-np.exp(11/5) + np.exp(19/5)))
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

        a = variable(1.1, 'B', 0.2)
        b = variable(1.9, 'Np', 0.1)
        c = logarithmic.sub(b, a)
        self.assertAlmostEqual(
            c.value, 1.7346138119351200779277098049685724168821500468817797823749)
        self.assertEqual(c.unit, 'Np')
        gradA = - (2**(1.1-1) * 5**1.1 * np.log(10)) / \
            (np.exp(2 * 1.9) - 10**1.1)
        gradB = np.exp(2*1.9) / (-10**1.1 + np.exp(2*1.9))
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

    def testAddOctave(self):
        a = variable(11, 'oct', 0.1)
        b = variable(19, 'oct', 1.2)
        c = logarithmic.add(a, b)
        self.assertEqual(
            c.value, 19.005624549193878106919859102674066601721109681538352035907295778)
        self.assertEqual(c.unit, 'oct')
        gradA = (2**(11)) / (2**(19) + 2**(11))
        gradB = (2**(19)) / (2**(19) + 2**(11))
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

        a = variable(11, 'doct', 0.1)
        b = variable(19, 'doct', 1.2)
        c = logarithmic.add(a, b)
        self.assertEqual(
            c.value, 25.547555540454389776996741016863742223173494327085729223977)
        self.assertEqual(c.unit, 'doct')
        gradA = (2**(11/10)) / (2**(19/10) + 2**(11/10))
        gradB = (2**(19/10)) / (2**(19/10) + 2**(11/10))
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

        a = variable(1.1, 'oct', 0.1)
        b = variable(19, 'doct', 1.2)
        c = logarithmic.add(a, b)
        self.assertAlmostEqual(
            c.value, 2.5547555540454389776996741016863742223173494327085729223977)
        self.assertEqual(c.unit, 'oct')
        gradA = 2**1.1 / (2**(19/10) + 2**1.1)
        gradB = 1 / (10*(2**(1.1 - 19/10) + 1))
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

    def testSubtractOctave(self):
        a = variable(11, 'oct', 0.1)
        b = variable(19, 'oct', 1.2)
        c = logarithmic.sub(b, a)
        self.assertEqual(
            c.value, 18.994353436858857937578124384247611038635913083061882360637118114)
        self.assertEqual(c.unit, 'oct')
        gradA = -(2**(11)) / (2**(19) - 2**(11))
        gradB = (2**(19)) / (2**(19) - 2**(11))
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

        a = variable(11, 'doct', 0.1)
        b = variable(19, 'doct', 1.2)
        c = logarithmic.sub(b, a)
        self.assertAlmostEqual(
            c.value, 6.677423233234791893663882614756435176500756327730140063397)
        self.assertEqual(c.unit, 'doct')
        gradA = -(2**(11/10)) / (2**(19/10) - 2**(11/10))
        gradB = (2**(19/10)) / (2**(19/10) - 2**(11/10))
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

        a = variable(1.1, 'oct', 0.1)
        b = variable(19, 'doct', 1.2)
        c = logarithmic.sub(b, a)
        self.assertAlmostEqual(
            c.value, 0.6677423233234791893663882614756435176500756327730140063397)
        self.assertEqual(c.unit, 'oct')
        gradA = -5 * 2**(1.1+1) / (2**(19/10) - 2**1.1) / 10
        gradB = 2**(19/10) / (2**(19/10) - 2**1.1) / 10
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

    def testAddDecade(self):
        a = variable(11, 'ddec', 0.1)
        b = variable(19, 'ddec', 1.2)
        c = logarithmic.add(a, b)
        self.assertEqual(
            c.value, 19.638920341433795986775635083534144311728776386508569289294)
        self.assertEqual(c.unit, 'ddec')
        gradA = (10**(11/10)) / (10**(19/10) + 10**(11/10))
        gradB = (10**(19/10)) / (10**(19/10) + 10**(11/10))
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

        a = variable(11, 'dec', 0.1)
        b = variable(19, 'dec', 1.2)
        c = logarithmic.add(a, b)
        self.assertEqual(
            c.value, 19.000000004342944797317794326113524021957351355250018803653068412)
        self.assertEqual(c.unit, 'dec')
        gradA = (10**(11)) / (10**(19) + 10**(11))
        gradB = (10**(19)) / (10**(19) + 10**(11))
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

        a = variable(1.1, 'dec', 0.1)
        b = variable(19, 'ddec', 1.2)
        c = logarithmic.add(a, b)
        self.assertAlmostEqual(
            c.value, 1.9638920341433795986775635083534144311728776386508569289294)
        self.assertEqual(c.unit, 'dec')
        gradA = 10**1.1 / (10**(19/10) + 10**1.1)
        gradB = 10**(19/10-1) / (10**(19/10) + 10**1.1)
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

    def testSubtractDecade(self):
        a = variable(11, 'ddec', 0.1)
        b = variable(19, 'ddec', 1.2)
        c = logarithmic.sub(b, a)
        self.assertEqual(
            c.value, 18.250596325673850704123951198937009709734608031896818185442)
        self.assertEqual(c.unit, 'ddec')
        gradA = -(10**(11/10)) / (10**(19/10) - 10**(11/10))
        gradB = (10**(19/10)) / (10**(19/10) - 10**(11/10))
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

        a = variable(11, 'dec', 0.1)
        b = variable(19, 'dec', 1.2)
        c = logarithmic.sub(b, a)
        self.assertEqual(
            c.value, 18.99999999565705515925275748356129104145734723683018994643533534)
        self.assertEqual(c.unit, 'dec')
        gradA = -(10**(11)) / (10**(19) - 10**(11))
        gradB = (10**(19)) / (10**(19) - 10**(11))
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

        a = variable(1.1, 'dec', 0.1)
        b = variable(19, 'ddec', 1.2)
        c = logarithmic.sub(b, a)
        self.assertAlmostEqual(
            c.value, 1.8250596325673850704123951198937009709734608031896818185442)
        self.assertEqual(c.unit, 'dec')
        gradA = -10**(1.1+1) / (10**(19/10) - 10**1.1) / 10
        gradB = 10**(19/10) / (10**(19/10) - 10**1.1) / 10
        self.assertAlmostEqual(c.uncert, np.sqrt(
            (gradA * a.uncert)**2 + (gradB * b.uncert)**2))

    def testTemperatureAddition(self):
        a = variable(20, 'C')
        b = variable(30, 'C')
        c = a + b
        self.assertEqual(c.value, 50)
        self.assertEqual(c.unit, 'C')
        a = variable(20, 'C')
        b = variable(30, 'DELTAC')
        c = a + b
        self.assertEqual(c.value, 50)
        self.assertEqual(c.unit, 'C')

        a = variable(20, 'DELTAC')
        b = variable(30, 'C')
        c = a + b
        self.assertEqual(c.value, 50)
        self.assertEqual(c.unit, 'C')

        a = variable(20, 'DELTAC')
        b = variable(30, 'DELTAC')
        c = a + b
        self.assertEqual(c.value, 50)
        self.assertEqual(c.unit, 'DELTAC')

        a = variable(100, 'K')
        b = variable(20, 'C')
        c = a + b
        return
        self.assertEqual(c.value, 100 + 273.15 + 20)
        self.assertEqual(c.unit, 'K')

        a = variable(100, 'DELTAK')
        b = variable(20, 'C')
        c = a + b
        self.assertEqual(c.value, 100+273.15 + 20)
        self.assertEqual(c.unit, 'K')

        a = variable(100, 'K')
        b = variable(20, 'DELTAC')
        c = a + b
        self.assertEqual(c.value, 120)
        self.assertEqual(c.unit, 'K')

        a = variable(100, 'DELTAK')
        b = variable(20, 'DELTAC')
        c = a + b
        self.assertEqual(c.value, 120)
        self.assertEqual(c.unit, 'DELTAK')

    def testTemperatureSubtraction(self):
        a = variable(20, 'C')
        b = variable(30, 'C')
        c = a - b
        self.assertEqual(c.value, -10)
        self.assertEqual(c.unit, 'DELTAC')

        a = variable(20, 'C')
        b = variable(30, 'DELTAC')
        c = a - b
        self.assertEqual(c.value, -10)
        self.assertEqual(c.unit, 'C')

        a = variable(20, 'DELTAC')
        b = variable(30, 'C')
        with self.assertRaises(Exception) as context:
            c = a - b
        self.assertTrue("You tried to subtract a temperature from a temperature differnce. This is not possible." in str(
            context.exception))

        a = variable(20, 'DELTAC')
        b = variable(30, 'DELTAC')
        c = a - b
        self.assertEqual(c.value, -10)
        self.assertEqual(c.unit, 'DELTAC')

        a = variable(100, 'K')
        b = variable(20, 'C')
        c = a - b
        self.assertEqual(c.value, 100 - (273.15 + 20))
        self.assertEqual(c.unit, 'DELTAK')

        a = variable(20, 'C')
        b = variable(100, 'DELTAK')
        c = a-b
        self.assertEqual(c.value, 20 + 273.15 - 100)
        self.assertEqual(c.unit, 'K')

        a = variable(100, 'DELTAK')
        b = variable(20, 'C')
        with self.assertRaises(Exception) as context:
            c = a - b
        self.assertTrue("You tried to subtract a temperature from a temperature differnce. This is not possible." in str(
            context.exception))

        a = variable(100, 'K')
        b = variable(20, 'DELTAC')
        c = a - b
        self.assertEqual(c.value, 80)
        self.assertEqual(c.unit, 'K')

        a = variable(100, 'DELTAK')
        b = variable(20, 'DELTAC')
        c = a - b
        self.assertEqual(c.value, 100 - 20)
        self.assertEqual(c.unit, 'DELTAK')

    def testTemperatureMean(self):
        a = variable(20, 'C')
        b = variable(30, 'C')
        c = np.mean([a, b])
        self.assertEqual(c.value, 25)
        self.assertEqual(c.unit, 'C')

        a = variable([20, 30], 'C')
        c = np.mean(a)
        self.assertEqual(c.value, 25)
        self.assertEqual(c.unit, 'C')

    def testTemperatureMultiplication(self):
        a = variable(1, '1/K')
        b = variable(1, 'K')
        c = a * b
        self.assertEqual(c.value, 1)
        self.assertEqual(c.unit, '1')
        self.assertEqual(c.uncert, 0)

        a = variable(1, '1/K')
        b = variable(1, 'DELTAC')
        c = a * b
        self.assertEqual(c.value, 1)
        self.assertEqual(c.unit, '1')
        self.assertEqual(c.uncert, 0)

    def testTemperatureDivide(self):
        a = variable(1, '1/K')
        b = variable(1, '1/K')
        c = a / b
        self.assertEqual(c.value, 1)
        self.assertEqual(c.unit, '1')
        self.assertEqual(c.uncert, 0)

        a = variable(1, '1/K')
        b = variable(1, '1/DELTAC')
        c = a / b
        self.assertEqual(c.value, 1)
        self.assertEqual(c.unit, '1')
        self.assertEqual(c.uncert, 0)



if __name__ == '__main__':
    unittest.main()
