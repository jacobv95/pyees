import unittest

import numpy as np

from pyees.unit import unit
from pyees.variable import variable


class test(unittest.TestCase):

    def testLinspace(self):
        
        a = variable(1, 'm', 0.1)
        b = variable(2, 'm', 0.2)
        c = np.linspace(a,b, 10, endpoint = False)
        np.testing.assert_array_almost_equal(c.value, np.linspace(1,2,10, endpoint = False))
        self.assertEqual(c.unit, 'm')
        np.testing.assert_array_almost_equal(c.uncert, np.linspace(0.1,0.2,10, endpoint = False))
        
        
        a = variable(1, 'm', 0.1)
        b = variable(2, 'm', 0.2)
        c = np.linspace(a,b, 10, endpoint = True)
        np.testing.assert_array_almost_equal(c.value, np.linspace(1,2,10, endpoint = True))
        self.assertEqual(c.unit, 'm')
        np.testing.assert_array_almost_equal(c.uncert, np.linspace(0.1,0.2,10, endpoint = True))
        
        
        a = variable(1, 'm', 0.1)
        b = variable(2, 'm')
        c = np.linspace(a,b, 10, endpoint = True)
        np.testing.assert_array_almost_equal(c.value, np.linspace(1,2,10, endpoint = True))
        self.assertEqual(c.unit, 'm')
        np.testing.assert_array_almost_equal(c.uncert, np.linspace(0.1,0,10, endpoint = True))
        
        
        a = variable(1, 'm', 0.1)
        b = 2
        c = np.linspace(a,b, 10, endpoint = True)
        np.testing.assert_array_almost_equal(c.value, np.linspace(1,2,10, endpoint = True))
        self.assertEqual(c.unit, 'm')
        np.testing.assert_array_almost_equal(c.uncert, np.linspace(0.1,0,10, endpoint = True))
        
        a = variable(1, 'm')
        b = variable(2, 'm', 0.2)
        c = np.linspace(a,b, 10, endpoint = True)
        np.testing.assert_array_almost_equal(c.value, np.linspace(1,2,10, endpoint = True))
        self.assertEqual(c.unit, 'm')
        np.testing.assert_array_almost_equal(c.uncert, np.linspace(0,0.2,10, endpoint = True))
        
        a = 1
        b = variable(2, 'm', 0.2)
        c = np.linspace(a,b, 10, endpoint = True)
        np.testing.assert_array_almost_equal(c.value, np.linspace(1,2,10, endpoint = True))
        self.assertEqual(c.unit, 'm')
        np.testing.assert_array_almost_equal(c.uncert, np.linspace(0,0.2,10, endpoint = True))
        
        a = variable(1, 'm', 0.1)
        b = variable(2, 'm3', 0.2)
        with self.assertRaises(Exception) as context:
            c = np.linspace(a,b, 10, endpoint = True)
        self.assertTrue('The arguments "start" and "stop" has to have the same unit' in str(context.exception))

    def testArguments(self):
        A = variable(1.3, 'm')
        B = variable(2.0, 'm', 0.01)
        C = variable([1.0, 1.3], 'L/min', np.array([20, 30]))
        D = variable(np.array([11, 1111]), 'L/min', [2.1, 3.9])
        self.assertEqual(A.value, 1.3)
        self.assertEqual(A.unit, 'm')
        self.assertEqual(A.uncert, 0)
        self.assertEqual(B.value, 2.0)
        self.assertEqual(B.unit, 'm')
        self.assertEqual(B.uncert, 0.01)
        np.testing.assert_equal(C.value, [1.0, 1.3])
        self.assertEqual(C.unit, 'L/min')
        np.testing.assert_equal(C.uncert, [20, 30])
        np.testing.assert_equal(D.value, [11.0, 1111.0])
        self.assertEqual(D.unit, 'L/min')
        np.testing.assert_equal(D.uncert, [2.1, 3.9])

        with self.assertRaises(Exception) as context:
            variable(1.3, 'm', 'hej')
        self.assertTrue(
            "could not convert string to float: 'hej'" in str(context.exception))

        with self.assertRaises(Exception) as context:
            variable('med', 'm', 1.0)
        self.assertTrue(
            "could not convert string to float: 'med'" in str(context.exception))

        with self.assertRaises(Exception) as context:
            variable(1.3, 'm', [1.0, 2.3])
        self.assertTrue("The length of the value has to be equal to the length of the uncertainty" in str(
            context.exception))

        with self.assertRaises(Exception) as context:
            variable(1.3, 'm', np.array([1.0, 2.3]))
        self.assertTrue("The length of the value has to be equal to the length of the uncertainty" in str(
            context.exception))

        with self.assertRaises(Exception) as context:
            variable(np.array([1.0, 2.3]), 'm', 1.5)
        self.assertTrue("The length of the value has to be equal to the length of the uncertainty" in str(
            context.exception))

        with self.assertRaises(Exception) as context:
            variable([1.0, 2.3], 'm', 1.5)
        self.assertTrue("The length of the value has to be equal to the length of the uncertainty" in str(
            context.exception))

        a = variable(1, 'm')
        b = variable(2, 'm')
        c = variable([a,b])
        d = variable([1,2], 'm')
        np.testing.assert_equal(c.value, d.value)
        self.assertEqual(c.unit, d.unit)
        np.testing.assert_equal(c.uncert, d.uncert)
        
        
        a = variable(1, 'm')
        b = variable(2, 'm3')
        with self.assertRaises(Exception) as context:
            c = variable([a,b])
        self.assertTrue("You can only create an array variable from a list of scalar variables if all the scalar variables have the same unit" in str(context.exception))

    def testIndex(self):
        A = variable(12.3, 'L/min', uncert=2.6)
        A_vec = variable([12.3, 54.3, 91.3], 'L/min', uncert=[2.6, 5.4, 10.56])

        with self.assertRaises(Exception) as context:
            A[0]
        self.assertTrue(
            "'scalarVariable' object is not subscriptable" in str(context.exception))

        with self.assertRaises(Exception) as context:
            A[1]
        self.assertTrue(
            "'scalarVariable' object is not subscriptable" in str(context.exception))

        with self.assertRaises(Exception) as context:
            A_vec[23]
        self.assertTrue('list index out of range' in str(context.exception))

        a_vec = A_vec[0]
        self.assertEqual(a_vec.value, 12.3)
        self.assertEqual(a_vec.unit, 'L/min')
        self.assertEqual(a_vec.uncert, 2.6)

        a_vec = A_vec[0:2]
        np.testing.assert_array_equal(a_vec.value, [12.3, 54.3])
        self.assertEqual(a_vec.unit, 'L/min')
        np.testing.assert_array_equal(a_vec.uncert, [2.6, 5.4])

        a_vec = A_vec[1:3]
        np.testing.assert_array_equal(a_vec.value, [54.3, 91.3])
        self.assertEqual(a_vec.unit, 'L/min')
        np.testing.assert_array_equal(a_vec.uncert, [5.4, 10.56])

        a_vec = A_vec[[0, 2]]
        np.testing.assert_array_equal(a_vec.value, [12.3, 91.3])
        self.assertEqual(a_vec.unit, 'L/min')
        np.testing.assert_array_equal(a_vec.uncert, [2.6, 10.56])

    def testPrintValueAndUncertScalar(self):
        A = variable(123456789 * 10**(0), 'm',
                     uncert=123456789 * 10**(-2))
        self.assertEqual(str(A), '123000000 +/- 1000000 [m]')

        A = variable(123456789 * 10**(-2), 'm',
                     uncert=123456789 * 10**(-4))
        self.assertEqual(str(A), '1230000 +/- 10000 [m]')

        A = variable(123456789 * 10**(-4), 'm',
                     uncert=123456789 * 10**(-6))
        self.assertEqual(str(A), '12300 +/- 100 [m]')

        A = variable(123456789 * 10**(-6), 'm',
                     uncert=123456789 * 10**(-8))
        self.assertEqual(str(A), '123 +/- 1 [m]')

        A = variable(123456789 * 10**(-7), 'm',
                     uncert=123456789 * 10**(-9))
        self.assertEqual(str(A), '12.3 +/- 0.1 [m]')

        A = variable(123456789 * 10**(-8), 'm',
                     uncert=123456789 * 10**(-10))
        self.assertEqual(str(A), '1.23 +/- 0.01 [m]')

        A = variable(123456789 * 10**(-9), 'm',
                     uncert=123456789 * 10**(-11))
        self.assertEqual(str(A), '0.123 +/- 0.001 [m]')

        A = variable(123456789 * 10**(-10), 'm',
                     uncert=123456789 * 10**(-12))
        self.assertEqual(str(A), '0.0123 +/- 0.0001 [m]')

        A = variable(123456789 * 10**(-12), 'm',
                     uncert=123456789 * 10**(-14))
        self.assertEqual(str(A), '0.000123 +/- 1e-06 [m]')

        A = variable(123456789 * 10**(-14), 'm',
                     uncert=123456789 * 10**(-16))
        self.assertEqual(str(A), '0.00000123 +/- 1e-08 [m]')

        A = variable(123456789 * 10**(-16), 'm',
                     uncert=123456789 * 10**(-18))
        self.assertEqual(str(A), '0.0000000123 +/- 1e-10 [m]')

        A = variable(10.0, 'm', uncert=0.1)
        self.assertEqual(str(A), '10.0 +/- 0.1 [m]')

        A = variable(102.59573439096775, 'm', uncert=0.94)
        self.assertEqual(str(A), '102.6 +/- 0.9 [m]')

        A = variable(102.59573439096775, 'm', uncert=0.96)
        self.assertEqual(str(A), '103 +/- 1 [m]')

        A = variable(102.59573439096775, 'm', uncert=0.951)
        self.assertEqual(str(A), '103 +/- 1 [m]')

    def testPrintValueScalar(self):
        A = variable(123456789 * 10**(0), 'm')
        self.assertEqual(str(A), f'{str(float(123456789 * 10**(0)))} [m]')

        A = variable(123456789 * 10**(-2), 'm')
        self.assertEqual(str(A), f'{str(float(123456789 * 10**(-2)))} [m]')

        A = variable(123456789 * 10**(-4), 'm')
        self.assertEqual(str(A), f'{str(float(123456789 * 10**(-4)))} [m]')

        A = variable(123456789 * 10**(-6), 'm')
        self.assertEqual(str(A), f'{str(float(123456789 * 10**(-6)))} [m]')

        A = variable(123456789 * 10**(-7), 'm')
        self.assertEqual(str(A), f'{str(float(123456789 * 10**(-7)))} [m]')

        A = variable(123456789 * 10**(-8), 'm')
        self.assertEqual(str(A), f'{str(float(123456789 * 10**(-8)))} [m]')

        A = variable(123456789 * 10**(-9), 'm')
        self.assertEqual(str(A), f'{str(float(123456789 * 10**(-9)))} [m]')

        A = variable(123456789 * 10**(-10), 'm')
        self.assertEqual(str(A), f'{str(float(123456789 * 10**(-10)))} [m]')

        A = variable(123456789 * 10**(-12), 'm')
        self.assertEqual(str(A), f'{str(float(123456789 * 10**(-12)))} [m]')

        A = variable(123456789 * 10**(-14), 'm')
        self.assertEqual(str(A), f'{str(float(123456789 * 10**(-14)))} [m]')

        A = variable(123456789 * 10**(-16), 'm')
        self.assertEqual(str(A), f'{str(float(123456789 * 10**(-16)))} [m]')

    def testLargerUncertThenValue(self):

        A = variable(0.003, 'L/min', 0.2)
        self.assertEqual(str(A), '0.0 +/- 0.2 [L/min]')

        A = variable(1, 'L/min', 10)
        self.assertEqual(str(A), '0 +/- 10 [L/min]')

        A = variable(1, 'L/min', 2.3)
        self.assertEqual(str(A), '1 +/- 2 [L/min]')

        A = variable(105, 'L/min', 135.653)
        self.assertEqual(str(A), '100 +/- 100 [L/min]')

        A = variable(10.5, 'L/min', 135.653)
        self.assertEqual(str(A), '0 +/- 100 [L/min]')

        A = variable(0.0543, 'L/min', 0.07)
        self.assertEqual(str(A), '0.05 +/- 0.07 [L/min]')

        A = variable(0.0543, 'L/min', 0.7)
        self.assertEqual(str(A), '0.1 +/- 0.7 [L/min]')

        A = variable(0.9, 'L/min', 3)
        self.assertEqual(str(A), '1 +/- 3 [L/min]')

    def testUnitless(self):
        with self.assertRaises(Exception) as context:
            A = variable(10, 'P', 1)
        self.assertTrue('''The unit (P) was not found. Therefore it was interpreted as a prefix and a unit. However a combination of prefix and unit which matches P was not found''' in str(context.exception))

        A = variable(10, '1', 1)
        self.assertEqual(A.value, 10)
        self.assertEqual(A.unit, '1')
        self.assertEqual(A.uncert, 1)

        A = variable(10, '', 1)
        self.assertEqual(A.value, 10)
        self.assertEqual(A.unit, '1')
        self.assertEqual(A.uncert, 1)

    def testPrettyPrint(self):
        a = variable(12.3, 'm')
        b = variable(12.3, 'm', 2.5)
        c = variable([12.3, 56.2], 'm')
        d = variable([12.3, 56.2], 'm', [2.5, 7.3])
        e = variable(12.3, 'DELTAC')
        
        self.assertEqual(a.__str__(pretty=False), '12.3 [m]')
        self.assertEqual(b.__str__(pretty=False), '12 +/- 2 [m]')
        self.assertEqual(c.__str__(pretty=False), '[12.3, 56.2] [m]')
        self.assertEqual(d.__str__(pretty=False), '[12, 56] +/- [2, 7] [m]')
        self.assertEqual(e.__str__(pretty=False), '12.3 [DELTAC]')

        self.assertEqual(a.__str__(pretty=True), r'12.3\ \left [m\right ]')
        self.assertEqual(b.__str__(pretty=True), r'12 \pm 2\ \left [m\right ]')
        self.assertEqual(c.__str__(pretty=True), r'[12.3, 56.2]\ \left [m\right ]')
        self.assertEqual(d.__str__(pretty=True), r'[12, 56] \pm [2, 7]\ \left [m\right ]')
        self.assertEqual(e.__str__(pretty=True), r'12.3\ \left [\Delta C\right ]')
        
        a = variable(23.1, 'L/min')
        b = variable(0.83, 'm3/h')
        c = a - b
        self.assertTrue(c.unit, 'm3/s')
        self.assertEqual(c.__str__(pretty=True), rf'{23.1 / 1000 / 60 - 0.83 / 3600}\ \left [\frac{{m^{{3}}}}{{s}}\right ]')

    def testSetitem(self):
        A = variable(12.3, 'L/min', uncert=2.6)
        B = variable(45, 'Pa', 1.2)
        A_vec = variable([12.3, 54.3, 91.3], 'L/min', uncert=[2.6, 5.4, 10.56])

        A_vec[1] = A
        np.testing.assert_equal(A_vec.value, [12.3, 12.3, 91.3])
        self.assertEqual(A_vec.unit, 'L/min')
        np.testing.assert_equal(A_vec.uncert, [2.6, 2.6, 10.56])

        with self.assertRaises(Exception) as context:
            A_vec[0] = B
        self.assertTrue(
            "You can not set an element of [12, 12, 90] +/- [3, 3, 10] [L/min] with 45 +/- 1 [Pa] as they do not have the same unit" in str(context.exception))

        with self.assertRaises(Exception) as context:
            A_vec[0] = A_vec
        self.assertTrue(
            "You can only set an element with a scalar variable" in str(context.exception))

        with self.assertRaises(Exception) as context:
            A[0] = B
        self.assertTrue("'scalarVariable' object does not support item assignment" in str(
            context.exception))

        a = variable([1, 2, 3], 'm', [0.1, 0.2, 0.3])
        b = a**2
        a[1] = variable(5, 'm', 0.5)
        c = b * a

        a0 = variable(1, 'm', 0.1)
        a1 = variable(2, 'm', 0.2)
        a2 = variable(3, 'm', 0.3)
        b0 = a0**2
        b1 = a1**2
        b2 = a2**2
        a1 = variable(5, 'm', 0.5)
        c0 = b0 * a0
        c1 = b1 * a1
        c2 = b2 * a2

        self.assertEqual(c[0].value, c0.value)
        self.assertEqual(c[1].value, c1.value)
        self.assertEqual(c[2].value, c2.value)
        self.assertEqual(c.unit, c0.unit)
        self.assertEqual(c[0].uncert, c0.uncert)
        self.assertEqual(c[1].uncert, c1.uncert)
        self.assertEqual(c[2].uncert, c2.uncert)

        A = variable([1, 2, 3], 'L/min', [0.1, 0.2, 0.3])
        B = variable([93, 97, 102], 'Pa', [1.2, 2.4, 4.7])
        A.addCovariance(B, [2, 3, 4], 'L-Pa/min')
        C = A * B
        A[1] = variable(2.5, 'L/min', 0.25)
        C *= A

        a0 = variable(1, 'L/min', 0.1)
        b0 = variable(93, 'Pa', 1.2)
        a0.addCovariance(b0, 2, 'L-Pa/min')
        c0 = a0 * b0
        c0 *= a0

        a1 = variable(2, 'L/min', 0.2)
        b1 = variable(97, 'Pa', 2.4)
        a1.addCovariance(b1, 3, 'L-Pa/min')
        c1 = a1 * b1
        a11 = variable(2.5, 'L/min', 0.25)
        c1 *= a11

        a2 = variable(3, 'L/min', 0.3)
        b2 = variable(102, 'Pa', 4.7)
        a2.addCovariance(b2, 4, 'L-Pa/min')
        c2 = a2 * b2
        c2 *= a2

        np.testing.assert_almost_equal(C[0].value, c0.value)
        self.assertTrue(C._unitObject == unit(c0.unit))
        np.testing.assert_almost_equal(C[0].uncert, c0.uncert)

        np.testing.assert_almost_equal(C[1].value, c1.value)
        self.assertTrue(C._unitObject == unit(c0.unit))
        np.testing.assert_almost_equal(C[1].uncert, c1.uncert)

        np.testing.assert_almost_equal(C[2].value, c2.value)
        self.assertTrue(C._unitObject == unit(c0.unit))
        np.testing.assert_almost_equal(C[2].uncert, c2.uncert)

    def testAppend(self):
        A = variable(12.3, 'L/min', uncert=2.6)
        B = variable(45, 'Pa', 1.2)
        A_vec = variable([12.3, 54.3, 91.3], 'L/min', uncert=[2.6, 5.4, 10.56])

        A_vec.append(A)
        np.testing.assert_equal(A_vec.value, [12.3, 54.3, 91.3, 12.3])
        self.assertEqual(A_vec.unit, 'L/min')
        np.testing.assert_equal(A_vec.uncert, [2.6, 5.4, 10.56, 2.6])

        with self.assertRaises(Exception) as context:
            A_vec.append(B)
        self.assertTrue(
            "You can not set an element of [12, 54, 90, 12] +/- [3, 5, 10, 3] [L/min] with 45 +/- 1 [Pa] as they do not have the same unit" in str(context.exception))

        A_vec.append(A_vec)
        np.testing.assert_equal(A_vec.value, [12.3, 54.3, 91.3, 12.3] * 2)
        self.assertEqual(A_vec.unit, 'L/min')
        np.testing.assert_equal(A_vec.uncert, [2.6, 5.4, 10.56, 2.6] * 2)

        with self.assertRaises(Exception) as context:
            A.append(B)
        self.assertTrue(
            "'scalarVariable' object has no attribute 'append'" in str(context.exception))

        a = variable([1, 2, 3], 'm')
        b = variable([4, 5, 6], 'm')
        c = variable([10, 11, 12], 'Pa')
        d = variable([13, 14, 15], 'Pa')
        b.addCovariance(d, [0.1, 0.2, 0.3], 'm-Pa')
        a.append(b)
        c.append(d)
        e = a * c

        np.testing.assert_equal(e.value, np.array(
            [1, 2, 3, 4, 5, 6]) * np.array([10, 11, 12, 13, 14, 15]))
        self.assertTrue(e._unitObject == unit('m-Pa'))
        np.testing.assert_array_almost_equal(e.uncert, np.sqrt(
            2 * np.array([1, 2, 3, 4, 5, 6]) * np.array([10, 11, 12, 13, 14, 15]) * np.array([0, 0, 0, 0.1, 0.2, 0.3])))

        a = variable([1, 2, 3], 'm')
        b = variable([4, 5, 6], 'm')
        c = variable([10, 11, 12], 'Pa')
        d = variable([13, 14, 15], 'Pa')
        b.addCovariance(c, [0.1, 0.2, 0.3], 'm-Pa')
        a.append(b)
        c.append(d)
        d = a * c
        np.testing.assert_equal(d.value, np.array(
            [1, 2, 3, 4, 5, 6]) * np.array([10, 11, 12, 13, 14, 15]))
        self.assertTrue(d._unitObject == unit('m-Pa'))
        np.testing.assert_equal(d.uncert, np.array([0, 0, 0, 0, 0, 0]))

    def testPop(self):

        A_vec = variable([12.3, 54.3, 91.3], 'L/min', uncert=[2.6, 5.4, 10.56])
        A_vec.pop(0)
        np.testing.assert_equal(A_vec.value, [54.3, 91.3])
        self.assertEqual(A_vec.unit, 'L/min')
        np.testing.assert_equal(A_vec.uncert, [5.4, 10.56])

        A_vec = variable([12.3, 54.3, 91.3], 'L/min', uncert=[2.6, 5.4, 10.56])
        A_vec.pop(1)
        np.testing.assert_equal(A_vec.value, [12.3, 91.3])
        self.assertEqual(A_vec.unit, 'L/min')
        np.testing.assert_equal(A_vec.uncert, [2.6, 10.56])

        A_vec = variable([12.3, 54.3, 91.3], 'L/min', uncert=[2.6, 5.4, 10.56])
        A_vec.pop(2)
        np.testing.assert_equal(A_vec.value, [12.3, 54.3])
        self.assertEqual(A_vec.unit, 'L/min')
        np.testing.assert_equal(A_vec.uncert, [2.6, 5.4])

    def testSignificance(self):
        a = variable(23, 'L/min', 2.3)
        b = variable(11, 'mbar', 1.1)
        c = a * b
        vars, sigs = c.getUncertaintyContributors()
        self.assertTrue([a] in vars)
        self.assertTrue([b] in vars)
        self.assertAlmostEqual(sigs[vars.index([a])].value, (11 * 2.3)**2 / ((11 * 2.3)**2 + (23 * 1.1)**2) * 100 )
        self.assertAlmostEqual(sigs[vars.index([b])].value, (23 * 1.1)**2 / ((11 * 2.3)**2 + (23 * 1.1)**2) * 100 )
        
        
        a = variable(23, 'L/min', 2.3)
        b = variable(11, 'mbar', 1.1)
        c = a * b
        c.convert('Pa-m3/s')
        vars, sigs = c.getUncertaintyContributors()
        self.assertTrue([a] in vars)
        self.assertTrue([b] in vars)
        scale = 100 / 1000 * 60
        self.assertAlmostEqual(sigs[vars.index([a])].value, (11 * 2.3 * scale)**2 / ((11 * 2.3 * scale)**2 + (23 * 1.1 * scale)**2) * 100 )
        self.assertAlmostEqual(sigs[vars.index([b])].value, (23 * 1.1 * scale)**2 / ((11 * 2.3 * scale)**2 + (23 * 1.1 * scale)**2) * 100 )
        
        a = variable(23, 'L/min', 2.3)
        b = variable(11, 'mbar', 1.1)
        a.addCovariance(b,  -0.02, 'L-mbar/min')
        c = a * b
        c.convert('Pa-m3/s')
        scale = 100 / 1000 * 60
        vars, sigs = c.getUncertaintyContributors()
        self.assertTrue([a] in vars)
        self.assertTrue([b] in vars)
        self.assertTrue([a,b] in vars)
        self.assertAlmostEqual(sigs[vars.index([a])].value, (11 * 2.3 * scale)**2 / ((11 * 2.3 * scale)**2 + (23 * 1.1 * scale)**2 + 2 * 11 * 23 * 0.02 * scale**2) * 100 )
        self.assertAlmostEqual(sigs[vars.index([b])].value, (23 * 1.1 * scale)**2 / ((11 * 2.3 * scale)**2 + (23 * 1.1 * scale)**2 + 2 * 11 * 23 * 0.02 * scale**2) * 100 )
        self.assertAlmostEqual(sigs[vars.index([a,b])].value, (2 * 11 * 23 * 0.02 * scale**2) / ((11 * 2.3 * scale)**2 + (23 * 1.1 * scale)**2 + 2 * 11 * 23 * 0.02 * scale**2) * 100 )
        
        
        a = variable(23, 'C', 2.3)
        b = variable(11, 'C', 1.1)
        a.addCovariance(b,  -0.02, 'C2')
        c = a - b
        vars, sigs = c.getUncertaintyContributors()
        self.assertTrue([a] in vars)
        self.assertTrue([b] in vars)
        self.assertTrue([a,b] in vars)
        self.assertAlmostEqual(sigs[vars.index([a])].value, (1 * 2.3 * scale)**2 / ((1 * 2.3 * scale)**2 + (1 * 1.1 * scale)**2 + 2 * 1 * 1 * 0.02 * scale**2) * 100 )
        self.assertAlmostEqual(sigs[vars.index([b])].value, (1 * 1.1 * scale)**2 / ((1 * 2.3 * scale)**2 + (1 * 1.1 * scale)**2 + 2 * 1 * 1 * 0.02 * scale**2) * 100 )
        self.assertAlmostEqual(sigs[vars.index([a,b])].value, (2 * 1 * 1 * 0.02 * scale**2) / ((1 * 2.3 * scale)**2 + (1 * 1.1 * scale)**2 + 2 * 1 * 1 * 0.02 * scale**2) * 100 )

    def testDeprecatedUncertaintyAliases(self):
        a = variable(23, 'L/min', 2.3)
        b = variable(11, 'mbar', 1.1)
        c = a * b
        with self.assertWarns(DeprecationWarning):
            vars1, sigs1 = c.getUncertantyContributors()
        vars2, sigs2 = c.getUncertaintyContributors()
        self.assertEqual(vars1, vars2)
        with self.assertWarns(DeprecationWarning):
            self.assertEqual(c.printUncertanty(1.23, 0.1), c.printUncertainty(1.23, 0.1))

    def testCompare(self):
        a = variable(1, 'm')
        b = variable([2, 3, 4], 'm')
        np.testing.assert_equal(a < b, [True, True, True])
        np.testing.assert_equal(a <= b, [True, True, True])
        np.testing.assert_equal(a > b, [False, False, False])
        np.testing.assert_equal(a >= b, [False, False, False])
        np.testing.assert_equal(a == b, [False, False, False])
        np.testing.assert_equal(a != b, [True, True, True])

        a = variable([2, 3, 4], 'm')
        b = variable(1, 'm')
        np.testing.assert_equal(a < b, [False, False, False])
        np.testing.assert_equal(a <= b, [False, False, False])
        np.testing.assert_equal(a > b, [True, True, True])
        np.testing.assert_equal(a >= b, [True, True, True])
        np.testing.assert_equal(a == b, [False, False, False])
        np.testing.assert_equal(a != b, [True, True, True])

        a = variable([1, 2], 'm')
        b = variable([2, 3, 4], 'm')
        with self.assertRaises(Exception) as context:
            a < b
        self.assertTrue("operands could not be broadcast together with shapes (2,) (3,)" in str(
            context.exception))

        with self.assertRaises(Exception) as context:
            a <= b
        self.assertTrue("operands could not be broadcast together with shapes (2,) (3,)" in str(
            context.exception))

        with self.assertRaises(Exception) as context:
            a > b
        self.assertTrue("operands could not be broadcast together with shapes (2,) (3,)" in str(
            context.exception))

        with self.assertRaises(Exception) as context:
            a >= b
        self.assertTrue("operands could not be broadcast together with shapes (2,) (3,)" in str(
            context.exception))

        with self.assertRaises(Exception) as context:
            a == b
        self.assertTrue("operands could not be broadcast together with shapes (2,) (3,)" in str(
            context.exception))

        with self.assertRaises(Exception) as context:
            a != b
        self.assertTrue("operands could not be broadcast together with shapes (2,) (3,)" in str(
            context.exception))

        a = variable(1, 'm')
        b = variable(2, 'C')
        
        self.assertFalse(a < b)
        self.assertFalse(a <= b)
        self.assertFalse(a > b)
        self.assertFalse(a >= b)
        self.assertFalse(a == b)
        self.assertFalse(a != b)
       
        a = variable([1, 2, 3], 'm')
        b = variable([2, 3, 4], 'm')
        np.testing.assert_equal(a < b, [True, True, True])
        np.testing.assert_equal(a <= b, [True, True, True])
        np.testing.assert_equal(a > b, [False, False, False])
        np.testing.assert_equal(a >= b, [False, False, False])
        np.testing.assert_equal(a == b, [False, False, False])
        np.testing.assert_equal(a != b, [True, True, True])

        a = variable(10, 'L/min')
        b = variable(1, 'm3/h')
        np.testing.assert_equal(a > b, False)
        np.testing.assert_equal(a < b, True)
        np.testing.assert_equal(a >= b, False)
        np.testing.assert_equal(a <= b, True)
        np.testing.assert_equal(a == b, False)
        np.testing.assert_equal(a != b, True)

    def testConvert(self):
        a = variable(1, 'km', 0.1)
        b = variable(1, 'm', 0.1)
        c = a * b
        self.assertEqual(c._unitObject.unitStrPretty, r'{km} \cdot {m}')
        c.convert('mm2')
        self.assertEqual(c._unitObject.unitStrPretty, r'mm^{2}')
        self.assertEqual(c.value, 1e9)
        self.assertEqual(c.unit, 'mm2')
        self.assertEqual(c.uncert,  np.sqrt(
            (1 * 1000 * 0.1 * 1000*1000)**2 + (1 * 1000*1000 * 0.1 * 1000)**2))

        a = variable([1,2,3], 'km', [0.1, 0.2, 0.3])
        b = variable([1,2,3], 'm', [0.1, 0.2, 0.3])
        c = a * b
        self.assertEqual(c._unitObject.unitStrPretty, r'{km} \cdot {m}')
        for elem in c:
            self.assertEqual(elem._unitObject.unitStrPretty, r'{km} \cdot {m}')
        c.convert('mm2')
        self.assertEqual(c._unitObject.unitStrPretty, r'mm^{2}')
        for elem in c:
            self.assertEqual(elem._unitObject.unitStrPretty, r'mm^{2}')
        

        air_flow = variable([0.551, 0.681, 0.817, 0.960, 1.099, 1.211], 'm3/s', [0.004, 0.003, 0.003, 0.002, 0.003, 0.004])
        rho = variable(1.2, 'kg/m3')

        mass_flow = air_flow * rho
        self.assertEqual(mass_flow._unitObject.unitStrPretty, r'{\frac{m^{3}}{s}} \cdot {\frac{kg}{m^{3}}}')
        mass_flow.convert('kg/s')
        self.assertEqual(mass_flow._unitObject.unitStrPretty, r'\frac{kg}{s}')


        diameter = variable(40, 'cm', 0.2)
        area = np.pi / 4 * diameter ** 2
        area.convert('m2')
        self.assertEqual(area.value, 0.12566370614359172953850573)
        self.assertEqual(area.unit, 'm2')
        self.assertEqual(area.uncert, np.sqrt(
            (2 * np.pi / 4 * 0.4 * 0.002)**2))

        time = variable([1, 2, 3], 's', [0.1, 0.2, 0.3])
        time.convert('min')
        np.testing.assert_array_equal(time.value, np.array([1, 2, 3]) / 60)
        self.assertEqual(time.unit, 'min')
        np.testing.assert_array_equal(
            time.uncert, np.array([0.1, 0.2, 0.3]) / 60)
        self.assertEqual(time[0].value, 1/60)
        self.assertEqual(time[1].value, 2/60)
        self.assertEqual(time[2].value, 3/60)
        self.assertEqual(time[0].unit, 'min')
        self.assertEqual(time[1].unit, 'min')
        self.assertEqual(time[2].unit, 'min')
        self.assertEqual(time[0].uncert, 0.1/60)
        self.assertEqual(time[1].uncert, 0.2/60)
        self.assertEqual(time[2].uncert, 0.3/60)

        t1 = variable([1, 2, 3], 'min')
        t1[1].convert('s')
        dt = variable(10, 'min')
        with self.assertRaises(Exception) as context:
            t1 + dt
        self.assertTrue("Some of the scalarvariables in [1.0, 120.0, 3.0] [min] did not have the unit [min] as they should. This could happen if the user has converted a scalarVaraible instead of the arrayVaraible." in str(
            context.exception))

        a = variable(19, 'dB', 1.2)
        a.convert('1')
        self.assertAlmostEqual(
            a.value, 79.432823472428150206591828283638793258896063)
        self.assertEqual(a.unit, '1')
        self.assertAlmostEqual(a.uncert, 10**(19/10 - 1) * np.log(10) * 1.2)
        a.convert('dB')
        self.assertEqual(a.value, 19)
        self.assertEqual(a.unit, 'dB')
        self.assertEqual(a.uncert, 1.2)

        a = variable(1.9, 'Np', 0.12)
        a.convert('1')
        self.assertAlmostEqual(
            a.value, 44.701184493300823037557828729065328038051563047543533720765133464)
        self.assertEqual(a.unit, '1')
        self.assertAlmostEqual(a.uncert, 2 * np.exp(2*1.9) * 0.12)
        a.convert('Np')
        self.assertEqual(a.value, 1.9)
        self.assertEqual(a.unit, 'Np')
        self.assertEqual(a.uncert, 0.12)

        a = variable(19, 'doct', 1.2)
        a.convert('1')
        self.assertAlmostEqual(
            a.value, 3.7321319661472296639253730645997686681089198574059761556019895419)
        self.assertEqual(a.unit, '1')
        self.assertAlmostEqual(
            a.uncert, 1/5 * 2**(19/10 - 1) * np.log(2) * 1.2)
        a.convert('doct')
        self.assertEqual(a.value, 19)
        self.assertEqual(a.unit, 'doct')
        self.assertEqual(a.uncert, 1.2)

        a = variable(19, 'ddec', 1.2)
        a.convert('1')
        self.assertAlmostEqual(
            a.value, 79.432823472428150206591828283638793258896063)
        self.assertEqual(a.unit, '1')
        self.assertAlmostEqual(a.uncert, 10**(19/10 - 1) * np.log(10) * 1.2)
        a.convert('ddec')
        self.assertEqual(a.value, 19)
        self.assertEqual(a.unit, 'ddec')
        self.assertEqual(a.uncert, 1.2)

    def testMax(self):

        A = variable(10, 'm', 2.3)
        A = np.max(A)
        self.assertEqual(A.value, 10)
        self.assertEqual(A.unit, 'm')
        self.assertEqual(A.uncert, 2.3)

        A = variable(10, 'm')
        A = np.max(A)
        self.assertEqual(A.value, 10)
        self.assertEqual(A.unit, 'm')
        self.assertEqual(A.uncert, 0)

        A = variable([10, 15.7], 'm', [2.3, 5.6])
        A = np.max(A)
        self.assertEqual(A.value, 15.7)
        self.assertEqual(A.unit, 'm')
        self.assertEqual(A.uncert, 5.6)

        A = variable([10, 15.7], 'm')
        A = np.max(A)
        self.assertEqual(A.value, 15.7)
        self.assertEqual(A.unit, 'm')
        self.assertEqual(A.uncert, 0)

    def testMin(self):

        A = variable(10, 'm', 2.3)
        A = np.min(A)
        self.assertEqual(A.value, 10)
        self.assertEqual(A.unit, 'm')
        self.assertEqual(A.uncert, 2.3)

        A = variable(10, 'm')
        A = np.min(A)
        self.assertEqual(A.value, 10)
        self.assertEqual(A.unit, 'm')
        self.assertEqual(A.uncert, 0)

        A = variable([10, 15.7], 'm', [2.3, 5.6])
        A = np.min(A)
        self.assertEqual(A.value, 10)
        self.assertEqual(A.unit, 'm')
        self.assertEqual(A.uncert, 2.3)

        A = variable([10, 15.7], 'm')
        A = np.min(A)
        self.assertEqual(A.value, 10)
        self.assertEqual(A.unit, 'm')
        self.assertEqual(A.uncert, 0)

    def testArgMax(self):

        A = variable(10, 'm', 2.3)
        A = np.argmax(A)
        self.assertEqual(A, 0)

        A = variable(10, 'm')
        A = np.argmax(A)
        self.assertEqual(A, 0)

        A = variable([10, 15.7], 'm', [2.3, 5.6])
        A = np.argmax(A)
        self.assertEqual(A, 1)

        A = variable([10, 15.7], 'm')
        A = np.argmax(A)
        self.assertEqual(A, 1)

    def testArgMin(self):

        A = variable(10, 'm', 2.3)
        A = np.argmin(A)
        self.assertEqual(A, 0)

        A = variable(10, 'm')
        A = np.argmin(A)
        self.assertEqual(A, 0)

        A = variable([10, 15.7], 'm', [2.3, 5.6])
        A = np.argmin(A)
        self.assertEqual(A, 0)

        A = variable([10, 15.7], 'm')
        A = np.argmin(A)
        self.assertEqual(A, 0)

    def testMean(self):

        A = variable(10, 'm', 2.3)
        A = np.mean(A)
        self.assertEqual(A.value, 10)
        self.assertEqual(A.unit, 'm')
        self.assertEqual(A.uncert, 2.3)

        A = variable(10, 'm')
        A = np.mean(A)
        self.assertEqual(A.value, 10)
        self.assertEqual(A.unit, 'm')
        self.assertEqual(A.uncert, 0)

        A = variable([10, 15.7], 'm', [2.3, 5.6])
        A = np.mean(A)
        self.assertEqual(A.value, (10 + 15.7) / 2)
        self.assertEqual(A.unit, 'm')
        self.assertEqual(A.uncert, np.sqrt(
            (1 / 2 * 2.3) ** 2 + (1 / 2 * 5.6) ** 2))

        A = variable([10, 15.7], 'm')
        A = np.mean(A)
        self.assertEqual(A.value, (10 + 15.7) / 2)
        self.assertEqual(A.unit, 'm')
        self.assertEqual(A.uncert, 0)
        
        A = variable(10, 'm', 1)
        B = variable(12, 'm', 2)
        C = np.mean([A,B])
        self.assertEqual(C.value, (10+12) / 2)
        self.assertEqual(C.unit, 'm')
        self.assertEqual(C.uncert, np.sqrt((1 * 1/2)**2 + (2 * 1/2)**2))

    def testSum(self):
        A = variable(10, 'm', 2.3)
        B = variable(8, 'm', 1.7)
        C = sum([A, B])
        self.assertEqual(C.value, 10 + 8)
        self.assertEqual(C.unit, 'm')
        self.assertEqual(C.uncert, np.sqrt(2.3**2 + 1.7**2))



if __name__ == '__main__':
    unittest.main()
