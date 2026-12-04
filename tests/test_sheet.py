import os
import unittest

import numpy as np

from pyees.sheet import fileFromSheets, sheet, sheetsFromFile
from pyees.variable import variable

dataDir = os.path.join(os.path.dirname(__file__), 'data')


class test(unittest.TestCase):

    def testSetattr(self):
        sh = sheet()
        sh.a = variable(23, 'L/min', 12)
        sh.b = variable(27, 'm', 78)
        
        self.assertEqual(sh.a.value, 23)
        self.assertEqual(sh.a.unit, 'L/min')
        self.assertEqual(sh.a.uncert, 12)
        self.assertEqual(sh.b.value, 27)
        self.assertEqual(sh.b.unit, 'm')
        self.assertEqual(sh.b.uncert, 78)
        

    def testReadFileTypes(self):
        # xlsx file
        dat = sheetsFromFile(os.path.join(dataDir, 'data1.xlsx'), 'A-B')
        np.testing.assert_array_equal(dat.A.value, [1, 2, 3, 4, 5])
        self.assertEqual(str(dat.A.unit), 'L/min')
        np.testing.assert_array_equal(dat.A.uncert, [0, 0, 0, 0, 0])
        np.testing.assert_array_equal(dat.B.value, [5, 6, 7, 8, 9])
        self.assertEqual(str(dat.B.unit), 'mA')
        np.testing.assert_array_equal(dat.B.uncert, [0, 0, 0, 0, 0])

        # xls file
        dat = sheetsFromFile(os.path.join(dataDir, 'data1.xls'), 'A-B')
        np.testing.assert_array_equal(dat.A.value, [1, 2, 3, 4, 5])
        self.assertEqual(str(dat.A.unit), 'L/min')
        np.testing.assert_array_equal(dat.A.uncert, [0, 0, 0, 0, 0])
        np.testing.assert_array_equal(dat.B.value, [5, 6, 7, 8, 9])
        self.assertEqual(str(dat.B.unit), 'mA')
        np.testing.assert_array_equal(dat.B.uncert, [0, 0, 0, 0, 0])

        # csv file
        with self.assertRaises(Exception) as context:
            dat = sheetsFromFile(os.path.join(dataDir, 'data1.Csv'), 'A-B')
        self.assertTrue("The file extension is not supported. The supported extension are ['.xls', '.xlsx']" in str(context.exception))

    def testUncertMatrixVscovarianceMatrix(self):
        dat1 = sheetsFromFile(os.path.join(dataDir, 'data2.xlsx'), 'A-B', 'C-D')
        dat2 = sheetsFromFile(os.path.join(dataDir, 'data2.xlsx'), 'A-B', 'G-H')
        c1 = dat1.A * dat1.B
        c2 = dat2.A * dat2.B
        np.testing.assert_array_equal(c1.value, c2.value)
        self.assertEqual(c1.unit, c2.unit)
        np.testing.assert_array_equal(c1.uncert, c2.uncert)
                
    def testReadUncertainty(self):        
        dat = sheetsFromFile(os.path.join(dataDir, 'data3.xlsx'), 'A-B', 'C-D')
        np.testing.assert_array_equal(dat.A.value, [1, 2, 3, 4, 5])
        self.assertEqual(str(dat.A.unit), 'm')
        np.testing.assert_array_equal(dat.A.uncert, [0.05, 0.1, 0.15, 0.2, 0.25])
        np.testing.assert_array_equal(dat.B.value, [5, 6, 7, 8, 9])
        self.assertEqual(str(dat.B.unit), 'mA')
        np.testing.assert_array_equal(dat.B.uncert, [0.5, 0.6, 0.7, 0.8, 0.9])

        dat = sheetsFromFile(os.path.join(dataDir, 'data4.xlsx'), 'A-B', 'C-D')
        np.testing.assert_array_equal(dat.A.value, [1, 2, 3, 4, 5])
        self.assertEqual(str(dat.A.unit), 'L/min')
        np.testing.assert_array_equal(dat.A.uncert, np.sqrt([0.05, 0.1, 0.15, 0.2, 0.25]))
        np.testing.assert_almost_equal([elemA.covariance[elemB] for elemA, elemB in zip(dat.A, dat.B)], np.array([0.025, 0.06, 0.105, 0.16, 0.225])/1000 / 60 / 1000)
        np.testing.assert_array_equal(dat.B.value, [5, 6, 7, 8, 9])
        self.assertEqual(str(dat.B.unit), 'mA')
        np.testing.assert_array_equal(dat.B.uncert, np.sqrt([0.5, 0.6, 0.7, 0.8, 0.9]))
        np.testing.assert_almost_equal([elemB.covariance[elemA] for elemA, elemB in zip(dat.A, dat.B)], np.array([0.025, 0.06, 0.105, 0.16, 0.225])/1000 / 60 / 1000)

        with self.assertRaises(Exception) as context:
            sheetsFromFile(os.path.join(dataDir, 'data6.xlsx'), 'A-B', 'C-D')
        self.assertTrue("The covariances has to be symmetric" in str(context.exception))

        dat = sheetsFromFile(os.path.join(dataDir, 'data5.xlsx'), dataRange="B-C", uncertRange="H-I")
        np.testing.assert_array_equal(dat.A.value, [1, 2, 3, 4, 5])
        self.assertEqual(str(dat.A.unit), 'L/min')
        np.testing.assert_array_equal(dat.A.uncert, np.sqrt([0.05, 0.1, 0.15, 0.2, 0.25]))
        np.testing.assert_almost_equal([elemA.covariance[elemC] for elemA, elemC in zip(dat.A, dat.C)], np.array([0.025, 0.06, 0.105, 0.16, 0.225])/1000 / 60 / 1000)
        np.testing.assert_array_equal(dat.C.value, [5, 6, 7, 8, 9])
        self.assertEqual(str(dat.C.unit), 'mA')
        np.testing.assert_array_equal(dat.C.uncert, np.sqrt([0.5, 0.6, 0.7, 0.8, 0.9]))
        np.testing.assert_almost_equal([elemC.covariance[elemA] for elemA, elemC in zip(dat.A, dat.C)], np.array([0.025, 0.06, 0.105, 0.16, 0.225])/1000 / 60 / 1000)
        
        dat = sheetsFromFile(os.path.join(dataDir, 'data5.xlsx'), dataRange="B-C", uncertRange="K-L")
        np.testing.assert_array_equal(dat.A.value, [1, 2, 3, 4, 5])
        self.assertEqual(str(dat.A.unit), 'L/min')
        np.testing.assert_array_equal(dat.A.uncert, [0.05, 0.1, 0.15, 0.2, 0.25])
        for elemA, elemC in zip(dat.A, dat.C):
            self.assertFalse(elemC in elemA.covariance)
        np.testing.assert_array_equal(dat.C.value, [5, 6, 7, 8, 9])
        self.assertEqual(str(dat.C.unit), 'mA')
        np.testing.assert_array_equal(dat.C.uncert, [0.5, 0.6, 0.7, 0.8, 0.9])
        for elemA, elemC in zip(dat.A, dat.C):
            self.assertFalse(elemA in elemC.covariance)
        

    def testAppend(self):
        dat1 = sheetsFromFile(os.path.join(dataDir, 'data1.xlsx'), 'A-B')
        dat2 = sheetsFromFile(os.path.join(dataDir, 'data2.xlsx'), 'A-B')
        dat1.append(dat2)
        np.testing.assert_array_equal(dat1.A.value, [1, 2, 3, 4, 5, 1, 2, 3, 4, 5])
        self.assertEqual(str(dat1.A.unit), 'L/min')
        np.testing.assert_array_equal(dat1.A.uncert, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(dat1.B.value, [5, 6, 7, 8, 9, 5, 6, 7, 8, 9])
        self.assertEqual(str(dat1.B.unit), 'mA')
        np.testing.assert_array_equal(dat1.B.uncert, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0])

        dat4 = sheetsFromFile(os.path.join(dataDir, 'data4.xlsx'), 'A-B')
        dat5 = sheetsFromFile(os.path.join(dataDir, 'data5.xlsx'), 'B-C')
    
        with self.assertRaises(Exception) as context:
            dat4.append(dat5)
        self.assertTrue("You can only append sheets with the excact same measurements. The names did not match" in str(context.exception))

        dat3 = sheetsFromFile(os.path.join(dataDir, 'data3.xlsx'), 'A-B')
        dat4 = sheetsFromFile(os.path.join(dataDir, 'data4.xlsx'), 'A-B')
        with self.assertRaises(Exception) as context:
            dat3.append(dat4)
        self.assertTrue("You can not set an element of [1.0, 2.0, 3.0, 4.0, 5.0] [m] with [1.0, 2.0, 3.0, 4.0, 5.0] [L/min] as they do not have the same unit" in str(context.exception))

        dat2 = sheetsFromFile(os.path.join(dataDir, 'data2.xlsx'), 'A-B', 'C-D')
        dat4 = sheetsFromFile(os.path.join(dataDir, 'data4.xlsx'), 'A-B', 'C-D')
        dat2.append(dat4)
        np.testing.assert_array_equal(dat2.A.value, [1, 2, 3, 4, 5, 1, 2, 3, 4, 5])
        self.assertEqual(str(dat2.A.unit), 'L/min')
        np.testing.assert_array_equal(dat2.A.uncert, [0.05, 0.1, 0.15, 0.2, 0.25, 0.05**(1/2), 0.1**(1/2), 0.15**(1/2), 0.2**(1/2), 0.25**(1/2)])
        np.testing.assert_array_equal(dat2.B.value, [5, 6, 7, 8, 9, 5, 6, 7, 8, 9])
        self.assertEqual(str(dat2.B.unit), 'mA')
        np.testing.assert_array_equal(dat2.B.uncert, [0.5, 0.6, 0.7, 0.8, 0.9, 0.5**(1/2), 0.6**(1/2), 0.7**(1/2), 0.8**(1/2), 0.9**(1/2)])
        cov = np.array([0, 0, 0, 0, 0, 0.025, 0.06, 0.105, 0.16, 0.225]) / 1000 / 60 / 1000
        for i, (elemA, elemB) in enumerate(zip(dat2.A, dat2.B)):
            if elemB in elemA.covariance:
                self.assertAlmostEqual(elemA.covariance[elemB], cov[i])
                self.assertAlmostEqual(elemB.covariance[elemA], cov[i])
                
            
        dat2 = sheetsFromFile(os.path.join(dataDir, 'data2.xlsx'), 'A-B', 'C-D')
        dat4 = sheetsFromFile(os.path.join(dataDir, 'data4.xlsx'), 'A-B', 'C-D')
        dat4.append(dat2)
        np.testing.assert_array_equal(dat4.A.value, [1, 2, 3, 4, 5, 1, 2, 3, 4, 5])
        self.assertEqual(str(dat4.A.unit), 'L/min')
        np.testing.assert_array_equal(dat4.A.uncert, [0.05**(1/2), 0.1**(1/2), 0.15**(1/2), 0.2**(1/2), 0.25**(1/2), 0.05, 0.1, 0.15, 0.2, 0.25])
        np.testing.assert_array_equal(dat4.B.value, [5, 6, 7, 8, 9, 5, 6, 7, 8, 9])
        self.assertEqual(str(dat4.B.unit), 'mA')
        np.testing.assert_array_equal(dat4.B.uncert, [0.5**(1/2), 0.6**(1/2), 0.7**(1/2), 0.8**(1/2), 0.9**(1/2), 0.5, 0.6, 0.7, 0.8, 0.9])
        cov = np.array([0.025, 0.06, 0.105, 0.16, 0.225, 0, 0, 0, 0, 0]) / 1000 / 60 / 1000
        for i, (elemA, elemB) in enumerate(zip(dat4.A, dat4.B)):
            if elemB in elemA.covariance:
                self.assertAlmostEqual(elemA.covariance[elemB], cov[i])
                self.assertAlmostEqual(elemB.covariance[elemA], cov[i])
       
        dat4_1 = sheetsFromFile(os.path.join(dataDir, 'data4.xlsx'), 'A-B', 'C-D')
        dat4_2 = sheetsFromFile(os.path.join(dataDir, 'data4.xlsx'), 'A-B', 'C-D')
        dat4_1.append(dat4_2)
        np.testing.assert_array_equal(dat4_1.A.value, [1, 2, 3, 4, 5, 1, 2, 3, 4, 5])
        self.assertEqual(str(dat4_1.A.unit), 'L/min')
        np.testing.assert_array_equal(dat4_1.A.uncert, np.sqrt([0.05, 0.1, 0.15, 0.2, 0.25, 0.05, 0.1, 0.15, 0.2, 0.25]))
        np.testing.assert_array_equal(dat4_1.B.value, [5, 6, 7, 8, 9, 5, 6, 7, 8, 9])
        self.assertEqual(str(dat4_1.B.unit), 'mA')
        np.testing.assert_array_equal(dat4_1.B.uncert, np.sqrt([0.5, 0.6, 0.7, 0.8, 0.9, 0.5, 0.6, 0.7, 0.8, 0.9]))
        np.testing.assert_almost_equal([elemA.covariance[elemB] for elemA, elemB in zip(dat4_1.A, dat4_1.B)], np.array([0.025, 0.06, 0.105, 0.16, 0.225, 0.025, 0.06, 0.105, 0.16, 0.225]) / 1000 / 60 / 6000)
        np.testing.assert_almost_equal([elemB.covariance[elemA] for elemA, elemB in zip(dat4_1.A, dat4_1.B)], np.array([0.025, 0.06, 0.105, 0.16, 0.225, 0.025, 0.06, 0.105, 0.16, 0.225]) / 1000 / 60 / 6000)


        dat1 = sheetsFromFile(os.path.join(dataDir, 'data11.xlsx'), "A-B")
        dat2 = sheetsFromFile(os.path.join(dataDir, 'data11.xlsx'), "A-B")
        dat1.append(dat2)
        np.testing.assert_array_equal(dat1.A.value, [1,1])
        self.assertEqual(dat1.A.unit, 'm')
        np.testing.assert_array_equal(dat1.A.uncert, [0,0])
        np.testing.assert_array_equal(dat1.B.value, [2,2])
        self.assertEqual(dat1.B.unit, 'L')
        np.testing.assert_array_equal(dat1.B.uncert, [0,0])


        sheet1 = sheet()
        sheet1.a = variable(1,'m',0.1)
        sheet1.b = variable(1,'L',0.1)
        
        sheet2 = sheet()
        sheet2.a = variable(2,'m',0.2)
        sheet2.b = variable(2,'L',0.2)
        
        sheet1.append(sheet2)
        
        np.testing.assert_array_equal(sheet1.a.value, [1,2])
        self.assertEqual(sheet1.a.unit, 'm')
        np.testing.assert_array_equal(sheet1.a.uncert, [0.1, 0.2])
        np.testing.assert_array_equal(sheet1.b.value, [1,2])
        self.assertEqual(sheet1.b.unit, 'L')
        np.testing.assert_array_equal(sheet1.b.uncert, [0.1, 0.2])
        


    def testIndex(self):
        dat = sheetsFromFile(os.path.join(dataDir, 'data1.xlsx'), 'A-B')
        np.testing.assert_array_equal(dat.A.value, [1, 2, 3, 4, 5])
        self.assertEqual(str(dat.A.unit), 'L/min')
        np.testing.assert_array_equal(dat.A.uncert, [0, 0, 0, 0, 0])
        np.testing.assert_array_equal(dat.B.value, [5, 6, 7, 8, 9])
        self.assertEqual(str(dat.B.unit), 'mA')
        np.testing.assert_array_equal(dat.B.uncert, [0, 0, 0, 0, 0])

        dat = dat[0:3]
        np.testing.assert_array_equal(dat.A.value, [1, 2, 3])
        self.assertEqual(str(dat.A.unit), 'L/min')
        np.testing.assert_array_equal(dat.A.uncert, [0, 0, 0])
        np.testing.assert_array_equal(dat.B.value, [5, 6, 7])
        self.assertEqual(str(dat.B.unit), 'mA')
        np.testing.assert_array_equal(dat.B.uncert, [0, 0, 0])

    def testIterable(self):
        # xlsx file
        dat = sheetsFromFile(os.path.join(dataDir, 'data1.xlsx'), 'A-B')
        for i, meas in enumerate(dat):
            if i == 0:
                np.testing.assert_array_equal(meas.value, [1, 2, 3, 4, 5])
                self.assertEqual(str(meas.unit), 'L/min')
                np.testing.assert_array_equal(meas.uncert, [0, 0, 0, 0, 0])
            else:
                np.testing.assert_array_equal(meas.value, [5, 6, 7, 8, 9])
                self.assertEqual(str(meas.unit), 'mA')
                np.testing.assert_array_equal(meas.uncert, [0, 0, 0, 0, 0])

    def testNontypeInput(self):
        dat = sheetsFromFile(os.path.join(dataDir, 'data7.xlsx'), "A-F")
        for sh in dat:
            for elem in sh:
                self.assertEqual(elem.unit, '1')

    def testsSheets(self):
        sheet = sheetsFromFile(os.path.join(dataDir, 'data8.xlsx'), "A-B", sheets=0)
        self.assertTrue(hasattr(sheet, 'A'))
        self.assertTrue(hasattr(sheet, 'B'))
        np.testing.assert_array_equal(sheet.A.value, [1,2,3])
        self.assertEqual(sheet.A.unit, 'm')
        np.testing.assert_array_equal(sheet.B.value, [4,5,6])
        self.assertEqual(sheet.B.unit, 's')
        
        sheet = sheetsFromFile(os.path.join(dataDir, 'data8.xlsx'), "A-C", sheets=1)
        self.assertTrue(hasattr(sheet, 'C'))
        self.assertTrue(hasattr(sheet, 'D'))
        self.assertTrue(hasattr(sheet, 'E'))
        np.testing.assert_array_equal(sheet.C.value, [7,8,9,10,7,8,9,10])
        self.assertEqual(sheet.C.unit, 'Hz')
        np.testing.assert_array_equal(sheet.D.value, [11,12,13,14,11,12,13,14])
        self.assertEqual(sheet.D.unit, 'L')
        np.testing.assert_array_equal(sheet.E.value, [15,16,17,18,15,16,17,18])
        self.assertEqual(sheet.E.unit, 'C')
        
        sheets = sheetsFromFile(os.path.join(dataDir, 'data8.xlsx'), "A-B", sheets=[0,1])
        self.assertTrue(hasattr(sheets[0], 'A'))
        self.assertTrue(hasattr(sheets[0], 'B'))
        np.testing.assert_array_equal(sheets[0].A.value, [1,2,3])
        self.assertEqual(sheets[0].A.unit, 'm')
        np.testing.assert_array_equal(sheets[0].B.value, [4,5,6])
        self.assertEqual(sheets[0].B.unit, 's')
        self.assertTrue(hasattr(sheets[1], 'C'))
        self.assertTrue(hasattr(sheets[1], 'D'))
        self.assertFalse(hasattr(sheets[1], 'E'))
        np.testing.assert_array_equal(sheets[1].C.value, [7,8,9,10,7,8,9,10])
        self.assertEqual(sheets[1].C.unit, 'Hz')
        np.testing.assert_array_equal(sheets[1].D.value, [11,12,13,14,11,12,13,14])
        self.assertEqual(sheets[1].D.unit, 'L')
        
        sheets = sheetsFromFile(os.path.join(dataDir, 'data8.xlsx'), ["A-B", "A-C"], sheets=[0,1])
        self.assertTrue(hasattr(sheets[0], 'A'))
        self.assertTrue(hasattr(sheets[0], 'B'))
        np.testing.assert_array_equal(sheets[0].A.value, [1,2,3])
        self.assertEqual(sheets[0].A.unit, 'm')
        np.testing.assert_array_equal(sheets[0].B.value, [4,5,6])
        self.assertEqual(sheets[0].B.unit, 's')
        self.assertTrue(hasattr(sheets[1], 'C'))
        self.assertTrue(hasattr(sheets[1], 'D'))
        self.assertTrue(hasattr(sheets[1], 'E'))
        np.testing.assert_array_equal(sheets[1].C.value, [7,8,9,10,7,8,9,10])
        self.assertEqual(sheets[1].C.unit, 'Hz')
        np.testing.assert_array_equal(sheets[1].D.value, [11,12,13,14,11,12,13,14])
        self.assertEqual(sheets[1].D.unit, 'L')
        np.testing.assert_array_equal(sheets[1].E.value, [15,16,17,18,15,16,17,18])
        self.assertEqual(sheets[1].E.unit, 'C')
        
        
        
        sheets = sheetsFromFile(os.path.join(dataDir, 'data8.xlsx'), dataRange=["A-B", "A-C"], uncertRange=["E-F","E-G"], sheets=[0,1])
        self.assertTrue(hasattr(sheets[0], 'A'))
        self.assertTrue(hasattr(sheets[0], 'B'))
        np.testing.assert_array_equal(sheets[0].A.value, [1,2,3])
        np.testing.assert_array_equal(sheets[0].A.uncert, np.array([1,2,3]) / 100)
        self.assertEqual(sheets[0].A.unit, 'm')
        np.testing.assert_array_equal(sheets[0].B.value, [4,5,6])
        np.testing.assert_array_equal(sheets[0].B.uncert, np.array([4,5,6]) / 100)
        self.assertEqual(sheets[0].B.unit, 's')
        self.assertTrue(hasattr(sheets[1], 'C'))
        self.assertTrue(hasattr(sheets[1], 'D'))
        self.assertTrue(hasattr(sheets[1], 'E'))
        np.testing.assert_array_equal(sheets[1].C.value, [7,8,9,10,7,8,9,10])
        np.testing.assert_array_equal(sheets[1].C.uncert,  np.array([7,8,9,10,7,8,9,10])/100)
        self.assertEqual(sheets[1].C.unit, 'Hz')
        np.testing.assert_array_equal(sheets[1].D.value, [11,12,13,14,11,12,13,14])
        np.testing.assert_array_equal(sheets[1].D.uncert,  np.array([11,12,13,14,11,12,13,14])/100)
        self.assertEqual(sheets[1].D.unit, 'L')
        np.testing.assert_array_equal(sheets[1].E.value, [15,16,17,18,15,16,17,18])
        np.testing.assert_array_equal(sheets[1].E.uncert, np.array([15,16,17,18,15,16,17,18])/100)
        self.assertEqual(sheets[1].E.unit, 'C')
        
        sheetsFromFile(os.path.join(dataDir, 'data12.xls'), "D-CF", sheets=0)
        sheetsFromFile(os.path.join(dataDir, 'data12.xlsx'), "D-CF", sheets=0)
        
    def testLen(self):
        dat = sheetsFromFile(os.path.join(dataDir, 'data1.xlsx'), 'A-B')
        self.assertEqual(len(dat), 5)

        dat = dat[0:3]
        self.assertEqual(len(dat), 3)

    def testConvert(self):
        dat1 = sheetsFromFile(os.path.join(dataDir, 'data1.xlsx'), 'A-B')
        np.testing.assert_array_equal(dat1.A.value, [1, 2, 3, 4, 5])
        self.assertEqual(str(dat1.A.unit), 'L/min')
        np.testing.assert_array_equal(dat1.A.uncert, [0, 0, 0, 0, 0])
        np.testing.assert_array_equal(dat1.B.value, [5, 6, 7, 8, 9])
        self.assertEqual(str(dat1.B.unit), 'mA')
        np.testing.assert_array_equal(dat1.B.uncert, [0, 0, 0, 0, 0])

        self.assertEqual(dat1.A._unitObject.unitStrPretty, r'\frac{L}{min}')
        dat1.A.convert('m3/s')
        self.assertEqual(dat1.A._unitObject.unitStrPretty, r'\frac{m^{3}}{s}')
        
        
        
    def pop(self):

        dat = sheetsFromFile(os.path.join(dataDir, 'data1.xlsx'), 'A-B')
        dat.pop(0)
        np.testing.assert_array_equal(dat.A.value, [2, 3, 4, 5])
        self.assertEqual(str(dat.A.unit), 'L/min')
        np.testing.assert_array_equal(dat.A.uncert, [0, 0, 0, 0])
        np.testing.assert_array_equal(dat.B.value, [6, 7, 8, 9])
        self.assertEqual(str(dat.B.unit), 'mA')
        np.testing.assert_array_equal(dat.B.uncert, [0, 0, 0, 0])
        
        dat = sheetsFromFile(os.path.join(dataDir, 'data1.xlsx'), 'A-B')
        dat.pop(3)
        np.testing.assert_array_equal(dat.A.value, [1, 2, 3, 5])
        self.assertEqual(str(dat.A.unit), 'L/min')
        np.testing.assert_array_equal(dat.A.uncert, [0, 0, 0, 0])
        np.testing.assert_array_equal(dat.B.value, [5, 6, 7, 9])
        self.assertEqual(str(dat.B.unit), 'mA')
        np.testing.assert_array_equal(dat.B.uncert, [0, 0, 0, 0])
        
        dat.pop(2)
        np.testing.assert_array_equal(dat.A.value, [1, 2, 5])
        self.assertEqual(str(dat.A.unit), 'L/min')
        np.testing.assert_array_equal(dat.A.uncert, [0, 0, 0])
        np.testing.assert_array_equal(dat.B.value, [5, 6, 9])
        self.assertEqual(str(dat.B.unit), 'mA')
        np.testing.assert_array_equal(dat.B.uncert, [0, 0, 0])
        
    def testReadNAN(self):
        dat = sheetsFromFile(os.path.join(dataDir, 'data9.xls'), 'A-B')
        np.testing.assert_equal(dat.A.value, [np.nan, 1])
        self.assertEqual(dat.A.unit, '1')
        np.testing.assert_equal(dat.A.uncert, [0, 0])
        np.testing.assert_equal(dat.B.value, [np.nan, 2])
        self.assertEqual(dat.B.unit, '1')
        np.testing.assert_equal(dat.B.uncert, [0, 0])
        
        dat = sheetsFromFile(os.path.join(dataDir, 'data10.xlsx'), 'A-C')
        np.testing.assert_equal(dat.A.value, [np.nan])
        self.assertEqual(dat.A.unit, '1')
        np.testing.assert_equal(dat.A.uncert, [0])
        
        np.testing.assert_equal(dat.B.value, [np.nan])
        self.assertEqual(dat.B.unit, '1')
        np.testing.assert_equal(dat.B.uncert, [0])
        
        np.testing.assert_equal(dat.C.value, [1])
        self.assertEqual(dat.B.unit, '1')
        np.testing.assert_equal(dat.C.uncert, [0])
        
        with self.assertRaises(Exception) as context:
            dat = sheetsFromFile(os.path.join(dataDir, 'data10.xlsx'), 'A-B')
        self.assertTrue("There is no valid data in the data sheet" in str(context.exception))

    def testSaveCsv(self):
        import csv as csvModule
        import tempfile

        dat = sheetsFromFile(os.path.join(dataDir, 'data2.xlsx'), 'A-B', 'C-D')
        with tempfile.TemporaryDirectory() as outDir:
            path = os.path.join(outDir, 'out.csv')
            fileFromSheets(dat, path)
            with open(path, newline='', encoding='utf-8') as fh:
                rows = list(csvModule.reader(fh))
            ## the file contains a name row, a unit row and one row per data point
            self.assertEqual(len(rows), 2 + len(dat))
            self.assertEqual(len(rows[0]), 2)
            self.assertTrue(all('±' in cell for cell in rows[2]))

            ## the uncertainties can be excluded
            pathNoUncert = os.path.join(outDir, 'outNoUncert.csv')
            fileFromSheets(dat, pathNoUncert, showUncert=False)
            with open(pathNoUncert, newline='', encoding='utf-8') as fh:
                rowsNoUncert = list(csvModule.reader(fh))
            self.assertTrue(all('±' not in cell for cell in rowsNoUncert[2]))

            ## only a single sheet can be saved to a csv file
            with self.assertRaises(ValueError):
                fileFromSheets([dat, dat], os.path.join(outDir, 'multi.csv'))

            ## sheet names cannot be used with csv files
            with self.assertRaises(ValueError):
                fileFromSheets(dat, os.path.join(outDir, 'named.csv'), 'Name')

            ## unsupported extensions raise
            with self.assertRaises(ValueError):
                fileFromSheets(dat, os.path.join(outDir, 'out.pdf'))

    def testSaveSheet(self):

        import tempfile

        dat = sheetsFromFile(os.path.join(dataDir, 'data2.xlsx'), 'A-B', 'C-D')
        with tempfile.TemporaryDirectory() as outDir:
            fileFromSheets(dat, os.path.join(outDir, "data2_output.xlsx"), "Test Sheet Name")
            fileFromSheets(dat, os.path.join(outDir, "data2_output_NoUncert.xlsx"), "Test Sheet Name", showUncert = False)

            ## .xls files cannot be written as the xlwt package is unmaintained
            with self.assertRaises(ValueError) as context:
                fileFromSheets(dat, os.path.join(outDir, "data2_output.xls"), "Test Sheet Name")
            self.assertIn('Writing .xls files is no longer supported', str(context.exception))
        
        
        
        
if __name__ == '__main__':
    unittest.main()
