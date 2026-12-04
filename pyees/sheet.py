from typing import Any, List
import numpy as np
from python_calamine import CalamineWorkbook
import xlwt
import openpyxl
import os.path
import re
import string
import csv
from .variable import variable, scalarVariable, arrayVariable, unit



def fileFromSheets(sheets, fileName: str, sheetNames: str | List[str] | None = None, showUncert: bool = True, prettyUnit: bool = False):
    """Export one or more sheets to an .xlsx or .xls file.

    Parameters
    ----------
    sheets : sheet or list of sheets
        The sheets to export. One worksheet is created per sheet.
    fileName : str
        The name of the file to create, including the extension.
    sheetNames : str or list of str, optional
        The names of the worksheets.
    showUncert : bool, optional
        Whether to include the uncertainties in the file. Defaults to True.
    prettyUnit : bool, optional
        Whether to print the units using unicode superscripts. Defaults to False.
    """
    if not isinstance(sheets, list):
        sheets = [sheets]
    if (sheetNames is not None):
        if not(isinstance(sheetNames, list)):
            sheetNames = [sheetNames]
    _fileFromSheets(sheets, fileName, sheetNames, showUncert, prettyUnit)

class _fileFromSheets():
    def __init__(self, sheets, fileName, sheetNames = None, showUncert = True, prettyUnit = False) -> None:
        
        self.fileName = fileName
        self.sheets = sheets
        self.sheetNames = sheetNames
        self.showUncert = showUncert
        self.prettyUnit = prettyUnit


        if (sheetNames is not None):
            if (len(sheetNames) != len(sheets)):
                raise ValueError('The length of the sheet names has to be equal to the length of the sheets')
        
        extension = os.path.splitext(fileName)[1]
        supportedExtensions = ['.xls', '.xlsx', '.csv', '.txt']
        if extension not in supportedExtensions:
            raise ValueError(f'The file extension is not supported. The supported extension are {supportedExtensions}')

        if extension == '.csv' or extension == ".txt":
            self.saveCsv()
            return

        if extension == '.xls':
            self.wb = xlwt.Workbook()                            
            
            def createSheet():
                return self.wb.add_sheet()
        
            def write(sheet, row, col, value):
                sheet.write(row, col, value)
            
            def getSheet(index, sheetName):

                name = f'Sheet {index + 1}'
                if (sheetName is not None):
                    name = sheetName

                return self.wb.add_sheet(name)

            
        elif extension == '.xlsx':
            self.wb = openpyxl.Workbook()
            
            def createSheet():
                return self.wb.create_sheet()
        
            def write(sheet, row, col, value):
                sheet.cell(row+1, col+1, value)
            
            def getSheet(index, sheetName):
                if index > 0:
                    worksheet = self.createSheet()
                else:
                    worksheet = self.wb.active
                if (sheetName is not None):
                    worksheet.title = sheetName
                return worksheet
            
        self.createSheet = createSheet
        self.write = write
        self.getSheet = getSheet
        
        self.saveSheets()
        
    def saveCsv(self):
        if len(self.sheets) != 1:
            raise ValueError("It is only possible to save a single sheet to a .csv file")
        if self.sheetNames is not None:
            raise ValueError("It is not possible to assign sheet names to a .csv file")


        self.sheet = self.sheets[0]
        n = len(self.sheet)

        names = []
        units = []
        datas = []
        unitObjects = []
        for objectName in dir(self.sheet):
            object = getattr(self.sheet, objectName)
            if isinstance(object, scalarVariable):
                meas = object

                names.append(objectName)
                if meas.unit == '1':
                    u = '-'
                else:
                    if self.prettyUnit:
                        u = f"${meas._unitObject.__str__(True)}$"
                    else:
                        u = meas.unit
                units.append(u)
                
                unitObjects.append(meas._unitObject)

                meas._unitObject = unit('')
                for elem in meas:
                    elem._unitObject = unit('')
            
        for i in range(n):
            dat = []
            for name in names:
                meas = getattr(self.sheet, name)
                
                if (self.showUncert):
                    string = str(meas[i])
                    string = string.replace(' +/- ', '±')
                    string = string.replace(' ', '')
                    dat.append(string)
                else:
                    string = str(meas[i])
                    dat.append(string)
            datas.append(dat)
        
        for name, u in zip(names, unitObjects):
            meas = getattr(self.sheet, name)
            meas._unitObject = u
            for elem in meas:
                elem._unitObject = u
      
        # Open the file in write mode
        with open(self.fileName, mode='w', newline='', encoding='utf-8') as file:
            # Create a csv.writer object
            writer = csv.writer(file)
            # Write data to the CSV file
            writer.writerow(names)
            writer.writerow(units)
            writer.writerows(datas)
            



    def saveSheets(self):
        
        for ii, sheet in enumerate(self.sheets):
            
            sheetName = None
            if (self.sheetNames is not None):
                sheetName = self.sheetNames[ii]
            worksheet = self.getSheet(ii, sheetName)

            col = 0
            for objectName in dir(sheet):
                object = getattr(sheet, objectName)
                if isinstance(object, scalarVariable):
                    meas = object
 
                    self.write(worksheet, 0, col, objectName)
                    if meas.unit == '1':
                        u = '-'
                    else:
                        if self.prettyUnit:
                            u = f"${meas._unitObject.__str__(True)}$"
                        else:
                            u = meas.unit
                    self.write(worksheet, 1, col, u)
                    
                    u = meas._unitObject
                    meas._unitObject = unit('')
                    for elem in meas:
                        elem._unitObject = unit('')
                    
                    if (self.showUncert):
                        for row, val in enumerate(meas):
                            string = str(val)
                            string = string.replace(' +/- ', '±\n')
                            self.write(worksheet, row + 2, col, string)
                    else:
                        for row, val in enumerate(meas.value):
                            string = str(val)
                            self.write(worksheet, row + 2, col, string)

                    meas._unitObject = u
                    for elem in meas:
                        elem._unitObject = u
                           
                    col += 1          
                         
        self.wb.save(self.fileName)
        
            
            
        
        
        

def sheetsFromFile(xlFile: str, dataRange: str | List[str], uncertRange: str | List[str] = None, sheets: int | List[int] = None):
    """Read sheets of variables from an .xls or .xlsx file.

    The first row of each column has to contain the variable name and the
    second row the unit. The remaining rows contain the values.

    Parameters
    ----------
    xlFile : str
        The path to the file to read.
    dataRange : str or list of str
        The columns with the data, e.g. 'A-B'. A list gives one range per sheet.
    uncertRange : str or list of str, optional
        The columns with the uncertainties of the data.
    sheets : int or list of int, optional
        The indexes of the worksheets to read. All sheets are read by default.

    Returns
    -------
    A sheet object, or a list of sheet objects if multiple sheets are read.
    Each variable is accessed as an attribute on the sheet, e.g. dat.A.
    """
    dat = _sheetsFromFile(xlFile, dataRange, uncertRange, sheets)
    if len(dat.dat) == 1:
        return dat.dat[0]
    return dat.dat


class _sheetsFromFile():

    def __init__(self, xlFile, dataRange, uncertRange=None, sheets = None) -> None:


        # check the extension
        extension = os.path.splitext(xlFile)[1]
        supportedExtensions = ['.xls', '.xlsx']
        if extension not in supportedExtensions:
            raise ValueError(f'The file extension is not supported. The supported extension are {supportedExtensions}')

        self.wb = CalamineWorkbook.from_path(xlFile)
        self.sheets = [self.wb.get_sheet_by_name(elem) for elem in self.wb.sheet_names]
        if sheets is not None:
            if not isinstance(sheets, list):
                sheets = [sheets]
            self.sheets = [elem for i,elem in enumerate(self.sheets) if i in sheets]
            
        if not isinstance(dataRange, list):
            dataRange = [dataRange] * len(self.sheets)
        if len(dataRange) != len(self.sheets):
            raise ValueError('The length of the input "dataRange" has to be equal to the length of the intput "sheets"')
        
        if uncertRange is not None:
            if not isinstance(uncertRange, list):
                uncertRange = [uncertRange] * len(self.sheets)
            if len(uncertRange) != len(self.sheets):
                raise ValueError('The length of the input "uncertRange" has to be equal to the length of the intput "sheets"')
        else:
            uncertRange = [None] * len(self.sheets)
            
        
        self.dataRanges = []
        self.uncertRanges = []
        
        self.dataStartCol = []
        self.dataEndCol = []
        self.uncertStartCol = []
        self.uncertEndCol = []    
        for i in range(len(self.sheets)):
            if '-' in dataRange[i]:
                index = dataRange[i].find('-')
                dataStartCol = dataRange[i][0:index]
                dataEndCol = dataRange[i][index + 1:]
            else:
                dataStartCol = dataRange[i]
                dataEndCol = dataStartCol

            if '-' in dataStartCol or '-' in dataEndCol:
                raise ValueError('The data range can only include a singly hyphen (-)')

            if uncertRange[i] is not None:
                if '-' in uncertRange[i]:
                    index = uncertRange[i].find('-')
                    uncertStartCol = uncertRange[i][0:index]
                    uncertEndCol = uncertRange[i][index + 1:]
                else:
                    uncertStartCol = uncertRange[i]
                    uncertEndCol = uncertStartCol

                if '-' in uncertStartCol or '-' in uncertEndCol:
                    raise ValueError('The data range can only include a singly hyphen (-)')
            else:
                uncertStartCol = None
                uncertEndCol = None

            dataStartCol = self.colToIndex(dataStartCol)
            dataEndCol = self.colToIndex(dataEndCol)
            uncertStartCol = self.colToIndex(uncertStartCol)
            uncertEndCol = self.colToIndex(uncertEndCol)
                                            
            self.dataRanges.append(range(dataStartCol, dataEndCol+1) if dataStartCol is not None else None)
            self.uncertRanges.append(range(uncertStartCol, uncertEndCol+1) if uncertStartCol is not None else None)
        
        # read the data
        self.readData()

    def colToIndex(self, col):
        if col is None:
            return None
        if not isinstance(col, str):
            raise ValueError('The column has to be a string')
        num = 0
        for c in col:
            if c in string.ascii_letters:
                num = num * 26 + (ord(c.upper()) - ord('A')) + 1
        return num - 1

    def formatHeaders(self, header):

        out = []
        for head in header:
            if head is None:
                out.append('')
                continue
            # remove symbols and replace with _
            head = re.sub(r'[^\w]', '_', head)
            
            # remove multiple consequtive _
            done = False
            while not done:
                head = head.replace('__', '_')
                if '__' not in head:
                    done = True
                         
            # add "_" to the begining of the name if the first letter is a digit
            if head[0].isnumeric():
                head = '_' + head

            # remove "_" if the last letter is "_"
            if head[-1] == "_" and len(head) != 1:
                head = head[0:-1]

            # add a number to the end of the unit if the unit exists
            if head not in out:
                out.append(head)
            else:
                i, imax, done = 1, 100, False
                while not done and i <= imax:
                    h = head + f'_{i+1}'
                    if h not in out:
                        out.append(h)
                        done = True
                    i += 1
                if not done:
                    raise ValueError(f'The header {head} could not be added to the sheet')
        return out

    def readData(self):
        self.dat = []

        # Looping over the sheets in the data file
        for ii, sh in enumerate(self.sheets):
            
            sheetData = sheet()
            
            workbook = sh.to_python(skip_empty_area=False)
                        
            dataRange = self.dataRanges[ii]
            uncertRange = self.uncertRanges[ii]
            nDataColoumns = len(dataRange)

            
            if uncertRange is not None:
                nUncertColoumns = len(uncertRange)
                if nDataColoumns != nUncertColoumns:
                    raise ValueError('The number of data columns does not match the number of uncertainty column')
                        
            ## get the headers and the units
            headers, units, workbook = workbook[0], workbook[1], workbook[2:]

            headers = [headers[i] for i in dataRange]
            units = [units[i] for i in dataRange]

            
            ## read the data
            data = []
            for i in dataRange:
                dat = [elem[i] for elem in workbook]

                indexNan = -1
                lastWasNan = False
                for ii in range(len(dat)):
                    if lastWasNan:
                        if dat[ii] != '':
                            lastWasNan = False
                            indexNan = -1
                    else:
                        if dat[ii] != '':
                            indexNan = ii  
                data.append(dat[0:indexNan+1])

            validData = False
            for dat in data:
                if dat:
                    validData = True
                    break
            if not validData:
                raise ValueError("There is no valid data in the data sheet")
            
            
            nData = max([len(d) for d in data])
            for i, d in enumerate(data):
                if len(d) != nData:
                    data[i] = [np.nan] * nData  

            uncertIsZero = uncertRange is None
            if uncertRange is not None:
                uncert = []
                for i in uncertRange:
                    unc = [elem[i] for elem in workbook]

                    indexNan = -1
                    lastWasNan = False
                    for ii in range(len(unc)):
                        if lastWasNan:
                            if unc[ii] != '':
                                lastWasNan = False
                                indexNan = -1
                        else:
                            if unc[ii] != '':
                                indexNan = ii  
                    uncert.append(unc[0:indexNan+1])
                    validUncert = False
                    for unc in uncert:
                        if unc:
                            validUncert = True
                            break
                    if not validUncert:
                        raise ValueError("There is no valid uncertainty in the data sheet")
                    
            if uncertIsZero:
                n = len(data)
                m = len(data[0])
                uncert = [[0] * m] * n     
              
            nUncert = len(uncert[0])
            for u in uncert:
                if len(u) != nUncert:
                    raise ValueError('The uncertainty columns does not have an equal length')



            if nData == nUncert:
                containsCovariace = False
            else:
                if nUncert == nData * nDataColoumns:
                    containsCovariace = True
                else:
                    raise ValueError('The number of rows in the uncertainty does not match the data')
                
            if not containsCovariace:
                variables = []
                for i in range(len(list(dataRange))):
                    dat, u, unc = data[i], units[i], uncert[i]
                    dat = [elem if isinstance(elem, float) or isinstance(elem, int) else np.nan for elem in dat]
                    unc = [elem if isinstance(elem, float) or isinstance(elem, int) else np.nan for elem in unc]
                    variables.append(variable(dat, u, unc))


            else:
                
                ## extract the covariance matricies of each setpoint
                uncert = np.array(uncert).transpose()
                covariances = []
                for i in range(nData):
                    covariances.append(uncert[(i) * nDataColoumns:(i+1) * nDataColoumns , : ])
                covariances = np.array(covariances)
                
                for cov in covariances:
                    for i in range(nDataColoumns):
                        for j in range(nDataColoumns):
                            if cov[i,j] != cov[j,i]:
                                raise ValueError("The covariances has to be symmetric")
                
                ## get the uncertainty as the diagonal of each covariance matrix
                uncert = []
                for i in range(len(list(dataRange))):
                    uncert.append(np.array([np.sqrt(cov[i,i]) for cov in covariances]))
                
                variables = [variable(data[i], units[i], uncert[i]) for i in range(len(list(dataRange)))]
                
                for i in range(nDataColoumns):
                    for j in range(nDataColoumns):
                        if i == j: continue
                        variables[i].addCovariance(variables[j], [float(elem) for elem in covariances[:,i,j]], str(variables[i]._unitObject * variables[j]._unitObject))

            for i in range(len(list(dataRange))):
                setattr(sheetData, headers[i], variables[i])

            

            self.dat.append(sheetData)



class sheet():
    """A collection of variables, typically read from a file with
    sheetsFromFile. The variables are accessed as attributes."""
    def __init__(self):
        pass

    def printContents(self):
        for key, item in self.__dict__.items():
            if isinstance(item, scalarVariable):
                print(key)

    def __getitem__(self, index):
        sh = sheet()
        for key, item in self.__dict__.items():
            if isinstance(item, scalarVariable):
                setattr(sh, key, item[index])
        return sh

    def __len__(self):
        
        for _, item in self.__dict__.items():
            if isinstance(item, scalarVariable):
                return len(item)
        raise 0

    def append(self, other):
        if not isinstance(other, sheet):
            raise ValueError('You can only append two sheets together')

        selfMeasurements = []
        selfMeasurementNames = []
        otherMeasurements = []
        otherMeasurementNames = []
        
        for key,item in self.__dict__.items():
            if isinstance(item,scalarVariable):
                selfMeasurementNames.append(key)
                selfMeasurements.append(item)

        for key,item in other.__dict__.items():
            if isinstance(item,scalarVariable):
                otherMeasurementNames.append(key)
                otherMeasurements.append(item)

        # Test if all names are the same
        for elem in selfMeasurementNames:
            if elem not in otherMeasurementNames:
                raise ValueError('You can only append sheets with the excact same measurements. The names did not match')

        for elem in otherMeasurementNames:
            if elem not in selfMeasurementNames:
                raise ValueError('You can only append sheets with the excact same measurements. The names did not match')

        # append the measurements from other to self
        for measurement, measurementName in zip(selfMeasurements, selfMeasurementNames):
            index = otherMeasurementNames.index(measurementName)
            measurement.append(otherMeasurements[index])    
        
    def __iter__(self):
        
        variables = []
        for _, item in self.__dict__.items():
            if isinstance(item, scalarVariable):
                variables.append(item)
        
        return iter(variables)
    
    def pop(self, index = -1):
        for key, item in self.__dict__.items():
            if isinstance(item, scalarVariable):
                item.pop(index)

    def __setattr__(self, name: str, value: Any) -> None:
        if not isinstance(value, scalarVariable):
            raise ValueError('You can only set variables as attributes to a sheet')
        
        if not hasattr(value, '__len__'):
            ## the variable is not an arrayVariable. It has to be to be an array variable
            value = arrayVariable(scalarVariables=[value])
        
        self.__dict__[name] = value
