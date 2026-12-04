import numpy as np
from odrpack import odr_fit
import warnings
import matplotlib.axes as axes
from matplotlib.patches import Ellipse
import plotly.graph_objects as go
from typing import List
import scipy.stats
from .variable import variable, arrayVariable, scalarVariable




from .singleVariableFit import _fit, splitPlotlyKeywordArguments, _checkPlotUnits


class _multi_variable_fit(_fit):
    def __init__(self, x : List[variable], y: variable, p0 : List[float] = None, useParameters : List[bool] | None = None):

        self._hasRun = False
        if p0 is None:
            p0 = [0] * self._nParameters
        if len(p0) != self._nParameters:
            raise ValueError(f'The input "p0" has to be None or have a length of {self._nParameters}')

        if useParameters is None:
            useParameters = [True] * self._nParameters   
        if len(useParameters) != self._nParameters:
            raise ValueError(f'The input "useParameters" has to have a length of {self._nParameters}')
        
        self.p0 = p0
        self.useParameters = useParameters

        if not isinstance(x, List):
            raise ValueError('The argument "x" has to be List of variables')

        for elem in x:
            if not isinstance(elem, arrayVariable):
                raise ValueError('The argument "x" has to be a list of variables')

        if not isinstance(y, arrayVariable):
            raise ValueError('The argument "y" has to be variables')


        self.yVal = y.value
        self.yUnit = y._unitObject
        self.yUncert = y.uncert
        self.xVal = [elem.value for elem in x]
        self.xUnit = [elem._unitObject for elem in x]
        self.xUncert = [elem.uncert for elem in x]
        
        


        indexesNotToUse = []
        for i in range(len(self.yVal)):
            if np.isnan(self.yVal[i]):
                indexesNotToUse.apd(i)
                continue
            if np.isnan(self.yUncert[i]):
                indexesNotToUse.append(i)
                continue

            for xValue, xUncert in zip(self.xVal, self.xUncert):

                if np.isnan(xValue[i]):
                    indexesNotToUse.append(i)
                    continue
                if np.isnan(xUncert[i]):
                    indexesNotToUse.append(i)
                    continue
         
        
        if indexesNotToUse:
            indexesToUse = [i for i in range(len(self.yVal)) if i not in indexesNotToUse]
            self.yVal = self.yVal[indexesToUse]
            self.yUncert = self.yUncert[indexesToUse]
            for i in range(len(self.xVal)):
                self.xVal[i] = self.xVal[i][indexesToUse]
                self.xUncert[i] = self.xUncert[i][indexesToUse]

        

        # uncertanties can not be 0
        self._sx = []
        for elem in self.xUncert:
            self._sx.append([e if e != 0 else 1e-10 for e in elem])
        self._sy = [elem if elem != 0 else 1e-10 for elem in self.yUncert]

        isAllSigmaZero = True
        for elem in self._sx + [self._sy]:
            for e in elem:
                if not e == 1e-10:
                    isAllSigmaZero = False
                    break
        

        self.xVal = np.array(self.xVal)
        self._sx = np.array(self._sx)
        self._sy = np.array(self._sy)

        # create the regression. x values without uncertainty are held fixed
        np.seterr('ignore')
        regression = odr_fit(
            lambda x, beta: self._func(beta, x),
            self.xVal, np.asarray(self.yVal), self.p0,
            weight_x = 1 / self._sx**2,
            weight_y = 1 / self._sy**2,
            fix_x = (np.array(self.xUncert) == 0),
        )


        
        ## determine p values
        self.pValues = []
        for i in range(len(regression.beta)):
            t = regression.beta[i] / np.sqrt(regression.cov_beta[i,i])
            df = len(self.xVal[0]) - self._nParameters
            p = scipy.stats.t.sf(np.abs(t), df) * 2
            self.pValues.append(p)

        ## create a list of coefficients
        self.coefficients = []
    
        units = self.getVariableUnits()
        for i in range(len(regression.beta)):
            var = variable(regression.beta[i], units[i], np.sqrt(regression.cov_beta[i,i]))
            self.coefficients.append(var)
        
        ## add the covariance between the coefficients
        for i in range(len(self.coefficients)):
            for j in range(len(self.coefficients)):
                if i == j:
                    continue
                self.coefficients[i].addCovariance(
                    var = self.coefficients[j],
                    covariance = regression.cov_beta[i,j],
                    unitStr = str(self.coefficients[i]._unitObject * self.coefficients[j]._unitObject)
                )

        # determine r-squared
        self.delta, self.epsilon = regression.delta, regression.eps
        
        delta = np.zeros(self.epsilon.shape)
        for i in range(len(self.delta)):
            delta[i] = np.sqrt(sum(self.delta[i,:]**2))
            
        residuals = ( np.sign(self.yVal-self._func(regression.beta, self.xVal)) * np.sqrt(delta**2 + self.epsilon**2) )
        
        ss_res = sum(residuals**2)
        ss_tot = sum((self.yVal - np.mean(self.yVal))**2)
        if ss_tot != 0:
            self.r_squared = variable(1 - (ss_res / ss_tot))
        else:
            self.r_squared = variable(1)
        

        n = sum([len(elem) for elem in self.xVal])
        if (n - self._nParameters - 1) > 0:
            self.r_squared_adjusted = variable(1 - (1 - self.r_squared.value**2) * (n - 1) / (n - self._nParameters - 1))
        else:
            self.r_squared_adjusted = variable(np.nan)
        
        if not isAllSigmaZero:
            self.chi_squared = sum(residuals**2)
        else:
            scale = [elem**2 for elem in self._sy]
            for i in range(len(scale)):
                for j in range(len(self.xVal)):
                    scale[i] += self._sx[j][i]**2
            scale = [elem ** (1/2) for elem in scale]
            self.chi_squared = sum([(r * s)**2 for r,s in zip(residuals, scale)])
        
        v = sum([len(elem) for elem in self.xVal]) - self._nParameters
        self.reduced_chi_squared = self.chi_squared / v
    
        out = []
        for i in range(len(self.yVal)):
            out.append(np.sqrt(sum([self.xUncert[j][i]**2 for j in range(len(self.xUncert))])))
        xUncert = out
        
        dx_star = ( xUncert*np.sqrt( ((self.yUncert*delta)**2) /
                ( (self.yUncert*delta)**2 + (xUncert*self.epsilon)**2 ) ) )
        dy_star = ( self.yUncert*np.sqrt( ((xUncert*self.epsilon)**2) /
                ( (self.yUncert*delta)**2 + (xUncert*self.epsilon)**2 ) ) )
        sigma_odr = np.sqrt(dx_star**2 + dy_star**2)
        self._residualY = variable(residuals, self.yUnit, sigma_odr) 
        self._hasRun = True

    def predict(self, x):
        return self._func(self.coefficients, x)

    def _checkUnits3D(self, ax, **kwargs):
        if isinstance(ax, axes.Axes):
            if hasattr(ax, '_pyees_xUnit'):
                if self.xUnit[0] != ax._pyees_xUnit[0]:
                    raise ValueError(f"The x unit of the fit ({self.xUnit[0]}) is not the same as the x unit of the graph ({ax._pyees_xUnit[0]})")
                
                if self.xUnit[1] != ax._pyees_xUnit[1]:
                    raise ValueError(f"The y unit of the fit ({self.xUnit[1]}) is not the same as the y unit of the graph ({ax._pyees_xUnit[1]})")
                
                if self.yUnit != ax._pyees_yUnit:
                    raise ValueError(f"The z unit of the fit ({self.yUnit}) is not the same as the z unit of the graph ({ax._pyees_yUnit})")
            else:
                setattr(ax, '_pyees_xUnit', self.xUnit)
                setattr(ax, '_pyees_yUnit', self.yUnit)
        elif isinstance(ax, go.Figure):
            ## the units are stored per subplot. A figure without subplots uses the key None
            if ax._has_subplots():
                if 'row' not in kwargs or 'col' not in kwargs:
                    raise ValueError('The figure is a plotly.graph_object.Figure that has subplots. The keyword arguments has to include both "row" and "col" ')
                key = (kwargs['row'], kwargs['col'])
            else:
                key = None

            if not hasattr(ax, '_pyees_units3d'):
                setattr(ax, '_pyees_units3d', {})

            if key in ax._pyees_units3d:
                graphXUnit, graphYUnit, graphZUnit = ax._pyees_units3d[key]
                if self.xUnit[0] != graphXUnit:
                    raise ValueError(f"The x unit of the fit ({self.xUnit[0]}) is not the same as the x unit of the graph ({graphXUnit})")
                if self.xUnit[1] != graphYUnit:
                    raise ValueError(f"The y unit of the fit ({self.xUnit[1]}) is not the same as the y unit of the graph ({graphYUnit})")
                if self.yUnit != graphZUnit:
                    raise ValueError(f"The z unit of the fit ({self.yUnit}) is not the same as the z unit of the graph ({graphZUnit})")
            else:
                ax._pyees_units3d[key] = (self.xUnit[0], self.xUnit[1], self.yUnit)
        else:
            raise ValueError('The axes has to be a matplotlib axes or a plotly graphs object')


    def _checkUnitsInPlane(self, ax, index, **kwargs):
        _checkPlotUnits(ax, self.xUnit[index], self.yUnit, kwargs)

    ## deprecated aliases kept for backwards compatibility
    def plotUncertantyInPlane(self, *args, **kwargs):
        warnings.warn("plotUncertantyInPlane is deprecated; use plotUncertaintyInPlane instead", DeprecationWarning, stacklevel=2)
        return self.plotUncertaintyInPlane(*args, **kwargs)

    def plotUncertantyOfInputsInPlane(self, *args, **kwargs):
        warnings.warn("plotUncertantyOfInputsInPlane is deprecated; use plotUncertaintyOfInputsInPlane instead", DeprecationWarning, stacklevel=2)
        return self.plotUncertaintyOfInputsInPlane(*args, **kwargs)

    def plotUncertanty3D(self, *args, **kwargs):
        warnings.warn("plotUncertanty3D is deprecated; use plotUncertainty3D instead", DeprecationWarning, stacklevel=2)
        return self.plotUncertainty3D(*args, **kwargs)


    def scatterInPlane(self, ax, index, showUncert=True, **kwargs):
        self._checkUnitsInPlane(ax, index, **kwargs)

        if all(self.xUncert[index] == 0) and all(self.yUncert == 0):
            showUncert = False


        if isinstance(ax, axes.Axes):
            # scatter
            if showUncert:
                return ax.errorbar(self.xVal[index], self.yVal, xerr=self.xUncert[index], yerr=self.yUncert, linestyle='', **kwargs)
            else:
                return ax.scatter(self.xVal[index], self.yVal, **kwargs)
        elif isinstance(ax, go.Figure):

            kwargs, addTraceKwargs = splitPlotlyKeywordArguments(ax, kwargs)
            
            if showUncert:
                ax.add_trace(
                    go.Scatter(
                        x = self.xVal[index],
                        y = self.yVal,
                        error_x = dict(array = self.xUncert[index]),
                        error_y = dict(array = self.yUncert),
                        mode = 'markers',
                        **kwargs),
                    **addTraceKwargs
                    )
            else:
                ax.add_trace(
                    go.Scatter(x = self.xVal[index], y = self.yVal, mode = 'markers', **kwargs),
                    **addTraceKwargs
                    )
        else:
            raise ValueError('The axes has to be a matplotlib axes or a plotly graphs object')
        
    def scatterNormalizedResidualsInPlane(self, ax, index, **kwargs):
        self._checkUnitsInPlane(ax, index, **kwargs)
        np.seterr('ignore')
        scale = variable(np.array([1 / ((elemX**2 + elemY**2)**(1/2)) for elemX, elemY in zip(self._sx[index], self._sy)]))
        normRes = scale * self._residualY
        np.seterr('warn')
        
        if isinstance(ax, axes.Axes):
            if 'label' not in kwargs:
                kwargs['label'] = 'Normalized residuals'
            return ax.errorbar(self.xVal[index], normRes.value, xerr=self.xUncert[index], yerr=normRes.uncert, **kwargs)
        elif isinstance(ax, go.Figure):

            kwargs, addTraceKwargs = splitPlotlyKeywordArguments(ax, kwargs)
            if 'name' not in kwargs:
                kwargs['name'] = 'Normalized residuals'
            ax.add_trace(
                go.Scatter(
                    x = self.xVal[index],
                    y = normRes.value,
                    error_x = dict(array = self.xUncert[index]),
                    error_y = dict(array = normRes.uncert),
                    mode = 'markers',
                    **kwargs),
                    **addTraceKwargs
                )
        else:
            raise ValueError('The axes has to be a matplotlib axes or a plotly graphs object')

    def scatterResidualsInPlane(self, ax, index, **kwargs):
        self._checkUnitsInPlane(ax, index, **kwargs)
        if isinstance(ax, axes.Axes):
            if 'label' not in kwargs:
                kwargs['label'] = 'Residuals'
            return ax.errorbar(self.xVal[index], self._residualY.value, xerr=self.xUncert[index], yerr=self._residualY.uncert, linestyle='', **kwargs)
        elif isinstance(ax, go.Figure):

            kwargs, addTraceKwargs = splitPlotlyKeywordArguments(ax, kwargs)
            if 'name' not in kwargs:
                kwargs['name'] = 'Residuals'
            ax.add_trace(
                go.Scatter(
                    x = self.xVal[index],
                    y = self._residualY.value,
                    error_x = dict(array = self.xUncert[index]),
                    error_y = dict(array = self._residualY.uncert),
                    mode = 'markers',
                    **kwargs),
                    **addTraceKwargs
                )
        else:
            raise ValueError('The axes has to be a matplotlib axes or a plotly graphs object')

    def plotDataInPlane(self, ax, index, **kwargs):
        self._checkUnitsInPlane(ax, index, **kwargs)
        if isinstance(ax, axes.Axes):
            if 'label' not in kwargs:
                kwargs['label'] = 'Data'
            return ax.plot(self.xVal[index], self.yVal, **kwargs)
        elif isinstance(ax, go.Figure):

            kwargs, addTraceKwargs = splitPlotlyKeywordArguments(ax, kwargs)
            if 'name' not in kwargs:
                kwargs['name'] = 'Data'
            ax.add_trace(
                go.Scatter(
                    x = self.xVal[index],
                    y = self.yVal,
                    mode = 'lines',
                    **kwargs),
                    **addTraceKwargs
                )
        else:
            raise ValueError('The axes has to be a matplotlib axes or a plotly graphs object')

    def plotUncertaintyInPlane(self, ax, index, x = None, **kwargs):
        self._checkUnitsInPlane(ax, index, **kwargs)
        if x is None:
            x = []
            for i in range(len(self.xVal)):
                if i != index:
                    x.append(variable([np.mean(self.xVal[i])] * 100, self.xUnit[i]))
                else:
                    x.append(variable(np.linspace(np.min(self.xVal[i]), np.max(self.xVal[i]), 100), self.xUnit[i]))
        else:
            if not isinstance(x, List):
                raise ValueError('The argument "x" has to be List of variables')

            for i, elem in enumerate(x):
                if i == index:
                    if not isinstance(elem, arrayVariable):
                        raise ValueError('The argument "x" has to be a list of variables')
                else:
                    if not isinstance(elem, scalarVariable):
                        raise ValueError('The argument "x" has to be a list of variables')    
        y = self.predict(x)
        y = list(y.value + y.uncert) + [np.nan] + list(y.value - y.uncert)
        x = list(x[index].value) + [np.nan] + list(x[index].value)
        
        if isinstance(ax, axes.Axes):
            return ax.plot(x, y, **kwargs)
        elif isinstance(ax, go.Figure):

            kwargs, addTraceKwargs = splitPlotlyKeywordArguments(ax, kwargs)
                                            
            
            ax.add_trace(
                go.Scatter(
                    x = x,
                    y = y,
                    mode = 'lines',
                    **kwargs),
                    **addTraceKwargs
                )
        else:
            raise ValueError('The axes has to be a matplotlib axes or a plotly graphs object')

    def plotResidualsInPlane(self, ax, index, **kwargs):    
        self._checkUnitsInPlane(ax, index, **kwargs)
        x = []
        y = []
        for i in range(len(self.xVal[index])):
            
            x += [self.xVal[index][i], self.xVal[index][i] + self.delta[index][i], np.nan]
            y += [self.yVal[i], self.yVal[i] + self.epsilon[i], np.nan]
        


        if isinstance(ax, axes.Axes):
            if 'label' not in kwargs:
                kwargs['label'] = self.__str__()
            return ax.plot(x, y, **kwargs)
        elif isinstance(ax, go.Figure):

            kwargs, addTraceKwargs = splitPlotlyKeywordArguments(ax, kwargs)
            
            if 'name' not in kwargs:
                kwargs['name'] = self.__str__()
                                
            ax.add_trace(
                go.Scatter(
                    x = x,
                    y = y,
                    mode = 'lines',
                    **kwargs),
                    **addTraceKwargs
                )
        else:
            raise ValueError('The axes has to be a matplotlib axes or a plotly graphs object')
      
    def plotInPlane(self, ax, index, x=None, **kwargs):
        self._checkUnitsInPlane(ax, index, **kwargs)
        if x is None:
            x = []
            for i in range(len(self.xVal)):
                if i != index:
                    x.append(variable([np.mean(self.xVal[i])] * 100, self.xUnit[i]))
                else:
                    x.append(variable(np.linspace(np.min(self.xVal[i]), np.max(self.xVal[i]), 100), self.xUnit[i]))
        else:
            if not isinstance(x, List):
                raise ValueError('The argument "x" has to be List of variables')

            for i, elem in enumerate(x):
                if i == index:
                    if not isinstance(elem, arrayVariable):
                        raise ValueError('The argument "x" has to be a list of variables')
                else:
                    if not isinstance(elem, scalarVariable):
                        raise ValueError('The argument "x" has to be a list of variables')
                    
        y = self.predict(x).value
        x = x[index].value
        
        if isinstance(ax, axes.Axes):
            if 'label' not in kwargs:
                kwargs['label'] = self.__str__()
            return ax.plot(x, y, **kwargs)
        elif isinstance(ax, go.Figure):

            kwargs, addTraceKwargs = splitPlotlyKeywordArguments(ax, kwargs)
            
            if 'name' not in kwargs:
                kwargs['name'] = self.__str__()
                                
            ax.add_trace(
                go.Scatter(
                    x = x,
                    y = y,
                    mode = 'lines',
                    **kwargs),
                    **addTraceKwargs
                )
        else:
            raise ValueError('The axes has to be a matplotlib axes or a plotly graphs object')
                    
    def addUnitToLabels(self, ax, index, **kwargs):
        self.addUnitToXLabel(ax, index, **kwargs)
        self.addUnitToYLabel(ax, **kwargs)

    def addUnitToLabels3D(self, ax, **kwargs):
        self.addUnitToXLabel3D(ax, **kwargs)
        self.addUnitToYLabel3D(ax, **kwargs)
        self.addUnitToZLabel3D(ax, **kwargs)
        

    
    def addUnitToXLabel3D(self, ax, **kwargs):
        self._checkUnits3D(ax, **kwargs)
        if isinstance(ax, axes.Axes):
            xLabel = ax.get_xlabel()
            if xLabel:
                xLabel += ' '
            xLabel += rf'$\left[{self.xUnit[0].__str__(pretty=True)}\right]$'
            ax.set_xlabel(xLabel)
        elif isinstance(ax, go.Figure):
            
            if ax._has_subplots():
                
                _, kwargs = splitPlotlyKeywordArguments(ax, kwargs)
                
                subplot = ax.get_subplot(kwargs['row'], kwargs['col'])
                xLabel = subplot.xaxis.title.text
                if xLabel is None:
                    xLabel = str(self.xUnit[0])
                else:
                    xLabel = f'{xLabel} [{str(self.xUnit[0])}]'
                subplot.xaxis.title.text = xLabel      
                
            else:
                xLabel = ax.layout.scene.xaxis.title.text
                if xLabel is None:
                    xLabel = str(self.xUnit[0])
                else:
                    xLabel = f'{xLabel} [{str(self.xUnit[0])}]'
                ax.layout.scene.xaxis.title.text = xLabel        
        else:
            raise ValueError('The axes has to be a matplotlib axes or a plotly graphs object')


    def addUnitToYLabel3D(self, ax, **kwargs):
        self._checkUnits3D(ax, **kwargs)
        if isinstance(ax, axes.Axes):
            yLabel = ax.get_ylabel()
            if yLabel:
                yLabel += ' '
            yLabel += rf'$\left[{self.xUnit[1].__str__(pretty=True)}\right]$'
            ax.set_ylabel(yLabel)
        elif isinstance(ax, go.Figure):
            
            if ax._has_subplots():
                
                _, kwargs = splitPlotlyKeywordArguments(ax, kwargs)
                
                subplot = ax.get_subplot(kwargs['row'], kwargs['col'])
                yLabel = subplot.yaxis.title.text
                if yLabel is None:
                    yLabel = str(self.xUnit[1])
                else:
                    yLabel = f'{yLabel} [{str(self.xUnit[1])}]'
                subplot.yaxis.title = yLabel      
                
            else:
                yLabel = ax.layout.scene.yaxis.title.text
                if yLabel is None:
                    yLabel = str(self.xUnit[1])
                else:
                    yLabel = f'{yLabel} [{str(self.xUnit[1])}]'
                ax.layout.scene.yaxis.title = yLabel            
        
        else:
            raise ValueError('The axes has to be a matplotlib axes or a plotly graphs object')



    def addUnitToZLabel3D(self, ax, **kwargs):
        self._checkUnits3D(ax, **kwargs)
        if isinstance(ax, axes.Axes):
            zLabel = ax.get_zlabel()
            if zLabel:
                zLabel += ' '
            zLabel += rf'$\left[{self.yUnit.__str__(pretty=True)}\right]$'
            ax.set_zlabel(zLabel)
        
        elif isinstance(ax, go.Figure):
            
            if ax._has_subplots():
                _, kwargs = splitPlotlyKeywordArguments(ax, kwargs)
                
                subplot = ax.get_subplot(kwargs['row'], kwargs['col'])
                zLabel = subplot.zaxis.title.text
                if zLabel is None:
                    zLabel = str(self.yUnit)
                else:
                    zLabel = f'{zLabel} [{str(self.yUnit)}]'
                subplot.zaxis.title = zLabel
        
            else:
                zLabel = ax.layout.scene.zaxis.title.text
                if zLabel is None:
                    zLabel = str(self.yUnit)
                else:
                    zLabel = f'{zLabel} [{str(self.yUnit)}]'
                ax.layout.scene.zaxis.title = zLabel
        
        else:
            raise ValueError('The axes has to be a matplotlib axes or a plotly graphs object')


    def addUnitToXLabel(self, ax, index, **kwargs):
        self._checkUnitsInPlane(ax, index, **kwargs)
        if isinstance(ax, axes.Axes):
            xLabel = ax.get_xlabel()
            if xLabel:
                xLabel += ' '
            xLabel += rf'$\left[{self.xUnit[index].__str__(pretty=True)}\right]$'
            ax.set_xlabel(xLabel)
        elif isinstance(ax, go.Figure):
            
            if ax._has_subplots():
                
                _, kwargs = splitPlotlyKeywordArguments(ax, kwargs)
                
                subplot = ax.get_subplot(kwargs['row'], kwargs['col'])
                xLabel = subplot.xaxis.title.text
                if xLabel is None:
                    xLabel = rf'$\left[{self.xUnit[index].__str__(pretty=True)}\right]$'
                else:
                    xLabel = rf'$\text{{{xLabel}}} \left[{self.xUnit[index].__str__(pretty=True)}\right]$'
                subplot.xaxis.title = xLabel      
                
            else:
                xLabel = ax.layout.xaxis.title.text
                if xLabel is None:
                    xLabel = rf'$\left[{self.xUnit[index].__str__(pretty=True)}\right]$'
                else:
                    xLabel = rf'$\text{{{xLabel}}} \left[{self.xUnit[index].__str__(pretty=True)}\right]$'
                ax.update_xaxes(title = xLabel)            
        
        else:
            raise ValueError('The axes has to be a matplotlib axes or a plotly graphs object')


    def plotUncertaintyOfInputsInPlane(self, ax, index, n = 100, **kwargs):
                
            xUncert = np.interp(np.linspace(0, len(self.xUncert[index])-1, n), range(len(self.xUncert[index])), self.xUncert[index])
            yUncert = np.interp(np.linspace(0, len(self.yUncert)-1, n), range(len(self.yUncert)), self.yUncert)
            xValue = np.interp(np.linspace(0, len(self.xVal[index])-1, n), range(len(self.xVal[index])), self.xVal[index])
            yValue = np.interp(np.linspace(0, len(self.yVal)-1, n), range(len(self.yVal)), self.yVal)
            
            for i in range(n):
                ax.add_patch(Ellipse((xValue[i], yValue[i]), 2*xUncert[i], 2*yUncert[i], **kwargs))
                if 'label' in kwargs: kwargs['label'] = None

    def plot3D(self, ax, x=None,  n = 100, **kwargs):
        
        self._checkUnits3D(ax, **kwargs)
        if (len(self.xVal) != 2):
            raise ValueError('You do not have exactly two independent variable. Therefore you cannot plot the data in 3D')
        
        if x is None:
            x = []
            for i in range(len(self.xVal)):
                x.append(variable(np.linspace(np.min(self.xVal[i]), np.max(self.xVal[i]), n), self.xUnit[i]))
        else:
            if not isinstance(x, List):
                raise ValueError('The argument "x" has to be List of variables')

            for i, elem in enumerate(x):
                if not isinstance(elem, arrayVariable):
                    raise ValueError('The argument "x" has to be a list of variables')


        x, y = np.meshgrid(x[0], x[1])
        z = []
        for i in range(len(x)):
            z.append(self.predict([x[i], y[i]]).value)
        
        x = [elem.value for elem in x]
        y = [elem.value for elem in y]

        z = np.array(z)        

        if isinstance(ax, axes.Axes):
            if 'label' not in kwargs:
                kwargs['label'] = self.__str__()
            return ax.plot_surface(x, y, z, **kwargs)
        elif isinstance(ax, go.Figure):

            if 'name' not in kwargs:
                kwargs['name'] = self.__str__()

            if 'color' in kwargs:
                if 'colorscale' in kwargs:
                    raise ValueError("You cannot specify both the color and the color scale")
                if 'showscale' in kwargs:
                    raise ValueError("You cannot show the color scale if you have specified a specific color")
                
                kwargs['colorscale'] = [kwargs['color'],kwargs['color']]
                kwargs['showscale'] = False
                del kwargs['color']

            ax.add_surface(
                x = x,
                y = y,
                z = z,
                **kwargs    
                )
        else:
            raise ValueError('The axes has to be a matplotlib axes or a plotly graphs object')
           

    def plotUncertainty3D(self, ax, x=None, n=100, **kwargs):
        
        self._checkUnits3D(ax, **kwargs)
        if (len(self.xVal) != 2):
            raise ValueError('You do not have exactly two independent variable. Therefore you cannot plot the data in 3D')
        
        if x is None:
            x = []
            for i in range(len(self.xVal)):
                x.append(variable(np.linspace(np.min(self.xVal[i]), np.max(self.xVal[i]), n), self.xUnit[i]))
        else:
            if not isinstance(x, List):
                raise ValueError('The argument "x" has to be List of variables')

            for i, elem in enumerate(x):
                if not isinstance(elem, arrayVariable):
                    raise ValueError('The argument "x" has to be a list of variables')


        x, y = np.meshgrid(x[0], x[1])
        zUpper = []
        zLower = []
        for i in range(len(x)):
            elem = self.predict([x[i], y[i]])

            zUpper.append(elem.value + elem.uncert)
            zLower.append(elem.value - elem.uncert)
        
        x = [elem.value for elem in x]
        y = [elem.value for elem in y]

        n = len(x[0])

        x = x + [[np.nan] * n] + x
        y = y + [[np.nan] * n] + y
        z = zUpper + [[np.nan] * n] + zLower

        x = np.array(x)
        y = np.array(y)
        z = np.array(z)
  

        if isinstance(ax, axes.Axes):
            if 'label' not in kwargs:
                kwargs['label'] = self.__str__()
            return ax.plot_surface(x, y, z, **kwargs)
        elif isinstance(ax, go.Figure):

            if 'name' not in kwargs:
                kwargs['name'] = self.__str__()

            if 'color' in kwargs:
                if 'colorscale' in kwargs:
                    raise ValueError("You cannot specify both the color and the color scale")
                if 'showscale' in kwargs:
                    raise ValueError("You cannot show the color scale if you have specified a specific color")
                
                kwargs['colorscale'] = [kwargs['color'],kwargs['color']]
                kwargs['showscale'] = False
                del kwargs['color']

            ax.add_surface(
                x = x,
                y = y,
                z = z,
                **kwargs    
                )
        else:
            raise ValueError('The axes has to be a matplotlib axes or a plotly graphs object')

    def scatter3D(self, ax, showUncert = True, **kwargs):
        
        self._checkUnits3D(ax, **kwargs)
            

        if (len(self.xVal) != 2):
            raise ValueError('You do not have exactly two independent variable. Therefore you cannot plot the data in 3D')

        if all(self.xUncert[0] == 0) and all(self.xUncert[1] == 0) and all(self.yUncert == 0):
            showUncert = False

        if isinstance(ax, axes.Axes):
            # scatter
            if showUncert:
                return ax.errorbar(self.xVal[0], self.xVal[1], self.yVal, xerr=self.xUncert[0], yerr=self.xUncert[1], zerr=self.yUncert, linestyle='', **kwargs)
            else:
                return ax.scatter(self.xVal[0], self.xVal[1], self.yVal, **kwargs)
        elif isinstance(ax, go.Figure):

            kwargs, addTraceKwargs = splitPlotlyKeywordArguments(ax, kwargs)
        
            if showUncert:
                ax.add_trace(
                    go.Scatter3d(
                        x = self.xVal[0],
                        y = self.xVal[1],
                        z = self.yVal,
                        error_x = dict(array = self.xUncert[0]),
                        error_y = dict(array = self.xUncert[1]),
                        error_z = dict(array = self.yUncert),
                        mode = 'markers',
                        **kwargs),
                    **addTraceKwargs
                    )
            else:
                ax.add_trace(
                    go.Scatter3d(x = self.xVal[0], y = self.xVal[1], z = self.yVal, mode = 'markers', **kwargs),
                    **addTraceKwargs
                    )
        else:
            raise ValueError('The axes has to be a matplotlib axes or a plotly graphs object')
        
    def plotResiduals3D(self, ax, **kwargs):    

        self._checkUnits3D(ax, **kwargs)
        if (len(self.xVal) != 2):
            raise ValueError('You do not have exactly two independent variable. Therefore you cannot plot the data in 3D')

        x = []
        y = []
        z = []
        for i in range(len(self.xVal[0])):
            
            x += [self.xVal[0][i], self.xVal[0][i] + self.delta[0][i], np.nan]
            y += [self.xVal[1][i], self.xVal[1][i] + self.delta[1][i], np.nan]
            z += [self.yVal[i], self.yVal[i] + self.epsilon[i], np.nan]
        


        if isinstance(ax, axes.Axes):
            if 'label' not in kwargs:
                kwargs['label'] = self.__str__()
            return ax.plot(x, y, z, **kwargs)
        elif isinstance(ax, go.Figure):

            if 'name' not in kwargs:
                kwargs['name'] = self.__str__()

            if 'color' in kwargs:
                if 'colorscale' in kwargs:
                    raise ValueError("You cannot specify both the color and the color scale")
                if 'showscale' in kwargs:
                    raise ValueError("You cannot show the color scale if you have specified a specific color")
                
                kwargs['colorscale'] = [kwargs['color'],kwargs['color']]
                kwargs['showscale'] = False
                del kwargs['color']

            ax.add_surface(
                x = x,
                y = y,
                z = z,
                **kwargs    
                )
        else:
            raise ValueError('The axes has to be a matplotlib axes or a plotly graphs object')
    

class multiVariableLinFit(_multi_variable_fit):
    """Create a linear fit of multiple independent variables and easily plot the regression.

    Parameters
    ----------
    x : list of variables
        The independent variables.
    y : variable
        The dependent variable.
    p0 : list of floats, optional
        Initial guess of the fit parameters.
    useParameters : list of bools, optional
        Which parameters to include in the fit.
    """
    
    def __init__(self, x, y, p0 = None, useParameters = None):
        
        self._nParameters = len(x) + 1

        super().__init__(x, y, p0, useParameters)

    def getVariableUnits(self):
        out = []
        for i in range(len(self.xUnit)):
            out.append(self.yUnit / self.xUnit[i])
        out.append(self.yUnit)
        return out
    
    def _func(self, B, X):
        
        B = self.getOnlyUsedTerms(X, B)
        out = 0
        for i in range(len(B)-1):
            out += B[i] * X[i]
        out += B[-1]
        return out

    def func_name(self):
        B = [elem.__str__(pretty=True) for elem in self.coefficients]
        
        out = ""
        for i in range(len(B)-1):
            if out:
                out += " + "
            out += fr"a_{i+1}\cdot x_{i+1}"
        if out:
            out += " + "
        out += fr"a_{len(B)}"

        for i in range(len(B)):
            out += fr"\quad a_{i+1}={B[i]}"

        return out


def createNewMultiVariableFitClass(func, funcNameFunc, getVariableUnitsFunc, nParameters: int):
    """Create a new multi variable fit class from a fitting function.

    Parameters
    ----------
    func : Callable
        The fitting function: func(coefficients, x) -> y, where x is a list of variables.
    funcNameFunc : Callable
        Returns a string representation of the fit: funcNameFunc(coefficients) -> str.
    getVariableUnitsFunc : Callable
        Returns the units of the coefficients: getVariableUnitsFunc(xUnit, yUnit) -> List[str].
    nParameters : int
        The number of coefficients of the fitting function.

    Returns
    -------
    A fit class that is initialized with the data: newFit(x, y).
    """
    
    class newFit(_multi_variable_fit):
        
        def __init__(self, x : variable, y: variable, p0 : List[float] | None = None, useParameters : List[bool] | None = None):
            
            self.getVariableUnitsFunc = getVariableUnitsFunc
            self._func = func
            self.func_nameFunc = funcNameFunc
            self._nParameters = nParameters
            
            _multi_variable_fit.__init__(self, x, y, p0=p0, useParameters = useParameters)

        def _func(self,B,x):
            return self.func(B,x)

        def func_name(self):
            return self.func_nameFunc(self.coefficients)
        
        def getVariableUnits(self):
            return self.getVariableUnitsFunc(self.xUnit, self.yUnit)

    return newFit



def crateNewMultiVariableFitClass(func, funcNameFunc, getVariableUnitsFunc, nParameters):
    """Deprecated alias of createNewMultiVariableFitClass, kept for backwards compatibility."""
    warnings.warn("crateNewMultiVariableFitClass is deprecated; use createNewMultiVariableFitClass instead", DeprecationWarning, stacklevel=2)
    return createNewMultiVariableFitClass(func, funcNameFunc, getVariableUnitsFunc, nParameters)
