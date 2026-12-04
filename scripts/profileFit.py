import cProfile
import pstats
import io
import os
pr = cProfile.Profile()
from pyees.variable import variable
from pyees.sheet import sheetsFromFile
from pyees.fit import pol_fit

repoRoot = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data = sheetsFromFile(os.path.join(repoRoot, "pyees", "testData", "profileFitData.xls"), "A-G")
data.Time /= variable(1, 's')

pr.enable()
f = pol_fit(data.Time, data.t)
pr.disable()
print(f)

s = io.StringIO()
ps = pstats.Stats(pr, stream=s).sort_stats('tottime')
ps.print_stats()
with open('profileFit.txt', 'w+') as f:
    f.write(s.getvalue())
