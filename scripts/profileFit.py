import cProfile
import pstats
import io
import os
pr = cProfile.Profile()
from pyees.variable import variable
from pyees.sheet import sheetsFromFile
from pyees.fit import polFit

repoRoot = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data = sheetsFromFile(os.path.join(repoRoot, "tests", "data", "profileFitData.xls"), "A-G")
data.Time /= variable(1, 's')

pr.enable()
f = polFit(data.Time, data.t)
pr.disable()
print(f)

s = io.StringIO()
ps = pstats.Stats(pr, stream=s).sort_stats('tottime')
ps.print_stats()
with open('profileFit.txt', 'w+') as f:
    f.write(s.getvalue())
