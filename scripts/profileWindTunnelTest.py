import cProfile
import io
import os
import pstats
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "windTunnelTest"))

pr = cProfile.Profile()
pr.enable()
import dataProcessing  # noqa: F401

pr.disable()


s = io.StringIO()
ps = pstats.Stats(pr, stream=s).sort_stats('tottime')
ps.print_stats(100)

with open('profileWindTunnelTest.txt', 'w+') as f:
    f.write(s.getvalue())
