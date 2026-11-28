"""Regenerate a second independent range oracle; SciPy is a development dependency only.

Base R ptukey has material approximation errors at low df/large k (and k=2
can be checked against the exact t identity). Preserve the R fixture unchanged
as evidence; this separate oracle also exercises df=1, outside R ptukey's range.
"""
import json, math, pathlib
import scipy
from scipy.stats import studentized_range
ROOT=pathlib.Path(__file__).resolve().parent
source=json.loads((ROOT/'reference_extensions.json').read_text(encoding='utf-8'))
rows=[]
for z in source['ranges']:
    df=math.inf if z['df']=='inf' else z['df']
    rows.append(dict(z, r_probability=z['p'],p=float(studentized_range.cdf(z['q'],z['k'],df))))
for q in (.5,2,4,12):
    rows.append(dict(q=q,k=4,df=1,p=float(studentized_range.cdf(q,4,1))))
result=dict(reference='SciPy '+scipy.__version__,ranges=rows)
(ROOT/'reference_range_scipy.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print('SciPy independent studentized range reference:',scipy.__version__,len(rows),'cases')
