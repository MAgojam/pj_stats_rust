"""Execute every supplied example with a real candidate native backend.

This validates script calculation and table payloads; Pj API/rendering tests are
separate and this harness deliberately does not claim desktop visual validation.
"""
import json,math,os,pathlib,runpy,sys,unittest
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,os.environ.get('PJ_NATIVE_PATH',str(ROOT/'dist/python')))
class Examples(unittest.TestCase):
    def test_examples(self):
        for path in sorted((ROOT/'examples').glob('*.py')):
            with self.subTest(script=path.name):
                calls=[]
                def table(rows,*args,**kwargs):
                    self.assertIsInstance(rows,list)
                    self.assertTrue(rows)
                    json.dumps(rows,allow_nan=True)
                    calls.append(kwargs.get('name','table'))
                dataset={'Response':[5+.3*i+.7*math.cos(i*.37)+math.sin(i*.91) for i in range(30)],
                         'Age':[float(i) for i in range(30)],
                         'Baseline':[math.cos(i*.37) for i in range(30)],
                         'Group':['ABC'[i//10] for i in range(30)]}
                runpy.run_path(str(path),run_name='__main__',init_globals={
                    'mzpjShowTable':table,'mzpjShowText':lambda *a,**k:None,
                    'mzpjShowPlotlyLine':lambda *a,**k:None,'data':dataset})
                self.assertTrue(calls)
if __name__=='__main__':unittest.main()
