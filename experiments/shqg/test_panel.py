"""Check all fixed targets and optionally integrate a few cycles in a temporary folder."""
from types import SimpleNamespace
from pathlib import Path
import sys, os, tempfile
import numpy as np
import run_shqg_both as main
from run_shqg_both import r
sys.path.insert(0,str(r.SCRIPT.parent))
from shqg_mixed import fixed_panel

def check():
    for b in (32,64,128,256):
        args=SimpleNamespace(binary_budget=b,lat_stride=4,lon_stride=4,nlev=3,fixed_catalog=list(range(9)),panel_size=768)
        q=fixed_panel(SimpleNamespace(u=np.empty((1,3,32,64))),args,0,0,dict(QueryBatch=lambda *x:x))
        rows=list(zip(*q[:4]))
        assert len(set(rows))==len(rows)==b and sum(q[0])==b//2
        for i,(wind,lev,lat,lon) in enumerate(rows):
            pos=i*128//b if b<=128 else i%128
            old=(pos+i//128)%6
            assert (lev,lat,lon)==(old//2,4*(pos//16),4*(pos%16))
            assert wind==((pos//4)%2 if b<128 else old%2)
        print('PASS: budget',b,'unique targets, u/v =',b//2,b//2)

def smoke():
    plan=main.build()[0]
    env=os.environ.copy()
    env.update(JAX_PLATFORMS='cpu',DASK_SCHEDULER='synchronous',
               PYTHONPATH=os.pathsep.join([str(r.ROOT),str(r.SRC),env.get('PYTHONPATH','')]))
    with tempfile.TemporaryDirectory() as td:
        for mode,method,b in [('global','fixed_threshold',32),('global','fixedsite_d',64),('local','catalog_a_ind',128),('global','catalog_d',128)]:
            c=next(v.copy() for v in plan if v['mode']==mode and v['method']==method and v['budget']==b and v['coverage']==4 and v['binary_scale']==2.2053)
            c.update(cycles=6,spinup=3,profile='smoke')
            folder=Path(td)/method
            try: row=r.worker(c,folder,env)
            except Exception:
                print((folder/'run.log').read_text(errors='replace')[-2500:])
                raise
            print('PASS:',mode,method,b,row['analysis_rmse'],flush=True)

if __name__=='__main__':
    check()
    if '--smoke' in sys.argv: smoke()
