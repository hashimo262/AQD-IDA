#!/usr/bin/env python3
"""Reproducible SHQG launcher. No automatic dependency installations or parameter tuning."""
from pathlib import Path
import argparse, concurrent.futures as cf, csv, hashlib, json, math, os, shutil, subprocess, sys, time
from datetime import datetime
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'shqg_source/AQD_IDA'
SCRIPT=SRC/'examples/shqg/shqg_mixed.py'
CAT=ROOT/'fixed_u_m10_30_v_m10_10_N9.npz'
METHODS=['point_only','fixed_threshold','fixedsite_d','catalog_a_ind','catalog_a_joint','catalog_d']
COVERAGES={1:61,4:246,16:983,32:1966}
ALPHAS=[1.00,1.01,1.02,1.03,1.04,1.06]
VERSION='SHQG_SECTION3_WIND_V1'

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def source_digest():
    h=hashlib.sha256()
    for p in sorted([ROOT/'aqd_design.py',CAT,Path(__file__).resolve()]+list(SRC.rglob('*.py'))):
        h.update(p.relative_to(ROOT).as_posix().encode());h.update(p.read_bytes())
    return h.hexdigest()

def atomic_json(p,d):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2,sort_keys=True),encoding='utf8');tmp.replace(p)

def csvwrite(p, rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    tmp=p.with_suffix('.csv.tmp')
    with tmp.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    tmp.replace(p)

def parse_list(value, default, allowed, cast=str):
    if value=='all' or value is None:return list(default)
    vals=list(dict.fromkeys(cast(x.strip()) for x in value.split(',')))
    if not vals or any(x not in allowed for x in vals):raise ValueError('Invalid selection: '+value)
    return vals

def make_plan(args):
    modes=parse_list(args.mode,['global','local'],['global','local'])
    coverage=parse_list(args.coverage,[16] if args.profile in ('smoke','pilot','ensemble') else [1,16] if args.profile=='tune' else list(COVERAGES),COVERAGES,int)
    methods=parse_list(args.methods, METHODS if args.methods=='all' or args.profile not in ('tune','ensemble') else ['point_only','catalog_d'],METHODS)
    seeds=list(range(200,202)) if args.profile in ('tune','ensemble') else [0] if args.profile in ('smoke','pilot') else list(range(5))
    if args.seed_start is not None or args.seeds is not None:
        first=seeds[0] if args.seed_start is None else args.seed_start
        seeds=list(range(first,first+(args.seeds if args.seeds is not None else len(seeds))))
    cycles={'smoke':2,'pilot':20,'tune':200,'ensemble':200,'full':3650}[args.profile]
    spin=2 if args.profile=='smoke' else 1460
    if args.cycles is not None:cycles=args.cycles
    if args.spinup is not None:spin=args.spinup
    if cycles<2 or spin<0 or not seeds:raise ValueError('cycles >=2; nonempty seeds; spinup >=0')
    table=json.loads(Path(args.inflation_table).read_text(encoding='utf8')) if args.inflation_table else {}
    if args.profile in ('tune','ensemble'):
        alphas=parse_list(args.alphas,ALPHAS,[float(x) for x in args.alphas.split(',')] if args.alphas!='all' else ALPHAS,float)
        if any(a<=0 or not math.isfinite(a) for a in alphas):raise ValueError('positive finite inflation required')
    else:alphas=None
    plan=[]
    for mode in modes:
        ne=50 if mode=='global' else 20
        if args.profile=='ensemble':ne=20 if mode=='global' else 50
        if args.ne is not None:ne=args.ne
        if ne<2:raise ValueError('Ne >= 2')
        for cov in coverage:
            for method in methods:
                if alphas is not None: aa=alphas
                else:
                    key=f'{mode}/{ne}/{cov}/{method}'
                    val=table.get(key,args.inflation)
                    if val is None:
                        if args.profile=='full' and not args.plan:raise ValueError(f'Explicit inflation required for {key}; use --inflation or --inflation-table')
                        val=1.02  # smoke/pilot and plan preview only
                    aa=[float(val)]
                for alpha in aa:
                    if not math.isfinite(alpha) or alpha<=0:raise ValueError('positive finite inflation required')
                    for seed in seeds:
                        plan.append(dict(version=VERSION,profile=args.profile,mode=mode,coverage=cov,point_count=COVERAGES[cov],method=method,seed=seed,nmember=ne,inflation=alpha,cycles=cycles,spinup=spin,budget=128,point_scale=2.2053,binary_scale=2.2053,local_radius_km=4000 if mode=='local' else 0,tile_lat=8,tile_lon=8,mc_samples=args.mc_samples,T=21,Tgrid=31,nlev=3,dt=21600,lat_stride=4,lon_stride=4,catalog_sha256=digest(CAT),source_sha256=source_digest() if not plan else plan[0]['source_sha256'],candidate_targets=768,full_catalogue=6912,fixed_reference=0.,a_loss='wind',noise='logistic',point_layout='nested_unique',initial_noise=1e-6,truth_noise=1e-7,one_per_target=True))
    return plan

def folder_for(root,c):
    a=format(c['inflation'],'.12g')
    return root/c['mode']/f"coverage_{c['coverage']}_Ne{c['nmember']}"/c['method']/f"alpha_{a}"/f"seed_{c['seed']}"

def check(folder,c):
    try:
        if json.loads((folder/'launcher.json').read_text(encoding='utf8'))!=c:return None
        config=json.loads((folder/'config.json').read_text(encoding='utf8'))
        for key,value in {'cycles':c['cycles'],'spinup_steps':c['spinup'],'nmember':c['nmember'],'point_count':c['point_count'],'point_layout':'nested_unique','point_scale':c['point_scale'],'binary_scale':c['binary_scale'],'binary_budget':c['budget'],'inflation':c['inflation'],'localization_radius_km':c['local_radius_km'],'local_tile_lat':c['tile_lat'],'local_tile_lon':c['tile_lon'],'a_loss':'wind','seed_start':c['seed'],'seeds':1,'methods':c['method'],'mc_samples':c['mc_samples'],'exact_limit':0,'T':21,'Tgrid':31,'nlev':3,'dt':21600,'panel_size':768,'max_candidates':6912,'fixed_reference':0.,'allow_multiple_per_site':False,'catalog_sha256':c['catalog_sha256'],'lat_stride':4,'lon_stride':4,'init_noise':1e-6,'truth_noise':1e-7,'version':'AQD_SHQG_SECTION3_WIND_V1'}.items():
            if config.get(key)!=value:return None
        with (folder/'per_seed.csv').open(newline='',encoding='utf8') as f: rows=list(csv.DictReader(f))
        if len(rows)!=1:return None
        row=rows[0]
        if row['method']!=c['method'] or int(row['seed'])!=c['seed'] or int(row['stable'])!=1 or int(row['cycles_completed'])!=c['cycles']:return None
        fields=['analysis_rmse','forecast_rmse','analysis_spread','forecast_spread','selection_ms']
        if any(not math.isfinite(float(row[k])) for k in fields):return None
        with (folder/f"trace_{c['method']}_seed{c['seed']}.csv").open(newline='',encoding='utf8') as f: trace=list(csv.DictReader(f))
        if len(trace)!=c['cycles'] or any(int(r['cycle'])!=i or r['method']!=c['method'] or int(r['seed'])!=c['seed'] or any(not math.isfinite(float(r[k])) for k in fields) for i,r in enumerate(trace)):return None
        n=0 if c['method']=='point_only' else c['budget']
        if any(int(r['n_binary'])!=n or int(r['unique_sites'])!=n for r in trace):return None
        if c['method'].startswith('catalog_') and any(int(r['candidate_count'])!=6912 for r in trace):return None
        last=trace[c['cycles']//2:]
        for k in fields:
            if not math.isclose(sum(float(r[k]) for r in last)/len(last),float(row[k]),rel_tol=1e-9,abs_tol=1e-10):return None
        return dict(c,**{k:float(row[k]) for k in fields},stable=1,cycles_completed=c['cycles'],spread_rmse=float(row['analysis_spread'])/float(row['analysis_rmse']) if float(row['analysis_rmse'])>0 else float('nan'))
    except (OSError,ValueError,KeyError,TypeError,ZeroDivisionError):return None

def command(c,folder):
    return [sys.executable,'-u',str(SCRIPT),'--cycles',str(c['cycles']),'--spinup-steps',str(c['spinup']),'--dawindow','1','--nmember',str(c['nmember']),'--point-count',str(c['point_count']),'--point-layout','nested_unique','--binary-budget',str(c['budget']),'--point-scale','2.2053','--binary-scale',str(c['binary_scale']),'--inflation',str(c['inflation']),'--catalog-file',str(CAT),'--lat-stride','4','--lon-stride','4','--panel-size','768','--max-candidates','6912','--localization-radius-km',str(c['local_radius_km']),'--local-tile-lat','8','--local-tile-lon','8','--a-loss','wind','--fixed-reference','0','--seeds','1','--seed-start',str(c['seed']),'--methods',c['method'],'--mc-samples',str(c['mc_samples']),'--exact-limit','0','--T','21','--Tgrid','31','--nlev','3','--dt','21600','--init-noise','1e-6','--truth-noise','1e-7','--newton-iter','30','--grad-tol','1e-7','--newton-gap-tol','1e-12','--checkpoint-every','20','--output',str(folder)]

def worker(c,folder,env):
    folder.parent.mkdir(parents=True,exist_ok=True)
    if folder.exists():
        old=folder/'launcher.json'
        if not old.exists() or json.loads(old.read_text(encoding='utf8'))!=c:raise RuntimeError('Incompatible directory; use a different output: '+str(folder))
        backup=folder.with_name(folder.name+'.incomplete.'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        folder.rename(backup)
    folder.mkdir();atomic_json(folder/'launcher.json',c)
    cmd=command(c,folder);atomic_json(folder/'command.json',cmd)
    with (folder/'run.log').open('w',encoding='utf8') as f:
        p=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
    row=check(folder,c)
    if p.returncode!=0 or row is None:raise RuntimeError('FAILED: '+str(folder/'run.log'))
    return row

def summarize(root,plan,rows):
    import statistics as st
    keys=['mode','coverage','nmember','method','inflation']
    groups={}
    for c in plan:groups.setdefault(tuple(c[k] for k in keys),[0,[]])[0]+=1
    for r in rows:groups[tuple(r[k] for k in keys)][1].append(r)
    summary=[]
    for k,(n,rr) in groups.items():
        d=dict(zip(keys,k));d.update(completed=len(rr),expected=n)
        for name in ['analysis_rmse','forecast_rmse','analysis_spread','forecast_spread','spread_rmse','selection_ms']:
            vals=[r[name] for r in rr];d[name+'_mean']=st.mean(vals) if vals and len(rr)==n else '';d[name+'_sd']=st.stdev(vals) if len(vals)>1 and len(rr)==n else ''
        d['spread_to_rmse_ratio_of_means']=d['analysis_spread_mean']/d['analysis_rmse_mean'] if d['analysis_rmse_mean'] else ''
        summary.append(d)
    csvwrite(root/'PER_SEED.csv',rows);csvwrite(root/'SUMMARY.csv',summary)

