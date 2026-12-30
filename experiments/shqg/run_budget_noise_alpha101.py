#!/usr/bin/env python3
"""SHQG 4% sensitivity at common alpha=1.010. Reuse verified matched runs."""
import argparse, csv, hashlib, json, math, os, statistics, subprocess, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
import run_matched_4pct as m
import run_shqg as r

ROOT=r.ROOT
ALPHA=1.010
K=50
BUDGET=128
SCALE=2.2053
BUDGETS=(32,64,128,256)
SCALES=(1.10265,2.2053,4.4106)
RUNS=ROOT/'results_4pct_matched'/'seed_0_n5'
REPORT=ROOT/'results_budget_noise_alpha101'

def build_plan():
    plan={};panels=[]
    def add(method,b,sc,factor,x):
        # Numerical-only observations have no binary budget or binary noise.
        if method=='point_only': b,sc=BUDGET,SCALE
        a=SimpleNamespace(mode='global',coverage='4',methods=method,profile='full',
                          seed_start=0,seeds=5,cycles=3650,spinup=1460,ne=K,
                          inflation_table=None,inflation=ALPHA,alphas='all',
                          mc_samples=32,plan=False)
        for c in r.make_plan(a):
            c.update(profile='matched4',budget=b,binary_scale=sc)
            key=m.key(c)
            if key in plan: assert plan[key]==c
            plan[key]=c
            panels.append(dict(factor=factor,x=x,**{z:c[z] for z in m.KEYS}))
    for method in m.METHODS:
        for b in BUDGETS: add(method,b,SCALE,'budget',b)
        for sc in SCALES: add(method,BUDGET,sc,'noise',sc)
    assert len(plan)==125 and len(panels)==175
    return list(plan.values()),panels

def summarize(panels,good):
    groups={}
    for p in panels:
        groups.setdefault((p['factor'],p['x'],p['method']),[]).append(p)
    rows=[]
    for (factor,x,method),pp in groups.items():
        rr=[good[m.key(p)] for p in pp if m.key(p) in good]
        n=len(rr);complete=n==len(pp)
        row=dict(mode='global',coverage=4,nmember=K,inflation=ALPHA,
                 factor=factor,x=x,method=method,completed=n,expected=len(pp))
        for metric in m.METRICS:
            vals=[z[metric] for z in rr]
            row[metric+'_mean']=statistics.mean(vals) if complete else ''
            row[metric+'_sd']=statistics.stdev(vals) if complete and n>1 else ''
        # Matches the ratio-of-means convention used for the inflation sweep.
        row['spread_to_rmse_ratio_of_means']=(row['analysis_spread_mean']/row['analysis_rmse_mean']
              if complete and row['analysis_rmse_mean']>0 else '')
        rows.append(row)
    r.csvwrite(REPORT/'PER_SEED.csv',sorted(good.values(),key=m.key))
    r.csvwrite(REPORT/'SUMMARY.csv',rows)
    return rows
