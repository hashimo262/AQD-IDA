#!/usr/bin/env python3
"""SHQG 4%: reproduce manuscript baseline, then one-factor sensitivity."""
import argparse, csv, json, math, os, statistics, subprocess, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
import run_shqg as r

ROOT=r.ROOT
METHODS=['point_only','fixed_threshold','fixedsite_d','catalog_a_ind','catalog_d']
NAMES=['Numerical only','Fixed targets, fixed thresholds','Fixed targets, adaptive thresholds','AQD-A-ind','AQD-D']
KEYS=['mode','nmember','method','inflation','budget','binary_scale','seed']
METRICS=['analysis_rmse','analysis_spread','forecast_rmse','forecast_spread','spread_rmse','selection_ms']
def key(c): return tuple(c[k] for k in KEYS)
def folder(root,c):
    return root/'runs'/c['mode']/f"K{c['nmember']}"/c['method']/f"alpha_{c['inflation']}_B{c['budget']}_sigma{c['binary_scale']}"/f"seed_{c['seed']}"
def gather(plan,root):
    good={}; pending=[]
    for c in plan:
        p=folder(root,c)
        if (p/'launcher.json').exists():
            old=json.loads((p/'launcher.json').read_text(encoding='utf8'))
            if old!=c:raise RuntimeError('Incompatible case; do not overwrite: '+str(p))
        rr=r.check(p,c)
        if rr is None:pending.append(c)
        else:good[key(c)]=rr
    return good,pending

