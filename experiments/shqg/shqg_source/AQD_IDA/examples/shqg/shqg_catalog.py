"""Read only explicitly numeric, manually specified SHQG fixed-threshold catalogs.

This revision deliberately does not fit thresholds, run a model, or use quantiles.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def load_catalog(path):
    with np.load(Path(path),allow_pickle=False) as f:
        grid=np.asarray(f['thresholds'],dtype=np.float64)
        if 'variant_ids' not in f:
            raise ValueError('This experiment only accepts explicit fixed threshold catalogs (variant_ids required)')
        ids=np.asarray(f['variant_ids'],dtype=int)
        meta=json.loads(str(f['metadata_json']))
    if grid.ndim!=5 or grid.shape[0]!=2 or grid.shape[-1]!=len(ids):
        raise ValueError('Expected thresholds shaped [2,level,latitude,longitude,n_fixed_values]')
    if not np.isfinite(grid).all() or not np.all(np.diff(grid,axis=-1)>0):
        raise ValueError('Threshold values must be finite and strictly increasing')
    if meta.get('origin')!='manual_predefined' or meta.get('no_quantiles_or_simulation_used') is not True:
        raise ValueError('Not a manually specified fixed-threshold catalog')
    if not np.array_equal(ids,np.arange(len(ids))):
        raise ValueError('Invalid catalog variant IDs')
    return grid,meta
