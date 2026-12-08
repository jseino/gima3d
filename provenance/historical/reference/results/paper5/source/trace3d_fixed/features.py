"""全consumerに共通する、列選択前の9情報群。"""
from dataclasses import asdict
from collections import defaultdict
from itertools import combinations
import math
import numpy as np
from . import formulas as f
from .common_input import validated_mol
from .molecule import Molecule

GROUPS=('base_even','global','fixed_polarity','bond_polarity','graph3d','angles','polar_joint3','torsion_even_odd','gasteiger')

def fit_basis(molecules):
    """呼出側が訓練IDを検証する。距離・角度だけをfitし、未使用の位相fitを行わない。"""
    molecules=list(molecules)
    if not molecules:raise ValueError('基底構築の訓練入力がありません。')
    distances=[];cosines=[];cutoff=4.5
    for molecule in molecules:
        if not isinstance(molecule,Molecule):raise TypeError('共通Moleculeが必要です。')
        xyz=molecule.coordinates
        for i in range(len(xyz)):
            near=[]
            for j in range(len(xyz)):
                if i==j:continue
                r=float(np.linalg.norm(xyz[j]-xyz[i]))
                if r<=cutoff:distances.append(r);near.append(j)
            for j,k in combinations(near,2):cosines.append(f._cos_angle(xyz[j]-xyz[i],xyz[k]-xyz[i]))
    rc=f._quantile_centers(distances,6,(.7,cutoff));ac=f._quantile_centers(cosines,5,(-1.,1.))
    cfg=f.BasisConfig(radial_centers=tuple(map(float,rc)),radial_width=max(.08,f._median_gap(rc)*.65),
        angular_centers=tuple(map(float,ac)),angular_width=max(.08,f._median_gap(ac)*.65),
        cutoff=cutoff,max_topological_shell=4,include_chirality=False,include_torsions=False)
    return asdict(cfg)

def _functions():
    return {'global':f.make_global_moment_features,'fixed_polarity':f.make_fixed_polarity_features,
        'bond_polarity':f.make_bond_polarity_function(True),'graph3d':f.make_graph3d_statistics_function(4),
        'angles':f.make_legendre_angle_function(),'polar_joint3':f.make_polar_joint3_function(4),
        'torsion_even_odd':f.make_polar_torsion_function(3),'gasteiger':f.make_gasteiger_moment_features}

def raw_features(molecule,basis):
    if not isinstance(molecule,Molecule):raise TypeError('共通Moleculeが必要です。')
    cfg=f.BasisConfig(**basis)
    if cfg.include_chirality or cfg.include_torsions or cfg.cutoff!=4.5 or cfg.max_topological_shell!=4:
        raise ValueError('基底設定が固定した9群定義と一致しません。')
    values=defaultdict(list);engine=f.Trace3DDescriptor(cfg)
    for s in molecule.members:
        validated_mol(s);base=defaultdict(list)
        for term in engine._contributions(s):
            if not math.isfinite(term.value):raise ValueError('局所幾何に非有限値があります。')
            base[term.feature].append(term.value)
        for key,terms in base.items():values['base_even::'+key].append(math.fsum(terms))
        for group,function in _functions().items():
            for key,value in function(s).items():
                if not math.isfinite(value):raise ValueError('記述子に非有限値があります: '+group+'::'+key)
                values[group+'::'+key].append(float(value))
    n=len(molecule.members)
    return {key:math.fsum(v)/n for key,v in values.items()}

def mirror_sign(key):
    return -1 if key.startswith('torsion_even_odd::') and '|weighted_sin' in key else 1

def compare_raw(reference,observed,mirror=False,rtol=1e-10,atol=1e-10):
    rtol,atol=float(rtol),float(atol)
    if not math.isfinite(rtol) or not math.isfinite(atol) or rtol<0 or atol<0:
        raise ValueError('不変性検査の許容誤差は有限の非負値が必要です。')
    keys=set(reference)|set(observed);bad=[];maxdelta=0.;maxnorm=0.
    for key in keys:
        expected=float(reference.get(key,0))*(mirror_sign(key) if mirror else 1)
        actual=float(observed.get(key,0))
        if not math.isfinite(expected) or not math.isfinite(actual):
            raise ValueError('不変性検査に非有限値があります。')
        delta=abs(expected-actual);allowed=atol+rtol*max(abs(expected),abs(actual))
        if not math.isfinite(allowed):raise ValueError('不変性検査の許容幅が非有限です。')
        norm=delta/allowed if allowed>0 else (0. if delta==0 else float('inf'))
        maxdelta=max(maxdelta,delta);maxnorm=max(maxnorm,norm)
        if norm>1:bad.append({'feature':key,'expected':expected,'observed':actual,'absolute_error':delta,'normalized_error':norm})
    bad.sort(key=lambda x:(-x['normalized_error'],x['feature']))
    return {'passed':not bad,'n_keys':len(keys),'n_failed':len(bad),'max_abs_difference':maxdelta,
        'max_normalized_error':maxnorm,'worst':bad[:10],'rtol':rtol,'atol':atol}
