"""比較記述子の採用仕様。原法に基づく変更をidentityへ明記する。

予測とstressは必ずこの同じEngineを呼ぶ。訓練列選択・標準化は別処理で
訓練集合だけから決める。非有限値の補完や分子除外は行わない。
"""
from __future__ import annotations
import copy
import hashlib
from importlib.metadata import version
from pathlib import Path
import numpy as np

VERSION = 'GIMA3D_external_features_resolved_1.1.0'
METHODS = ('SOAP', 'MBTR', 'HDAD', 'MBDF', 'RDKit-All', 'RDKit-FP+2D')
SPECIES = ('H', 'C', 'N', 'O', 'F')
DISPLAY_NAMES = {
    'SOAP': 'SOAP (polynomial, inner average)',
    'MBTR': 'MBTR (k2+k3)',
    'HDAD': 'HDAD (adapted)',
    'MBDF': 'MBDF (author implementation, six functionals)',
    'RDKit-All': 'RDKit FP+2D+3D (stable subset)',
    'RDKit-FP+2D': 'RDKit FP+2D',
}
SOAP_SETTINGS = dict(species=list(SPECIES), periodic=False, r_cut=4.5, n_max=4,
                     l_max=3, sigma=.3, rbf='polynomial', average='inner',
                     sparse=False, dtype='float64')
MBTR_COMMON = dict(species=list(SPECIES), periodic=False,
    weighting={'function':'exp','scale':.5,'threshold':1e-3},
    normalization='n_atoms', sparse=False, dtype='float64')
MBTR2_SETTINGS = dict(MBTR_COMMON, geometry={'function':'inverse_distance'},
                     grid={'min':0.,'max':2.,'n':60,'sigma':.05})
MBTR3_SETTINGS = dict(MBTR_COMMON, geometry={'function':'cosine'},
                     grid={'min':-1.,'max':1.,'n':40,'sigma':.08})


def _molecule(value, coords=None):
    from gima3d_fixed.molecule import Molecule
    molecule = value if isinstance(value,Molecule) else Molecule.from_dict(
        value['molecule'] if 'molecule' in value else value)
    return molecule if coords is None else molecule.with_coordinates(np.asarray(coords,dtype=np.float64))


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Engine:
    """固定した生列を返す。原法の完全再現を暗黙に主張しない。"""
    def __init__(self,method):
        if method not in METHODS: raise ValueError('未知の比較記述子: '+str(method))
        self.method = method
        self.names=[]; self.groups=[]; self.parity=[]; self.stages={}
        self.settings={}; self.adapter=None; self.schema_extra={}
        if method in ('SOAP','MBTR'):
            from dscribe.descriptors import SOAP,MBTR
            self.versions={name:version(name) for name in ('dscribe','ase')}
            if self.versions!={'dscribe':'2.1.2','ase':'3.25.0'}:
                raise ValueError('比較記述子には固定したDScribe 2.1.2 / ASE 3.25.0が必要です。')
            if method=='SOAP':
                self.soap=SOAP(**copy.deepcopy(SOAP_SETTINGS))
                self._columns([f'SOAP_{i}' for i in range(self.soap.get_number_of_features())],'soap')
                self.settings={'parameters':copy.deepcopy(SOAP_SETTINGS),
                    'original_method':'SOAP partial power spectrum; original polynomial radial basis',
                    'study_choices':['inner averaging over all atom centers for a fixed molecular vector',
                                     'finite basis and cutoff chosen for this common comparison',
                                     'common XGBoost and ResidualMLP learners instead of original SOAP kernel'],
                    'changes_from_previous_unreleased_code':['GTO to polynomial radial basis','float32 to float64 output'],
                    'original_benchmark_reproduced':False}
            else:
                self.mbtr2=MBTR(**copy.deepcopy(MBTR2_SETTINGS)); self.mbtr3=MBTR(**copy.deepcopy(MBTR3_SETTINGS))
                self._columns([f'MBTR2_{i}' for i in range(self.mbtr2.get_number_of_features())],'mbtr_2body')
                self.stages['MBTR-k2']=list(range(len(self.names)))
                self._columns([f'MBTR3_{i}' for i in range(self.mbtr3.get_number_of_features())],'mbtr_3body')
                self.settings={'k2':copy.deepcopy(MBTR2_SETTINGS),'k3':copy.deepcopy(MBTR3_SETTINGS),
                    'original_method':'MBTR using DScribe implementation',
                    'study_choices':['k2+k3 only','specified grids, weighting and n_atoms normalization',
                                     'common XGBoost and ResidualMLP learners'],
                    'changes_from_previous_unreleased_code':['float32 to float64 output'],
                    'original_benchmark_reproduced':False}
        elif method in ('HDAD','MBDF'):
            if method=='HDAD': import gima3d_hdad as adapter
            else: import gima3d_mbdf as adapter
            self.adapter=adapter
            schema=adapter.schema()
            self.names=list(schema['names']);self.groups=list(schema['groups']);self.parity=list(schema['parity'])
            self.stages=copy.deepcopy(schema['stages']);self.settings=adapter.identity()
            self.versions={'numpy':np.__version__}
            if method=='MBDF': self.versions['numba']=version('numba')
        else:
            from gima3d_rdkit import RDKitEngine
            self.adapter=RDKitEngine(method)
            schema=self.adapter.schema()
            self.names=list(schema['names']);self.groups=list(schema['groups']);self.parity=list(schema['parity'])
            self.stages=copy.deepcopy(schema['stages']);self.settings=self.adapter.identity()
            self.versions=copy.deepcopy(self.adapter.versions)
        self.stages[method]=list(range(len(self.names)))
        if len(set(self.names))!=len(self.names) or not len(self.names):
            raise ValueError('比較記述子の列名が空または重複しています。')
        if len(self.names)!=len(self.groups) or len(self.names)!=len(self.parity):
            raise ValueError('比較記述子のschemaの長さが一致しません。')

    def _columns(self,names,group):
        self.names.extend(names);self.groups.extend([group]*len(names));self.parity.extend([1]*len(names))

    def schema(self):
        return {'method':self.method,'display_name':DISPLAY_NAMES[self.method],
            'names':list(self.names),'groups':list(self.groups),'parity':list(self.parity),
            'stages':copy.deepcopy(self.stages),'raw_n_features':len(self.names),
            'raw_quantization_step':self.quantization_steps().tolist()}

    def numeric_tolerance(self):
        if self.adapter is not None and hasattr(self.adapter,'numeric_tolerance'):
            return copy.deepcopy(self.adapter.numeric_tolerance())
        return {'atol':1e-7,'rtol':1e-7,'reason':'double precision geometric invariance tolerance; no output rounding or imputation'}

    def quantization_steps(self):
        if self.adapter is not None and hasattr(self.adapter,'quantization_steps'):
            return np.asarray(self.adapter.quantization_steps(),dtype=np.float64)
        return np.zeros(len(self.names),dtype=np.float64)

    def identity(self):
        return {'version':VERSION,'method':self.method,'display_name':DISPLAY_NAMES[self.method],
            'settings':copy.deepcopy(self.settings),'versions':dict(self.versions),
            'module_sha256':_hash(__file__),'fixed_species':list(SPECIES),
            'schema':self.schema(),'numeric_tolerance':self.numeric_tolerance(),
            'fitting':'no target fitting; train-only variance filter and standardization in common runner',
            'scientific_scope':'documented implementation choices; not a reproduction of original-paper predictive benchmarks'}

    def describe(self,saved_record,coords=None):
        mol=_molecule(saved_record,coords)
        if self.method in ('SOAP','MBTR'):
            from ase import Atoms
            atoms=Atoms(symbols=mol.elements,positions=mol.coordinates)
            row=self.soap.create(atoms) if self.method=='SOAP' else np.concatenate([
                self.mbtr2.create(atoms),self.mbtr3.create(atoms)])
        elif self.method in ('HDAD','MBDF'):
            row=self.adapter.describe(mol.elements,mol.coordinates)
        else:
            row=self.adapter.describe(mol)
        row=np.asarray(row,dtype=np.float64)
        if row.shape!=(len(self.names),) or not np.isfinite(row).all():
            bad=np.flatnonzero(~np.isfinite(row)).tolist() if row.ndim==1 else []
            raise ValueError(f'{self.method}: GDB{mol.gdb_id}の形状・有限性検査に失敗: {row.shape}, bad={bad[:20]}')
        return row
