"""Fixed-graph geometry operations for TRACE stress tests.

RDKit is used only to choose a rotatable bond and to assign stereocenters.
Coordinates are deformed with NumPy; bonds and charges are never inferred again.
"""
from itertools import combinations
import math
import numpy as np

VERSION='trace_fixed_graph_geometry_frozen_v1_20261116'
def _clone(s, xyz):
    from .common_input import validated_mol
    validated_mol(s)
    return s.with_coordinates(xyz)

def _adjacency(s):
    adj=[set() for _ in s.elements]
    for i,j,_ in s.bonds:adj[int(i)].add(int(j));adj[int(j)].add(int(i))
    return adj

def _component(s,start,blocked):
    adj=_adjacency(s);a,b=map(int,blocked);adj[a].discard(b);adj[b].discard(a)
    seen={int(start)};stack=[int(start)]
    while stack:
        i=stack.pop()
        for j in adj[i]-seen:seen.add(j);stack.append(j)
    return sorted(seen)

def _rotation(axis,theta):
    axis=np.asarray(axis,float);length=float(np.linalg.norm(axis))
    if length<1e-12:raise ValueError('Rotation axis has zero length')
    x,y,z=axis/length;K=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    return np.eye(3)+np.sin(theta)*K+(1-np.cos(theta))*(K@K)

def _bond_lengths(s,xyz=None):
    q=np.asarray(s.coordinates if xyz is None else xyz,float)
    return np.array([np.linalg.norm(q[j]-q[i]) for i,j,_ in s.bonds],float)

def _angle(xyz,i,j,k):
    a=xyz[i]-xyz[j];b=xyz[k]-xyz[j]
    if np.linalg.norm(a)<1e-12 or np.linalg.norm(b)<1e-12:return float('nan')
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b)),np.dot(a,b))))

def _all_angles(s,xyz=None):
    q=np.asarray(s.coordinates if xyz is None else xyz,float);adj=_adjacency(s)
    return np.array([_angle(q,i,j,k) for j in range(len(adj)) for i,k in combinations(sorted(adj[j]),2)],float)

def _dihedral(xyz,atoms):
    i,j,k,l=map(int,atoms);axis=xyz[k]-xyz[j];length=np.linalg.norm(axis)
    if length<1e-12:return float('nan')
    axis=axis/length;v=xyz[i]-xyz[j];w=xyz[l]-xyz[k]
    v=v-np.dot(v,axis)*axis;w=w-np.dot(w,axis)*axis
    if min(np.linalg.norm(v),np.linalg.norm(w))<1e-10:return float('nan')
    return float(np.degrees(np.arctan2(np.dot(np.cross(axis,v),w),np.dot(v,w))))

def _wrapped(delta):return float((float(delta)+180.)%360.-180.)

def _pair_distances(xyz):
    q=np.asarray(xyz,float);i,j=np.triu_indices(len(q),1)
    return np.linalg.norm(q[i]-q[j],axis=1)

def geometry_audit(s,xyz,cutoff=4.5):
    """xyz must have the same atom order as s, including for permutation audits."""
    q=np.asarray(xyz,float);old=np.asarray(s.coordinates,float)
    if q.shape!=old.shape or not np.isfinite(q).all():
        return {'valid':False,'reason':'nonfinite coordinates or changed coordinate shape'}
    before=_pair_distances(old);after=_pair_distances(q)
    bdiff=np.abs(_bond_lengths(s,q)-_bond_lengths(s))
    adiff=np.abs(_all_angles(s,q)-_all_angles(s))
    angles_finite=bool(np.isfinite(adiff).all())
    # A degenerate original bond angle is reported explicitly rather than masked.
    return {'valid':angles_finite,'reason':None if angles_finite else 'undefined bond angle in source or transformed geometry',
        'cutoff_A':float(cutoff),'cutoff_crossing_pairs':int(np.count_nonzero((before<=cutoff)!=(after<=cutoff))),
        'cutoff_entering_pairs':int(np.count_nonzero((before>cutoff)&(after<=cutoff))),
        'cutoff_leaving_pairs':int(np.count_nonzero((before<=cutoff)&(after>cutoff))),
        'min_pair_distance_A':None if len(after)==0 else float(after.min()),
        'near_collision_pairs_below_0p5_A':int(np.count_nonzero(after<.5)),
        'coordinate_rms_displacement_A':float(np.sqrt(np.mean((q-old)**2))) if old.size else 0.,
        'atom_rms_displacement_A':float(np.sqrt(np.mean(np.sum((q-old)**2,axis=1)))) if len(old) else 0.,
        'max_bond_length_change_A':float(np.max(bdiff,initial=0.)),
        'max_bond_angle_change_deg':float(np.max(adiff,initial=0.)) if angles_finite else None,
        'graph_held_fixed':True,'charges_held_fixed':True}

def select_local(s,max_bend_deg=5.0):
    xyz=np.asarray(s.coordinates,float);stretch=None;bend=None
    for bi,(i,j,_) in enumerate(s.bonds):
        moving=_component(s,j,(i,j));r=float(np.linalg.norm(xyz[j]-xyz[i]))
        if i not in moving and r>1e-10:
            stretch={'atoms':[int(i),int(j)],'moving_atoms':moving,'bond_index':int(bi),'original_length_A':r};break
    adj=_adjacency(s)
    for j in range(len(s.elements)):
        if bend is not None:break
        for i,k in combinations(sorted(adj[j]),2):
            moving=_component(s,i,(i,j))
            if j in moving or k in moving:continue
            old=_angle(xyz,i,j,k);cross=np.linalg.norm(np.cross(xyz[i]-xyz[j],xyz[k]-xyz[j]))
            if not np.isfinite(old) or cross<1e-9 or old+float(max_bend_deg)>=179.999:continue
            bend={'atoms':[int(i),int(j),int(k)],'moving_atoms':moving,'original_angle_deg':old};break
    reasons=[]
    if stretch is None:reasons.append('no non-ring bond with nonzero length')
    if bend is None:reasons.append('no nondegenerate angle with a separable fragment and sufficient angular range')
    return {'stretch':stretch,'bend':bend,'eligible':stretch is not None and bend is not None,
        'reason':'; '.join(reasons) if reasons else None,
        'selection_rule':'first eligible bond or angle in saved bond/atom order'}

def _rdkit_molecule(s):
    from .common_input import validated_mol
    return validated_mol(s)

def _torsion_spec(s,central_pairs):
    xyz=np.asarray(s.coordinates,float);adj=_adjacency(s)
    for j,k in central_pairs:
        j,k=int(j),int(k);moving=_component(s,k,(j,k))
        if j in moving:continue
        for i in sorted(adj[j]-{k}):
            for l in sorted(adj[k]-{j}):
                if i in moving or l not in moving:continue
                atoms=[int(i),j,k,int(l)];phi=_dihedral(xyz,atoms)
                if np.isfinite(phi):return {'atoms':atoms,'moving_atoms':moving,'original_dihedral_deg':phi,
                    'selection_rule':'first nondegenerate separable path around an RDKit Lipinski rotatable bond'}
    return None

def select_chemical(s,need_torsion=True,need_mirror=True):
    from rdkit import Chem  # Missing RDKit is a runtime error, never a negative eligibility result.
    from rdkit.Chem import Lipinski
    result={'torsion':None,'mirror_eligible':False,'rdkit_status':'not_requested','chiral_centers':[],
        'reason':None,'mirror_eligibility_rule':'at least one stereocenter assigned from the input coordinates'}
    if not need_torsion and not need_mirror:return result
    try:mol=_rdkit_molecule(s)
    except Exception as exc:
        result.update(rdkit_status='sanitize_failed',reason=type(exc).__name__+': '+str(exc));return result
    result['rdkit_status']='sanitized'
    if need_torsion:
        try:result['torsion']=_torsion_spec(s,mol.GetSubstructMatches(Lipinski.RotatableBondSmarts))
        except Exception as exc:
            result.update(rdkit_status='selection_failed',reason=type(exc).__name__+': '+str(exc));return result
    if need_mirror:
        try:
            Chem.AssignAtomChiralTagsFromStructure(mol,confId=0,replaceExistingTags=True)
            centers=Chem.FindMolChiralCenters(mol,includeUnassigned=False,useLegacyImplementation=False)
            result['chiral_centers']=[[int(i),str(label)] for i,label in centers];result['mirror_eligible']=bool(centers)
        except Exception as exc:
            result.update(rdkit_status='stereochemistry_failed',reason=type(exc).__name__+': '+str(exc));return result
    if result['torsion'] is None and need_torsion and not result['mirror_eligible']:
        result['reason']='no eligible rotatable path or assigned stereocenter'
    return result

def _finish(s,q,kind,level,spec,cutoff,extra=None,checks=None):
    audit={'kind':kind,'level':float(level),'atoms':[] if spec is None else list(spec.get('atoms',[])),
        'moving_atoms':[] if spec is None else list(spec.get('moving_atoms',[])),**geometry_audit(s,q,cutoff)}
    if extra:audit.update(extra)
    bad=[k for k,v in (checks or {}).items() if not bool(v)]
    if bad:audit.update(valid=False,reason='geometry checks failed: '+', '.join(bad))
    return (_clone(s,q) if audit['valid'] else None),audit

def deform(s,kind,level=0.,spec=None,seed=73,cutoff=4.5):
    xyz=np.asarray(s.coordinates,float);q=xyz.copy();extra={};checks={}
    rng=np.random.default_rng(int(seed));level=float(level)
    if kind=='stretch':
        if spec is None:raise ValueError('stretch requires a selected specification')
        i,j=spec['atoms'];moving=spec['moving_atoms'];vector=xyz[j]-xyz[i];r=np.linalg.norm(vector)
        if r+level<=1e-10:return None,{'valid':False,'kind':kind,'level':level,**spec,'reason':'nonpositive target bond length'}
        q[moving]+=level*vector/r;changes=_bond_lengths(s,q)-_bond_lengths(s);bi=int(spec['bond_index'])
        other=float(np.max(np.abs(np.delete(changes,bi)),initial=0.))
        extra={'actual_delta_A':float(changes[bi]),'max_other_bond_delta_A':other}
        checks={'target_bond_length':abs(changes[bi]-level)<=1e-8,'other_bond_lengths':other<=1e-8}
    elif kind=='bend':
        if spec is None:raise ValueError('bend requires a selected specification')
        i,j,k=spec['atoms'];moving=spec['moving_atoms'];old=_angle(xyz,i,j,k)
        if not (1e-6<old+level<179.999):return None,{'valid':False,'kind':kind,'level':level,**spec,'reason':'target bond angle is degenerate'}
        axis=np.cross(xyz[i]-xyz[j],xyz[k]-xyz[j]);R=_rotation(axis,-np.deg2rad(level))
        q[moving]=(q[moving]-xyz[j])@R.T+xyz[j];actual=_angle(q,i,j,k)-old
        maxbond=float(np.max(np.abs(_bond_lengths(s,q)-_bond_lengths(s)),initial=0.))
        extra={'actual_delta_deg':actual,'note':'all bond lengths preserved; other angles sharing the pivot may change'}
        checks={'target_angle':abs(actual-level)<=1e-7,'bond_lengths':maxbond<=1e-8}
    elif kind=='noise':
        if level<0:raise ValueError('Noise standard deviation must be nonnegative')
        q+=level*rng.normal(size=xyz.shape);extra={'noise_sigma_per_coordinate_A':level,'seed':int(seed),'direction_shared_across_levels':True}
    elif kind=='mirror':
        q=xyz-xyz.mean(axis=0);q[:,0]*=-1
        checks={'pair_distances':bool(np.allclose(_pair_distances(q),_pair_distances(xyz),rtol=1e-12,atol=1e-10))}
    elif kind in ('rotation','rigid'):
        R,_=np.linalg.qr(rng.normal(size=(3,3)));R[:,0]*=np.linalg.det(R)
        q=(xyz-xyz.mean(axis=0))@R.T
        if kind=='rigid':q+=np.array([2.7,-1.3,.8])
        extra={'rotation_determinant':float(np.linalg.det(R)),'seed':int(seed)}
        checks={'proper_rotation':abs(np.linalg.det(R)-1.)<=1e-12,'pair_distances':bool(np.allclose(_pair_distances(q),_pair_distances(xyz),rtol=1e-12,atol=1e-10))}
    elif kind=='translation':
        q+=np.array([2.7,-1.3,.8]);extra={'translation_A':[2.7,-1.3,.8]}
        checks={'pair_distances':bool(np.allclose(_pair_distances(q),_pair_distances(xyz),rtol=1e-12,atol=1e-10))}
    elif kind=='permutation':
        perm=rng.permutation(len(xyz));inverse=np.argsort(perm)
        t=s.permuted(perm)
        audit={'kind':kind,'level':level,'atoms':[],'moving_atoms':[],'seed':int(seed),
            'new_to_old_atom_indices':perm.tolist(),'audit_coordinates_aligned_to_original_order':True,
            **geometry_audit(s,t.coordinates[inverse],cutoff)}
        return (t if audit['valid'] else None),audit
    else:raise ValueError('Unknown geometry operation: '+str(kind))
    return _finish(s,q,kind,level,spec,cutoff,extra,checks)

def torsion_scan(s,spec,angles_deg=range(-180,180,15),cutoff=4.5):
    xyz=np.asarray(s.coordinates,float);atoms=list(spec['atoms']);i,j,k,l=atoms;moving=spec['moving_atoms'];phi=_dihedral(xyz,atoms)
    if not np.isfinite(phi):raise ValueError('Selected torsion is geometrically undefined')
    structures=[];audits=[];oldangles=_all_angles(s);oldlengths=_bond_lengths(s)
    for target in angles_deg:
        target=float(target);delta=_wrapped(target-phi);R=_rotation(xyz[k]-xyz[j],np.deg2rad(delta));q=xyz.copy()
        q[moving]=(q[moving]-xyz[j])@R.T+xyz[j]
        actual=_dihedral(q,atoms);error=abs(_wrapped(actual-target));maxbond=float(np.max(np.abs(_bond_lengths(s,q)-oldlengths),initial=0.))
        anglechanges=np.abs(_all_angles(s,q)-oldangles);maxangle=float(np.max(anglechanges,initial=0.)) if np.isfinite(anglechanges).all() else float('inf')
        t,audit=_finish(s,q,'torsion',target,spec,cutoff,
            {'target_dihedral_deg':target,'actual_dihedral_deg':actual,'wrapped_target_error_deg':error,'rotation_delta_deg':delta},
            {'target_dihedral':error<=1e-7,'bond_lengths':maxbond<=1e-8,'all_bond_angles':maxangle<=1e-7})
        structures.append(t);audits.append(audit)
    return structures,audits
