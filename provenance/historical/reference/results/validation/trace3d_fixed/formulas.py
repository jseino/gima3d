"""統合した9群の数式。局所幾何と二面角の修正を含む。"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
from collections import deque, Counter
from typing import Iterable, Sequence
import math
import numpy as np
COVALENT_RADII = {'H': 0.31, 'B': 0.84, 'C': 0.76, 'N': 0.71, 'O': 0.66, 'F': 0.57, 'Si': 1.11, 'P': 1.07, 'S': 1.05, 'Cl': 1.02, 'Br': 1.2, 'I': 1.39}
ATOMIC_NUMBERS = {'H': 1, 'B': 5, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'Si': 14, 'P': 15, 'S': 16, 'Cl': 17, 'Br': 35, 'I': 53}

@dataclass(frozen=True)
class BasisConfig:
    radial_centers: tuple[float, ...] = (1.0, 1.5, 2.0, 2.8, 3.8, 5.0)
    radial_width: float = 0.35
    angular_centers: tuple[float, ...] = (-1.0, -0.5, 0.0, 0.5, 1.0)
    angular_width: float = 0.22
    torsion_centers: tuple[float, ...] = (-math.pi, -2.094, -1.047, 0.0, 1.047, 2.094)
    torsion_kappa: float = 3.0
    cutoff: float = 6.0
    max_topological_shell: int = 4
    include_chirality: bool = True
    include_torsions: bool = True

@dataclass(frozen=True)
class Contribution:
    feature: str
    value: float
    atoms: tuple[int, ...]
    geometry: float

class _BaseFormula:
    """Traceable 1/2/3/4-body descriptor for molecules and atomic targets.

    Molecular vectors are invariant to translation, proper rotation, and atom
    permutation. Signed-volume channels are intentionally reflection-sensitive.
    """

    def __init__(self, config=None):
        self.config = config or BasisConfig()
        self.feature_names_: list[str] = []
        self._index: dict[str, int] = {}

    def fit(self, structures: Iterable[AtomisticStructure]):
        names = {c.feature for s in structures for c in self._contributions(s)}
        self.feature_names_ = sorted(names)
        self._index = {name: i for i, name in enumerate(self.feature_names_)}
        return self

    def transform(self, structures: Iterable[AtomisticStructure], pooling='sum'):
        if not self._index:
            raise RuntimeError('Call fit(training_structures) first')
        return np.vstack([self._molecular_vector(s, pooling) for s in structures])

    def fit_transform(self, structures, pooling='sum'):
        structures = list(structures)
        return self.fit(structures).transform(structures, pooling)

    def atom_features(self, structure):
        """Return (n_atoms, n_features), suitable for atomic-property models."""
        if not self._index:
            raise RuntimeError('Call fit(training_structures) first')
        x = np.zeros((len(structure.elements), len(self.feature_names_)), dtype=np.float32)
        for c in self._contributions(structure):
            idx = self._index.get(c.feature)
            if idx is not None:
                x[c.atoms[0], idx] += c.value
        return x

    def transform_with_trace(self, structure, pooling='sum'):
        """Return vector and exact atom/geometry provenance of each feature."""
        vector = self._molecular_vector(structure, pooling)
        trace = {}
        for c in self._contributions(structure):
            if c.feature in self._index:
                trace.setdefault(c.feature, []).append({'atoms': c.atoms, 'geometry': c.geometry, 'contribution': c.value})
        return (vector, trace)

    def explain_linear(self, vector, coefficients, top_k=20):
        """Rank signed feature effects for a fitted linear model."""
        vector, coefficients = (np.asarray(vector).ravel(), np.asarray(coefficients).ravel())
        effects = vector * coefficients
        ids = np.argsort(np.abs(effects))[::-1][:top_k]
        return [{'feature': self.feature_names_[i], 'value': float(vector[i]), 'coefficient': float(coefficients[i]), 'effect': float(effects[i])} for i in ids]

    def _molecular_vector(self, structure, pooling):
        x = self.atom_features(structure)
        if pooling == 'sum':
            return x.sum(0)
        if pooling == 'mean':
            return x.mean(0)
        if pooling == 'max':
            return x.max(0)
        raise ValueError("pooling must be 'sum', 'mean', or 'max'")

    def _contributions(self, s):
        cfg, xyz, elem, n = (self.config, s.coordinates, s.elements, len(s.elements))
        adj, orders = _bond_graph(n, s.bonds)
        topo = _topological_distances(adj, cfg.max_topological_shell)
        rc, ac = (np.asarray(cfg.radial_centers), np.asarray(cfg.angular_centers))
        for i, e in enumerate(elem):
            yield Contribution(f'1|center={e}|count', 1.0, (i,), 1.0)
            yield Contribution(f'1|center={e}|coordination', float(len(adj[i])), (i,), float(len(adj[i])))
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                r = float(np.linalg.norm(xyz[j] - xyz[i]))
                if r > cfg.cutoff:
                    continue
                pair = (min(i, j), max(i, j))
                if pair in orders:
                    relation = f'bond:{orders[pair]:g}'
                elif topo[i, j] > 0:
                    relation = f'shell:{topo[i, j]}'
                else:
                    relation = 'nonbonded'
                stem = f'2|center={elem[i]}|neighbor={elem[j]}|{relation}'
                for q, value in enumerate(_gaussian(r, rc, cfg.radial_width)):
                    # 表示用の丸め値だけでは近接した別中心が同じ列名になる。
                    # 保存基底内のindexを含め、数式を変えずに列を一意化する。
                    yield Contribution(f'{stem}|r[{q}]@{rc[q]:.4g}', float(value), (i, j), r)
        for i in range(n):
            neighbors = [j for j in range(n) if j != i and np.linalg.norm(xyz[j] - xyz[i]) <= cfg.cutoff]
            for j, k in combinations(neighbors, 2):
                arms = sorted((_arm_label(i, j, elem, orders, topo), _arm_label(i, k, elem, orders, topo)))
                cosine = _cos_angle(xyz[j] - xyz[i], xyz[k] - xyz[i])
                stem = f'3|center={elem[i]}|arms={arms[0]}&{arms[1]}'
                for q, value in enumerate(_gaussian(cosine, ac, cfg.angular_width)):
                    yield Contribution(f'{stem}|cos[{q}]@{ac[q]:.4g}', float(value), (i, j, k), cosine)
            if cfg.include_chirality:
                yield from self._chiral(i, neighbors, s, orders, topo)
        if cfg.include_torsions:
            seen = set()
            tc = np.asarray(cfg.torsion_centers)
            for j, k, _ in s.bonds:
                for i in adj[j] - {k}:
                    for l in adj[k] - {j}:
                        path = min((i, j, k, l), (l, k, j, i))
                        if path in seen:
                            continue
                        seen.add(path)
                        phi = _dihedral(*(xyz[a] for a in path))
                        types = '-'.join((elem[a] for a in path))
                        bo = orders[min(j, k), max(j, k)]
                        values = np.exp(cfg.torsion_kappa * (np.cos(phi - tc) - 1.0))
                        stem = f'4|path={types}|central_bond={bo:g}'
                        for center in (j, k):
                            atom_order = (center,) + tuple((a for a in path if a != center))
                            for q, value in enumerate(values):
                                yield Contribution(f'{stem}|phi@{tc[q]:.4g}', float(value) / 2, atom_order, phi)

    def _chiral(self, center, neighbors, s, orders, topo):
        priority = {j: _priority(center, j, s, orders, topo) for j in neighbors}
        for triple in combinations(neighbors, 3):
            if len({priority[j] for j in triple}) < 3:
                continue
            ranked = sorted(triple, key=lambda j: priority[j], reverse=True)
            a, b, c = (s.coordinates[j] - s.coordinates[center] for j in ranked)
            denom = np.linalg.norm(a) * np.linalg.norm(b) * np.linalg.norm(c)
            if denom < 1e-12:
                continue
            volume = float(np.dot(a, np.cross(b, c)) / denom)
            labels = '>'.join((_arm_label(center, j, s.elements, orders, topo) for j in ranked))
            name = f'3c|center={s.elements[center]}|priority_arms={labels}|signed_volume'
            yield Contribution(name, volume, (center, *ranked), volume)

def _gaussian(x, centers, width):
    return np.exp(-0.5 * ((x - centers) / width) ** 2)

def _bond_graph(n, bonds):
    adj, orders = ([set() for _ in range(n)], {})
    for i, j, bo in bonds:
        adj[i].add(j)
        adj[j].add(i)
        orders[min(i, j), max(i, j)] = float(bo)
    return (adj, orders)

def _topological_distances(adj, max_shell):
    n = len(adj)
    out = np.zeros((n, n), int)
    for source in range(n):
        queue, seen = (deque([(source, 0)]), {source})
        while queue:
            node, depth = queue.popleft()
            if depth >= max_shell:
                continue
            for nxt in adj[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    out[source, nxt] = depth + 1
                    queue.append((nxt, depth + 1))
    return out

def _arm_label(i, j, elements, orders, topo):
    pair = (min(i, j), max(i, j))
    relation = f'b{orders[pair]:g}' if pair in orders else f's{topo[i, j]}' if topo[i, j] else 'nb'
    return f'{elements[j]}:{relation}'

def _priority(i, j, s, orders, topo):
    pair = (min(i, j), max(i, j))
    distance = np.linalg.norm(s.coordinates[j] - s.coordinates[i])
    return (ATOMIC_NUMBERS.get(s.elements[j], 0), orders.get(pair, 0.0), -int(topo[i, j]), round(float(distance), 8))

def _cos_angle(a, b):
    return float(np.clip(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-15), -1.0, 1.0))

def _dihedral(p0, p1, p2, p3):
    b0, b1, b2 = (p0 - p1, p2 - p1, p3 - p2)
    b1 /= max(np.linalg.norm(b1), 1e-15)
    v, w = (b0 - np.dot(b0, b1) * b1, b2 - np.dot(b2, b1) * b1)
    return float(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))

def _quantile_centers(values, n, fallback):
    return np.unique(np.quantile(values, np.linspace(0.02, 0.98, n))) if values else np.linspace(*fallback, n)

def _circular_centers(values, n):
    if not values:
        return np.linspace(-np.pi, np.pi, n, endpoint=False)
    x = np.sort((np.asarray(values) + 2 * np.pi) % (2 * np.pi))
    gaps = np.diff(np.r_[x, x[0] + 2 * np.pi])
    origin = x[(np.argmax(gaps) + 1) % len(x)]
    q = np.quantile((x - origin) % (2 * np.pi), np.linspace(0.02, 0.98, n)) + origin
    return (q + np.pi) % (2 * np.pi) - np.pi

def _median_gap(values):
    values = np.sort(np.asarray(values))
    return float(np.median(np.diff(values))) if len(values) > 1 else 0.2
QM9_TARGETS = ('A', 'B', 'C', 'mu', 'alpha', 'homo', 'lumo', 'gap', 'r2', 'zpve', 'U0', 'U', 'H', 'G', 'Cv')
PAULING_EN = {'H': 2.2, 'C': 2.55, 'N': 3.04, 'O': 3.44, 'F': 3.98, 'B': 2.04, 'Si': 1.9, 'P': 2.19, 'S': 2.58, 'Cl': 3.16, 'Br': 2.96, 'I': 2.66}
VALENCE_ELECTRONS = {'H': 1, 'B': 3, 'C': 4, 'N': 5, 'O': 6, 'F': 7, 'Si': 4, 'P': 5, 'S': 6, 'Cl': 7, 'Br': 7, 'I': 7}

def _accumulate(mapping, key, value):
    if value != 0.0 and np.isfinite(value):
        mapping[key] = mapping.get(key, 0.0) + float(value)

def make_global_moment_features(structure):
    """Rotation-invariant, interpretable elemental and chemical moments."""
    xyz = np.asarray(structure.coordinates, float)
    elements = list(structure.elements)
    center = xyz.mean(axis=0)
    centered = xyz - center
    result = {}
    weight_channels = {'Z': np.asarray([ATOMIC_NUMBERS.get(e, 0.0) for e in elements], float), 'electronegativity': np.asarray([PAULING_EN.get(e, 0.0) for e in elements], float), 'valence': np.asarray([VALENCE_ELECTRONS.get(e, 0.0) for e in elements], float), 'covalent_radius': np.asarray([COVALENT_RADII.get(e, 0.77) for e in elements], float)}
    for channel, weights in weight_channels.items():
        denom = max(float(np.sum(np.abs(weights))), 1e-12)
        vector = np.sum(weights[:, None] * centered, axis=0) / denom
        tensor = np.einsum('i,ij,ik->jk', np.abs(weights), centered, centered) / denom
        eigen = np.sort(np.linalg.eigvalsh(tensor))
        result[f'GM|{channel}|centroid_offset_norm'] = float(np.linalg.norm(vector))
        result[f'GM|{channel}|second_trace'] = float(np.trace(tensor))
        for q, value in enumerate(eigen):
            result[f'GM|{channel}|second_eig{q}'] = float(value)
        result[f'GM|{channel}|anisotropy'] = float((eigen[-1] - eigen[0]) / (np.sum(eigen) + 1e-12))
    present = sorted(set(elements))
    centroids, spreads = ({}, {})
    for element in present:
        points = xyz[np.asarray([e == element for e in elements])]
        centroids[element] = points.mean(axis=0)
        spreads[element] = float(np.mean(np.sum((points - centroids[element]) ** 2, axis=1)))
        result[f'GM|element={element}|count'] = float(len(points))
        result[f'GM|element={element}|centroid_from_geometry'] = float(np.linalg.norm(centroids[element] - center))
        result[f'GM|element={element}|spread'] = spreads[element]
    for a, b in combinations(present, 2):
        result[f'GM|centroid_distance={a}-{b}'] = float(np.linalg.norm(centroids[a] - centroids[b]))
    inertia = centered.T @ centered / max(len(elements), 1)
    eig = np.sort(np.linalg.eigvalsh(inertia))
    for q, value in enumerate(eig):
        result[f'GM|geometry|eig{q}'] = float(value)
    result['GM|geometry|radius_gyration'] = float(np.sqrt(max(np.trace(inertia), 0.0)))
    result['GM|geometry|asphericity'] = float(eig[-1] - 0.5 * (eig[0] + eig[1]))
    return result

def _safe_ratio(a, b):
    return float(a / (b + 1e-12))

def _atom_environment_labels(s):
    """Compact, permutation-invariant local chemical labels."""
    n = len(s.elements)
    adj, orders = _bond_graph(n, s.bonds)
    labels = []
    for i, element in enumerate(s.elements):
        bond_orders = sorted((float(orders[min(i, j), max(i, j)]) for j in adj[i]))
        if any((abs(v - 1.5) < 0.2 for v in bond_orders)):
            hybrid = 'ar'
        elif any((v >= 2.8 for v in bond_orders)):
            hybrid = 'sp'
        elif any((v >= 1.8 for v in bond_orders)):
            hybrid = 'sp2'
        else:
            hybrid = 'sp3'
        labels.append(f'{element}[{hybrid};deg={len(adj[i])}]')
    return (labels, adj, orders)

def _weighted_moment_features(xyz, weights, stem, signed=True):
    """Rotation-invariant first/second/third spatial moments with explicit names."""
    xyz = np.asarray(xyz, float)
    center = xyz.mean(axis=0)
    r = xyz - center
    w = np.asarray(weights, float)
    denom = max(float(np.sum(np.abs(w))), 1e-12)
    first = np.sum(w[:, None] * r, axis=0) / denom
    tensor = np.einsum('i,ij,ik->jk', np.abs(w), r, r) / denom
    eig = np.maximum(np.sort(np.linalg.eigvalsh(tensor)), 0.0)
    radius = np.linalg.norm(r, axis=1)
    out = {f'{stem}|first_norm': float(np.linalg.norm(first)), f'{stem}|second_trace': float(np.trace(tensor)), f'{stem}|second_anisotropy': _safe_ratio(eig[-1] - eig[0], eig.sum()), f'{stem}|radial_abs_moment1': float(np.sum(np.abs(w) * radius) / denom), f'{stem}|radial_abs_moment2': float(np.sum(np.abs(w) * radius ** 2) / denom), f'{stem}|radial_abs_moment3': float(np.sum(np.abs(w) * radius ** 3) / denom)}
    for k, value in enumerate(eig):
        out[f'{stem}|second_eig{k}'] = float(value)
    if signed:
        out[f'{stem}|positive_weight'] = float(np.maximum(w, 0).sum())
        out[f'{stem}|negative_weight_abs'] = float(np.maximum(-w, 0).sum())
    return out

def make_fixed_polarity_features(s):
    """Fixed atomic-property moments: no fitted or quantum-derived quantities."""
    elem = list(s.elements)
    channels = {'electronegativity_centered': np.asarray([PAULING_EN.get(e, 0.0) for e in elem], float), 'electronegativity_excess_C': np.asarray([PAULING_EN.get(e, 0.0) - PAULING_EN['C'] for e in elem], float), 'valence_excess_C': np.asarray([VALENCE_ELECTRONS.get(e, 0.0) - 4.0 for e in elem], float), 'hetero_indicator': np.asarray([0.0 if e in ('H', 'C') else 1.0 for e in elem], float)}
    out = {}
    for channel, weights in channels.items():
        if channel == 'electronegativity_centered':
            # 同一元素では中心化した重みを厳密に0へする。値を先に
            # シフトせずmeanを引くと、平均の丸め残差が下限分母で
            # 増幅され、存在しない極性モーメントを作る場合がある。
            weights = weights - weights[0]
            weights = weights - weights.mean()
        out.update(_weighted_moment_features(s.coordinates, weights, f'FPM|{channel}'))
    return out

def make_gasteiger_moment_features(s):
    q = _gasteiger_charges(s)
    out = _weighted_moment_features(s.coordinates, q, 'GCM|charge')
    out['GCM|charge|abs_sum'] = float(np.abs(q).sum())
    out['GCM|charge|rms'] = float(np.sqrt(np.mean(q * q))) if len(q) else 0.0
    out['GCM|charge|max_abs'] = float(np.max(np.abs(q))) if len(q) else 0.0
    return out

def _vector_summary(vectors, stem, out):
    if not vectors:
        return
    V = np.asarray(vectors, float)
    norms = np.linalg.norm(V, axis=1)
    total = float(norms.sum())
    net = float(np.linalg.norm(V.sum(axis=0)))
    out[f'{stem}|count'] = float(len(V))
    out[f'{stem}|total'] = total
    out[f'{stem}|net'] = net
    # 極性ベクトルが全て0なら相殺も0。分母だけへのepsilon追加では
    # その場合を完全相殺(1)と誤って扱う。三角不等式の丸め誤差も抑える。
    out[f'{stem}|cancellation'] = float(max(total - net, 0.0) / (total + 1e-12))
    out[f'{stem}|mean_magnitude'] = float(norms.mean())
    out[f'{stem}|std_magnitude'] = float(norms.std())
    tensor = V.T @ V / max(len(V), 1)
    eig = np.maximum(np.sort(np.linalg.eigvalsh(tensor)), 0.0)
    out[f'{stem}|orientation_anisotropy'] = _safe_ratio(eig[-1] - eig[0], eig.sum())

def make_bond_polarity_function(environment_resolved=True):
    """Bond-polarity vector sums and physically interpretable cancellation ratios."""

    def feature_function(s):
        xyz = np.asarray(s.coordinates, float)
        labels, adj, orders = _atom_environment_labels(s)
        groups = {'BP|all': []}
        for i, j, order in s.bonds:
            i, j = (int(i), int(j))
            chi_i, chi_j = (PAULING_EN.get(s.elements[i], 0.0), PAULING_EN.get(s.elements[j], 0.0))
            delta = chi_j - chi_i
            d = xyz[j] - xyz[i]
            r = float(np.linalg.norm(d))
            if r < 1e-12:
                continue
            vector = delta * d
            pair = '-'.join(sorted((s.elements[i], s.elements[j])))
            groups.setdefault(f'BP|pair={pair}|bo={float(order):g}', []).append(vector)
            groups['BP|all'].append(vector)
            if environment_resolved:
                if (labels[j], labels[i]) < (labels[i], labels[j]):
                    env = f'{labels[j]}-{labels[i]}'
                else:
                    env = f'{labels[i]}-{labels[j]}'
                groups.setdefault(f'EP|bond={env}|bo={float(order):g}', []).append(vector)
        out = {}
        for stem, vectors in groups.items():
            _vector_summary(vectors, stem, out)
        return out
    return feature_function

def make_polar_joint3_function(max_power=4):
    """Three-body angular cancellation weighted by adjacent bond polarities."""

    def feature_function(s):
        xyz = np.asarray(s.coordinates, float)
        labels, adj, orders = _atom_environment_labels(s)
        values = {}
        for center in range(len(s.elements)):
            for j, k in combinations(sorted(adj[center]), 2):
                vj, vk = (xyz[j] - xyz[center], xyz[k] - xyz[center])
                cosine = _cos_angle(vj, vk)
                pj = abs(PAULING_EN.get(s.elements[j], 0.0) - PAULING_EN.get(s.elements[center], 0.0)) * np.linalg.norm(vj)
                pk = abs(PAULING_EN.get(s.elements[k], 0.0) - PAULING_EN.get(s.elements[center], 0.0)) * np.linalg.norm(vk)
                arms = sorted((labels[j], labels[k]))
                stems = [f'PJ3|exact|center={labels[center]}|arms={arms[0]}&{arms[1]}', f"PJ3|coarse|center={s.elements[center]}|arms={'-'.join(sorted((s.elements[j], s.elements[k])))}"]
                weight = float(pj * pk)
                for stem in stems:
                    bucket = values.setdefault(stem, [])
                    bucket.append((cosine, weight))
        out = {}
        for stem, bucket in values.items():
            c = np.asarray([x[0] for x in bucket], float)
            w = np.asarray([x[1] for x in bucket], float)
            out[f'{stem}|count'] = float(len(bucket))
            out[f'{stem}|polarity_product_sum'] = float(w.sum())
            for power in range(1, int(max_power) + 1):
                vals = w * c ** power
                out[f'{stem}|weighted_cos{power}_sum'] = float(vals.sum())
                out[f'{stem}|weighted_cos{power}_abs'] = float(np.abs(vals).sum())
        return out
    return feature_function

def make_graph3d_statistics_function(max_shell=4):
    """Explicit 3D distance statistics conditioned on chemical and graph distance."""

    def feature_function(s):
        xyz, elem, n = (np.asarray(s.coordinates, float), list(s.elements), len(s.elements))
        adj, orders = _bond_graph(n, s.bonds)
        topo = _topological_distances(adj, max(max_shell + 1, n))
        groups = {}
        for i, j in combinations(range(n), 2):
            shell = int(topo[i, j])
            shell_label = str(shell) if 0 < shell < max_shell else f'>={max_shell}'
            pair = '-'.join(sorted((elem[i], elem[j])))
            groups.setdefault(f'G3D|pair={pair}|graph_distance={shell_label}', []).append(float(np.linalg.norm(xyz[j] - xyz[i])))
        out = {}
        for stem, data in groups.items():
            a = np.asarray(data, float)
            out[f'{stem}|count'] = float(len(a))
            out[f'{stem}|mean'] = float(a.mean())
            out[f'{stem}|std'] = float(a.std())
            out[f'{stem}|min'] = float(a.min())
            out[f'{stem}|max'] = float(a.max())
            out[f'{stem}|inverse_sum'] = float(np.sum(1.0 / np.maximum(a, 1e-08)))
        return out
    return feature_function

def _legendre_values(x):
    return (x, 0.5 * (3 * x * x - 1), 0.5 * (5 * x ** 3 - 3 * x), (35 * x ** 4 - 30 * x * x + 3) / 8)

def make_legendre_angle_function():
    """Low-order, named angular moments as an interpretable alternative to SOAP expansion."""

    def feature_function(s):
        xyz = np.asarray(s.coordinates, float)
        labels, adj, orders = _atom_environment_labels(s)
        groups = {}
        for center in range(len(s.elements)):
            for j, k in combinations(sorted(adj[center]), 2):
                cosine = _cos_angle(xyz[j] - xyz[center], xyz[k] - xyz[center])
                arms = sorted((labels[j], labels[k]))
                groups.setdefault(f'LA|center={labels[center]}|arms={arms[0]}&{arms[1]}', []).append(cosine)
                groups.setdefault(f"LA|coarse_center={s.elements[center]}|arms={'-'.join(sorted((s.elements[j], s.elements[k])))}", []).append(cosine)
        out = {}
        for stem, cosines in groups.items():
            a = np.asarray(cosines, float)
            out[f'{stem}|count'] = float(len(a))
            for order in range(4):
                p = np.asarray([_legendre_values(x)[order] for x in a])
                out[f'{stem}|P{order + 1}_mean'] = float(p.mean())
                out[f'{stem}|P{order + 1}_std'] = float(p.std())
        return out
    return feature_function
QM9_TARGETS = tuple(QM9_TARGETS)
from .common_input import gasteiger_charges as _gasteiger_charges
from collections import defaultdict
VERSION = 'trace_preflight_smooth_geometry_20261116_v1'

def cutoff_envelope(r, cutoff):
    """半径境界で値と一次微分が0になる通常のcosine cutoff。"""
    if cutoff <= 0 or r < 0:
        raise ValueError('カットオフまたは距離が不正です。')
    return 0.5 * (1.0 + math.cos(math.pi * r / cutoff)) if r < cutoff else 0.0

class Trace3DDescriptor(_BaseFormula):

    def _contributions(self, s):
        if self.config.include_chirality or self.config.include_torsions:
            raise ValueError('9群版ではbaseのchiralityとtorsionsをFalseにしてください。')
        xyz = s.coordinates
        for c in super()._contributions(s):
            weight = 1.0
            if len(c.atoms) in (2, 3):
                i = c.atoms[0]
                for j in c.atoms[1:]:
                    weight *= cutoff_envelope(float(np.linalg.norm(xyz[j] - xyz[i])), self.config.cutoff)
            yield Contribution(c.feature, c.value * weight, c.atoms, c.geometry)

    def atom_features(self, structure):
        if not self._index:
            raise RuntimeError('訓練分子でfitした列定義が必要です。')
        x = np.zeros((len(structure.elements), len(self.feature_names_)), dtype=np.float64)
        values = defaultdict(list)
        for c in self._contributions(structure):
            idx = self._index.get(c.feature)
            if idx is not None:
                values[c.atoms[0], idx].append(c.value)
        for (i, j), v in values.items():
            x[i, j] = math.fsum(v)
        return x

    def _molecular_vector(self, structure, pooling):
        if pooling in ('sum', 'mean'):
            values = defaultdict(list)
            for c in self._contributions(structure):
                idx = self._index.get(c.feature)
                if idx is not None:
                    values[idx].append(c.value)
            x = np.zeros(len(self.feature_names_), dtype=np.float64)
            for i, v in values.items():
                x[i] = math.fsum(v)
            return x if pooling == 'sum' else x / len(structure.elements)
        if pooling == 'max':
            return self.atom_features(structure).max(axis=0)
        raise ValueError('poolingはsum/mean/maxのいずれかです。')

def make_polar_torsion_function(max_order=3):
    """極性重み×正則な二面角相関。直線状経路で全高調波が連続的に0。

z=(v·w+i u·(v×w))/(|a||d|) とし、Re(z**n),Im(z**n)を用いる。
uは中心結合の単位ベクトル、v,wは末端結合a,dのuに垂直な成分。
したがって各n次項は[sin(theta_left)sin(theta_right)]**nで減衰する。
これは任意の二面角や閾値での切替を使わない、明示的な定義の変更。
"""
    if int(max_order) < 1:
        raise ValueError('最大次数は正の整数が必要です。')

    def feature_function(s):
        xyz, elem = (np.asarray(s.coordinates, float), list(s.elements))
        labels, adj, orders = _atom_environment_labels(s)
        contributions, seen = (defaultdict(list), set())

        def signature(path):
            coarse = tuple(((ATOMIC_NUMBERS.get(elem[a], 0), len(adj[a])) for a in path))
            environments = tuple((labels[a] for a in path))
            bond_orders = tuple((orders[min(a, b), max(a, b)] for a, b in zip(path, path[1:])))
            return (coarse, environments, bond_orders)
        for j, k, _ in s.bonds:
            for i in adj[j] - {k}:
                for l in adj[k] - {j}:
                    forward, reverse = ((i, j, k, l), (l, k, j, i))
                    if len(set(forward)) != 4:
                        continue
                    key = min(forward, reverse)
                    if key in seen:
                        continue
                    seen.add(key)
                    sig_f, sig_r = (signature(forward), signature(reverse))
                    path = reverse if sig_r < sig_f else forward
                    a, b, c, d = path
                    left = xyz[a] - xyz[b]
                    axis = xyz[c] - xyz[b]
                    right = xyz[d] - xyz[c]
                    nl, naxis, nr = map(float, (np.linalg.norm(left), np.linalg.norm(axis), np.linalg.norm(right)))
                    if min(nl, naxis, nr) <= 0:
                        raise ValueError('二面角経路に長さ0の結合があります。')
                    u = axis / naxis
                    v = left - np.dot(left, u) * u
                    w = right - np.dot(right, u) * u
                    z = complex(float(np.dot(v, w)), float(np.dot(np.cross(u, v), w))) / (nl * nr)
                    p1 = abs(PAULING_EN.get(elem[b], 0) - PAULING_EN.get(elem[a], 0)) * nl
                    p2 = abs(PAULING_EN.get(elem[d], 0) - PAULING_EN.get(elem[c], 0)) * nr
                    weight = p1 * p2
                    stem = f"PT|path={'-'.join((labels[x] for x in path))}|central_bo={orders[min(b, c), max(b, c)]:g}"
                    for order in range(1, int(max_order) + 1):
                        zn = z ** order
                        value = weight * zn.real
                        if value != 0:
                            contributions[f'{stem}|weighted_cos{order}'].append(value)
                        if sig_f != sig_r:
                            value = weight * zn.imag
                            if value != 0:
                                contributions[f'{stem}|weighted_sin{order}'].append(value)
        result = {key: math.fsum(v) for key, v in contributions.items()}
        if not all((math.isfinite(v) for v in result.values())):
            raise ValueError('二面角特徴に非有限値があります。')
        return result
    return feature_function
