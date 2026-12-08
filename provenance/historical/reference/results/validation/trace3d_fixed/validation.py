"""固定した定義を、分子ごとの全raw特徴と最終列の両方で検証する。

このモジュールはfit・列選択・対象分子の変更を行わない。局所変形を
定義できない分子は、その変形だけをnot_applicableと明示する。
回転・並進・原子置換・鏡映の検査は全分子で必須である。
"""
from __future__ import annotations

import copy
import math
import time
from collections import Counter

import numpy as np

from .common_input import gasteiger_charges, validated_mol
from .features import raw_features, compare_raw
from .molecule import Molecule

VERSION = 'trace3d_fixed_validation_v2_20261116'
GROUPS = ('base_even', 'global', 'fixed_polarity', 'bond_polarity', 'graph3d',
          'angles', 'polar_joint3', 'torsion_even_odd', 'gasteiger')
RAW_RTOL = 1e-10
RAW_ATOL = 1e-10
STRESS_LEVELS = {'noise': 0.001, 'stretch': 0.01, 'bend': 1.0}
TORSION_ANGLES_DEG = (-30.0, 0.0, 30.0)


def _json_safe(value):
    """失敗時にも非有限値を隠さず、JSONに保存できる形で記録する。"""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _finite_mapping(values):
    return all(math.isfinite(float(v)) for v in values.values())


def _vector_close(expected, observed, *, tolerance=None, rtol=RAW_RTOL, atol=RAW_ATOL):
    try:
        rtol, atol = float(rtol), float(atol)
    except (TypeError, ValueError):
        return {'passed': False, 'reason': '許容誤差は有限の非負値が必要です。'}
    if not math.isfinite(rtol) or not math.isfinite(atol) or rtol < 0 or atol < 0:
        return {'passed': False, 'reason': '許容誤差は有限の非負値が必要です。'}
    a, b = np.asarray(expected, float), np.asarray(observed, float)
    if a.shape != b.shape:
        return {'passed': False, 'expected_shape': list(a.shape),
                'observed_shape': list(b.shape), 'reason': '列数が一致しません。'}
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return {'passed': False, 'reason': '非有限値があります。'}
    delta = np.abs(a - b)
    try:
        allowed = (atol + rtol * np.maximum(np.abs(a), np.abs(b)) if tolerance is None
                   else np.broadcast_to(np.asarray(tolerance, float), a.shape))
    except (TypeError, ValueError):
        return {'passed': False, 'reason': '許容幅の形または値が不正です。'}
    if np.any(allowed < 0) or not np.isfinite(allowed).all():
        return {'passed': False, 'reason': '許容幅が不正です。'}
    normalized = np.divide(delta, allowed, out=np.zeros_like(delta), where=allowed > 0)
    normalized = np.where((allowed == 0) & (delta != 0), np.inf, normalized)
    return {'passed': bool(np.all(normalized <= 1.0)),
            'n_failed': int(np.count_nonzero(normalized > 1.0)),
            'max_abs_difference': float(delta.max(initial=0.0)),
            'max_normalized_error': float(normalized.max(initial=0.0))}


def _compact_raw_comparison(result):
    fields = ('passed', 'n_keys', 'n_failed', 'max_abs_difference',
              'max_normalized_error', 'rtol', 'atol', 'mirror', 'groups')
    output = {key: result[key] for key in fields if key in result}
    # 正常時に全特徴名を保存しない。失敗箇所の詳細だけを残す。
    if not result.get('passed', False):
        output['worst'] = result.get('worst', [])[:8]
    return output


def _shared_signature(signature):
    """操作名・削除群だけを除き、共用する入力と定義の識別情報を比較する。"""
    fields = ('input_hash', 'schema_hash', 'basis_hash', 'standardized', 'dataset_hash', 'mode')
    if not isinstance(signature, dict) or any(key not in signature for key in fields):
        raise ValueError('consumerの共通入力識別情報が不足しています。')
    return {key: signature[key] for key in fields}


def validate_molecule(molecule, record, descriptor):
    """固定済みdescriptorで1分子を検証し、再開可能な小さいJSON結果を返す。

    正常終了のstatusはpassed、検査失敗や例外はfailed。局所変形の対象が
    なかった場合はgeometry内のnot_applicableとし、全分子の処理件数から
    除かない。物性予測精度、連続性の数学的証明、学習は検査の範囲外。
    """
    started = time.monotonic()
    checks, failures, geometry_rows, comparison_rows, vocabulary_rows = [], [], [], [], []
    gid = int(molecule.gdb_id)
    schema_hash = str(descriptor.schema_hash)
    names = tuple(descriptor.names)
    mean = np.asarray(descriptor.mean, float).copy()
    scale = np.asarray(descriptor.scale, float).copy()
    initial_input_hash = molecule.input_hash
    groups = {name: np.asarray(indices, int).copy() for name, indices in descriptor.groups.items()}
    raw_count = 0
    group_counts = {name: 0 for name in GROUPS}
    oov_count = 0
    not_selected_count = 0
    oov_active_l1 = 0.0

    def check(name, passed, detail=None):
        entry = {'name': name, 'passed': bool(passed)}
        if not passed:
            entry['detail'] = _json_safe(detail or {})
            failures.append(entry)
        checks.append({'name': name, 'passed': bool(passed)})
        return bool(passed)

    def exception(name, exc):
        check(name, False, {'exception': type(exc).__name__, 'message': str(exc)})

    def finish():
        check('descriptor_schema_and_scaler_unchanged',
              str(descriptor.schema_hash) == schema_hash and tuple(descriptor.names) == names
              and np.array_equal(descriptor.mean, mean) and np.array_equal(descriptor.scale, scale)
              and set(descriptor.groups) == set(groups)
              and all(np.array_equal(descriptor.groups[k], v) for k, v in groups.items()))
        check('source_input_unchanged', molecule.input_hash == initial_input_hash)
        return _json_safe({
            'version': VERSION, 'gdb_id': gid,
            'status': 'passed' if not failures else 'failed',
            'input_hash': initial_input_hash, 'schema_hash': schema_hash,
            'n_assignments': len(molecule.members), 'n_checks': len(checks),
            'n_passed': len(checks) - len(failures), 'n_failed': len(failures),
            'failures': failures, 'checks': checks, 'geometry': geometry_rows,
            'comparisons': comparison_rows, 'n_raw_features': raw_count,
            'vocabulary_diagnostics': vocabulary_rows,
            'raw_group_feature_counts': group_counts,
            'n_raw_features_outside_fixed_vocabulary': oov_count,
            'n_raw_features_outside_selected_columns': not_selected_count,
            'unseen_active_l1': oov_active_l1,
            'out_of_vocabulary_policy': '最終列へ追加しない。raw不変性検査では比較する。',
            'not_applicable': {row['kind']: row.get('reason') for row in geometry_rows
                               if row.get('status') == 'not_applicable'},
            'fit_run': False, 'training_run': False,
            'scope': '全raw特徴・固定列・共通入力・固定グラフ変形。予測精度や連続性の証明は対象外。',
            'elapsed_seconds': time.monotonic() - started})

    try:
        check('record_id_elements_coordinates',
              gid == int(record['gdb_id'])
              and tuple(molecule.elements) == tuple(record['elements'])
              and np.array_equal(molecule.coordinates, np.asarray(record['xyz'], float)))
        initial_charges = {}
        for index, member in enumerate(molecule.members):
            validated_mol(member)
            charge = gasteiger_charges(member)
            initial_charges[member.graph_hash] = charge
            check(f'chemical_state_and_charge_{index}',
                  np.isfinite(charge).all() and abs(float(charge.sum())) <= 1e-6
                  and int(member.formal_charges.sum()) == 0
                  and not np.any(member.radical_electrons))
        graph_hashes = sorted(initial_charges)
        restored = Molecule.from_dict(molecule.to_dict())
        check('serialization_roundtrip', restored.input_hash == initial_input_hash
              and np.array_equal(restored.coordinates, molecule.coordinates))
        check('nine_group_schema', set(groups) == set(GROUPS))
        all_indices = [int(i) for indices in groups.values() for i in indices]
        check('group_columns_partition_schema', sorted(all_indices) == list(range(len(names))))
        check('finite_positive_scaler', mean.shape == (len(names),) and scale.shape == mean.shape
              and np.isfinite(mean).all() and np.isfinite(scale).all() and np.all(scale > 0))
        evaluated = descriptor.evaluate(molecule)
        reference = evaluated.values
        raw_count = len(reference)
        counter = Counter(key.split('::', 1)[0] for key in reference)
        group_counts = {name: int(counter.get(name, 0)) for name in GROUPS}
        vocabulary_diagnostics = descriptor.vocabulary_diagnostics(reference)
        vocabulary_rows.append({'kind': 'baseline', **vocabulary_diagnostics})
        oov_count = int(vocabulary_diagnostics['n_unseen_active'])
        oov_active_l1 = float(vocabulary_diagnostics['unseen_active_l1'])
        not_selected_count = len(set(reference) - set(names))
        check('all_raw_features_finite', _finite_mapping(reference))
        check('raw_groups_known', set(counter) <= set(GROUPS))
        x = np.asarray(descriptor.project(reference, standardize=False), float)
        z = np.asarray(descriptor.project(reference, standardize=True), float)
        check('projection_and_scaling', _vector_close((x - mean) / scale, z, rtol=1e-12, atol=1e-12)['passed'])
        prediction, signature = descriptor.consumer(molecule, kind='prediction', standardize=True, evaluated=evaluated)
        stress, stress_signature = descriptor.consumer(molecule, kind='stress', standardize=True, evaluated=evaluated)
        shared_signature = _shared_signature(signature)
        check('prediction_shared_input', np.array_equal(prediction, z)
              and signature.get('kind') == 'prediction' and signature.get('drop_group') is None)
        check('stress_shared_input', np.array_equal(stress, z)
              and shared_signature == _shared_signature(stress_signature)
              and stress_signature.get('kind') == 'stress' and stress_signature.get('drop_group') is None)
        for group in GROUPS:
            keep = np.ones(len(names), bool)
            keep[groups[group]] = False
            removed, removal_signature = descriptor.consumer(
                molecule, kind='removal', drop_group=group, standardize=True, evaluated=evaluated)
            check('group_removal_' + group,
                  np.array_equal(removed, z[keep])
                  and shared_signature == _shared_signature(removal_signature)
                  and removal_signature.get('kind') == 'removal' and removal_signature.get('drop_group') == group,
                  {'group': group, 'retained_columns': int(np.count_nonzero(keep))})
    except Exception as exc:
        exception('baseline_input_and_descriptor', exc)
        return finish()

    signs = np.asarray([-1.0 if key.startswith('torsion_even_odd::') and '|weighted_sin' in key else 1.0
                        for key in names])

    def inspect_transformed(transformed, label, *, require_fixed_labels=True):
        raw = raw_features(transformed, descriptor.basis)
        check(label + '_all_raw_features_finite', _finite_mapping(raw))
        # 変形で現れた未知特徴も、既知だが列選択から外れた特徴と区別する。
        # 語彙を更新せず、件数・名前・絶対値和を変形ごとに保存する。
        vocabulary_rows.append({'kind': label, **descriptor.vocabulary_diagnostics(raw)})
        xx = np.asarray(descriptor.project(raw, standardize=False), float)
        zz = np.asarray(descriptor.project(raw, standardize=True), float)
        check(label + '_selected_values_finite', np.isfinite(xx).all() and np.isfinite(zz).all())
        check(label + '_same_scaling', _vector_close((xx - mean) / scale, zz, rtol=1e-12, atol=1e-12)['passed'])
        if require_fixed_labels:
            hashes = sorted(s.graph_hash for s in transformed.members)
            preserved = hashes == graph_hashes
            if preserved:
                preserved = all(np.array_equal(gasteiger_charges(s), initial_charges[s.graph_hash])
                                for s in transformed.members)
            check(label + '_chemical_labels_and_charges_fixed', preserved)
        return raw, xx, zz

    for kind in ('rotation', 'translation', 'permutation', 'mirror'):
        try:
            transformed, audit = molecule.deform(kind, seed=73)
            geometry_rows.append({'kind': kind, 'status': 'checked', 'audit': _json_safe(audit)})
            if not check(kind + '_geometry_valid', transformed is not None and bool(audit.get('valid')), audit):
                continue
            raw, xx, zz = inspect_transformed(transformed, kind, require_fixed_labels=kind != 'permutation')
            comparison = compare_raw(reference, raw, mirror=kind == 'mirror')
            comparison_rows.append({'kind': kind, **_compact_raw_comparison(comparison)})
            check(kind + '_full_raw_invariance_or_parity', comparison['passed'], _compact_raw_comparison(comparison))
            expected_raw = signs * x if kind == 'mirror' else x
            selected_result = _vector_close(expected_raw, xx)
            check(kind + '_fixed_columns_invariance_or_parity', selected_result['passed'], selected_result)
            # 中心化済みodd列の鏡映は単なる符号反転ではない。rawの誤差を
            # 同じscaleで伝播した許容幅を用い、微小stdによる偽の失敗を避ける。
            expected_z = (expected_raw - mean) / scale
            raw_allowed = RAW_ATOL + RAW_RTOL * np.maximum(np.abs(expected_raw), np.abs(xx))
            scaled_result = _vector_close(expected_z, zz, tolerance=raw_allowed / scale)
            check(kind + '_standardized_affine_contract', scaled_result['passed'], scaled_result)
            if kind == 'translation':
                rejected = False
                try:
                    descriptor.consumer(transformed, kind='stress', evaluated=evaluated)
                except (ValueError, TypeError):
                    rejected = True
                check('stale_evaluation_rejected_for_changed_coordinates', rejected)
        except Exception as exc:
            exception(kind + '_execution', exc)

    try:
        permutation = np.random.default_rng(730000 + gid).permutation(len(molecule.elements))
        changed_record = copy.deepcopy(record)
        changed_record['elements'] = [record['elements'][int(i)] for i in permutation]
        changed_record['xyz'] = np.asarray(record['xyz'], float)[permutation].tolist()
        # 電荷の教師値は再推定した入力にも渡さない。
        changed_record.pop('archived_mulliken', None)
        remapped, _ = Molecule.from_record(changed_record)
        expected_members = molecule.permuted(permutation)
        check('reparsed_permutation_assignment_set', remapped.input_hash == expected_members.input_hash)
        comparison = compare_raw(reference, raw_features(remapped, descriptor.basis))
        check('reparsed_permutation_full_raw', comparison['passed'], _compact_raw_comparison(comparison))
    except Exception as exc:
        exception('reparsed_permutation_execution', exc)

    try:
        local = molecule.local_spec()
    except Exception as exc:
        local = None
        exception('local_specification_selection', exc)
    for kind, level in STRESS_LEVELS.items():
        if kind == 'noise':
            spec = None
        elif local is None:
            # 選択例外は失敗として既に記録。適用外とは数えない。
            geometry_rows.append({'kind': kind, 'status': 'not_executed', 'reason': '局所変形の選択に失敗しました。'})
            continue
        else:
            spec = local.get(kind)
            if spec is None:
                geometry_rows.append({'kind': kind, 'status': 'not_applicable',
                    'reason': local.get('reason') or '変形可能な結合・角度がありません。'})
                continue
        try:
            transformed, audit = molecule.deform(kind, level=level, spec=spec, seed=73)
            geometry_rows.append({'kind': kind, 'status': 'checked', 'level': level,
                                  'spec': _json_safe(spec), 'audit': _json_safe(audit)})
            if not check(kind + '_geometry_valid', transformed is not None and bool(audit.get('valid')), audit):
                continue
            if kind == 'stretch':
                check('stretch_actual_delta', abs(float(audit['actual_delta_A']) - level) <= 1e-8
                      and float(audit['max_other_bond_delta_A']) <= 1e-8, audit)
            if kind == 'bend':
                check('bend_actual_delta', abs(float(audit['actual_delta_deg']) - level) <= 1e-7
                      and float(audit['max_bond_length_change_A']) <= 1e-8, audit)
            inspect_transformed(transformed, kind)
        except Exception as exc:
            exception(kind + '_execution', exc)

    try:
        spec = molecule.torsion_spec()
        if spec is None:
            geometry_rows.append({'kind': 'torsion', 'status': 'not_applicable',
                'reason': '全割当に共通する回転可能結合に、非縮退の分離可能な経路がありません。'})
        else:
            transformed_list, audits = molecule.torsion_scan(spec, TORSION_ANGLES_DEG)
            check('torsion_scan_complete', len(transformed_list) == len(audits) == len(TORSION_ANGLES_DEG))
            for index, (transformed, audit) in enumerate(zip(transformed_list, audits)):
                label = 'torsion_' + str(index)
                geometry_rows.append({'kind': 'torsion', 'status': 'checked', 'spec': _json_safe(spec), 'audit': _json_safe(audit)})
                if not check(label + '_geometry_valid', transformed is not None and bool(audit.get('valid')), audit):
                    continue
                check(label + '_actual_target', float(audit['wrapped_target_error_deg']) <= 1e-7, audit)
                inspect_transformed(transformed, label)
    except Exception as exc:
        exception('torsion_execution', exc)
    return finish()
