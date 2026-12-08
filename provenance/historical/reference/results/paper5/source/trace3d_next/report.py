"""保存済み結果から、英語の図表と日本語の説明を生成する。計算は再実行しない。"""
from __future__ import annotations

import base64
import csv
import hashlib
import html
import json
import math
from pathlib import Path

import numpy as np


GROUP_LABELS = {
    'base_even': 'Local geometry', 'global': 'Global geometry',
    'fixed_polarity': 'Fixed polarity', 'bond_polarity': 'Bond polarity',
    'graph3d': 'Graph–3D', 'angles': 'Bond angles',
    'polar_joint3': 'Joint polarity', 'torsion_even_odd': 'Torsion (even + odd)',
    'gasteiger': 'Gasteiger charge', 'ALL': 'All features', 'all': 'All features',
}
FAMILY_LABELS = {'residual_flat': 'Flat ResidualMLP', 'residual_block': 'Block ResidualMLP',
                 'mlp': 'MLP', 'ridge': 'Ridge', 'xgboost': 'XGBoost'}
TARGET_LABELS = {'mu': 'Dipole moment', 'alpha': 'Polarizability', 'gap': 'HOMO–LUMO gap',
                 'U0': 'Atom-reference-corrected U0', 'Cv': 'Heat capacity'}
KIND_LABELS = {'noise': ('Coordinate noise', 'Noise standard deviation (Å)'),
               'stretch': ('Bond stretch', 'Bond-length change (Å)'),
               'bend': ('Angle bend', 'Bond-angle change (degree)'),
               'torsion': ('Torsion rotation', 'Absolute dihedral angle (degree)'),
               'mirror': ('Mirror reflection', 'Reflection state')}


def _load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.partial')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def _csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _number(value):
    if value is None or value == '':
        return '—'
    if isinstance(value, (float, np.floating)):
        return f'{value:.6g}'
    return str(value)


def _table(rows, columns):
    if not rows:
        return '<p>該当する計算結果はまだありません。</p>'
    header = ''.join('<th>' + html.escape(label) + '</th>' for _, label in columns)
    body = ''.join('<tr>' + ''.join('<td>' + html.escape(_number(row.get(key))) + '</td>'
                    for key, _ in columns) + '</tr>' for row in rows)
    return '<div class="table-wrap"><table><thead><tr>' + header + '</tr></thead><tbody>' + body + '</tbody></table></div>'


def _figure(fig, out, stem, caption, figures):
    import matplotlib.pyplot as plt
    for suffix in ('png', 'svg'):
        fig.savefig(out / (stem + '.' + suffix), dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    figures.append(stem)
    raw = base64.b64encode((out / (stem + '.png')).read_bytes()).decode('ascii')
    return '<figure><img alt="' + html.escape(stem) + '" src="data:image/png;base64,' + raw + '"><figcaption>' + html.escape(caption) + '</figcaption></figure>'


def _panels(n, width=6.0, height=4.5):
    import matplotlib.pyplot as plt
    nc = min(3, max(1, n))
    nr = math.ceil(n / nc)
    fig, axes = plt.subplots(nr, nc, figsize=(width * nc, height * nr), squeeze=False, constrained_layout=True)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, list(axes.flat[:n])


def _save_panels(fig, axes, out, stem, names, legend=False):
    """論文に貼る際に合成図全体を縮小せずに済む、各パネルの原寸出力。"""
    fig.canvas.draw()
    layout_engine = fig.get_layout_engine()
    fig.set_layout_engine('none')
    renderer = fig.canvas.get_renderer()
    for ax, name in zip(axes, names):
        visibility = {other: other.get_visible() for other in fig.axes}
        for other in fig.axes:
            other.set_visible(other is ax)
        added_legend = ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=11) if legend and ax.get_legend() is None else None
        box = ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted()).padded(.08)
        safe_name = ''.join(c if c.isalnum() or c in '_-' else '_' for c in str(name))
        for suffix in ('png', 'svg'):
            fig.savefig(out / (stem + '_' + safe_name + '.' + suffix), dpi=200, bbox_inches=box, facecolor='white')
        if added_legend is not None:
            added_legend.remove()
        for other, visible in visibility.items():
            other.set_visible(visible)
    fig.set_layout_engine(layout_engine)


def _training_rows(summary, label):
    ensemble, per_seed, distribution, parameters = [], [], [], []
    for model in summary.get('models', []):
        family = model['family']
        model_label = label + ' / ' + FAMILY_LABELS.get(family, family)
        common = {'representation': label, 'family': family, 'model': model_label,
                  'n_seeds': model.get('n_seeds', len(model.get('seeds', [])))}
        for split in ('valid', 'test'):
            for row in model.get(split + '_metrics', []):
                ensemble.append({**common, 'split': split, 'aggregation': 'prediction_ensemble', **row})
        seed_metrics = model.get('seed_test_metrics', [])
        if len(seed_metrics) != len(model.get('seeds', [])):
            raise ValueError('seed別指標とseed一覧の数が一致しません。')
        for seed, rows in zip(model.get('seeds', []), seed_metrics):
            per_seed.extend({**common, 'seed': seed, 'split': 'test', **row} for row in rows)
        for metric in model.get('test_metrics', []):
            name = metric['target']
            matching = [r for values in seed_metrics for r in values if r['target'] == name]
            row = {**common, 'target': name, 'unit': metric['unit'], 'n_test': metric['n']}
            for key in ('mae', 'rmse', 'r2'):
                values = [r[key] for r in matching if r.get(key) is not None]
                row[key + '_mean'] = float(np.mean(values)) if values else None
                row[key + '_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            distribution.append(row)
        counts = [v for v in model.get('parameter_counts', []) if v is not None]
        parameters.append({**common, 'targets': ', '.join(r['target'] for r in model.get('test_metrics', [])), 'n_features': summary.get('n_features'),
                           'parameters_min': min(counts) if counts else None,
                           'parameters_max': max(counts) if counts else None,
                           'selected_by_validation': family == summary.get('selected_family')})
    return ensemble, per_seed, distribution, parameters


def _prediction_plot(rows, distribution, out, figures):
    test = [r for r in rows if r['split'] == 'test']
    if not test:
        return ''
    targets = list(dict.fromkeys(r['target'] for r in test))
    fig, axes = _panels(len(targets), height=5.3)
    colors = ['#236b8e', '#dc7d34', '#5d9360', '#9770aa', '#bb5566', '#6c8893']
    for ax, target in zip(axes, targets):
        values = [r for r in test if r['target'] == target]
        xs = np.arange(len(values))
        means, sds = [], []
        for value in values:
            match = next((r for r in distribution if r['model'] == value['model'] and r['target'] == target), None)
            means.append(match['mae_mean'] if match and match['mae_mean'] is not None else value['mae'])
            sds.append(match['mae_sd'] if match and match['mae_sd'] is not None else 0.)
        ax.bar(xs, means, yerr=sds, capsize=4, color=[colors[i % len(colors)] for i in xs], alpha=.82,
               label='Individual-seed MAE: mean ± SD')
        ax.scatter(xs, [v['mae'] for v in values], marker='D', s=38, c='black', zorder=3, label='Prediction ensemble MAE')
        ax.set_xticks(xs, [v['model'].replace(' / ', '\n') for v in values], rotation=30, ha='right')
        ax.set_ylabel('Test MAE (' + values[0]['unit'] + ')')
        ax.set_title(TARGET_LABELS.get(target, target) + ' (' + target + ')')
        ax.grid(axis='y', alpha=.22)
        ax.set_axisbelow(True)
    axes[0].legend(fontsize=10)
    _save_panels(fig, axes, out, 'prediction_mae', targets, legend=True)
    return _figure(fig, out, 'prediction_mae', '物性ごとのテストMAE。棒とエラーバーは各seedの指標の平均±標本標準偏差、黒い菱形は予測値を平均したensembleのMAEを示す。1 seedの場合、標準偏差は推定しない。', figures)


def _ablation(summary, out, figures):
    rows = []
    for entry in summary.get('ablations', []):
        for metric in entry.get('test_metrics', []):
            target = metric['target']
            full = summary.get('full_model_by_target', {}).get(target) or summary['full_model_metrics']
            full_seeds = dict(zip(full['seeds'], full['seed_test_metrics']))
            changed = dict(zip(entry['seeds'], entry['seed_test_metrics']))
            if set(full_seeds) != set(changed):
                raise ValueError('群除去と全列モデルのseedが一致しません。')
            paired = []
            individual = []
            for seed in full['seeds']:
                original = next(m for m in full_seeds[seed] if m['target'] == target)
                removed = next(m for m in changed[seed] if m['target'] == target)
                paired.append(removed['mae'] - original['mae'])
                individual.append(removed['mae'])
            rows.append({'removed_group': entry['removed_group'], 'group_label': GROUP_LABELS.get(entry['removed_group'], entry['removed_group']),
                         'n_removed': entry['n_removed'], 'n_remaining': entry['n_features'],
                         'family': entry['family'], **metric,
                         'seed_mae_mean': float(np.mean(individual)),
                         'paired_delta_mae_mean': float(np.mean(paired)),
                         'paired_delta_mae_sd': float(np.std(paired, ddof=1)) if len(paired) > 1 else None,
                         'n_seeds': len(paired)})
    _csv(out / 'ablation_metrics.csv', rows)
    if not rows:
        return '', rows
    targets = list(dict.fromkeys(r['target'] for r in rows))
    fig, axes = _panels(len(targets), width=6.6, height=5.5)
    for ax, target in zip(axes, targets):
        values = [r for r in rows if r['target'] == target]
        y = np.arange(len(values))
        delta = [r['paired_delta_mae_mean'] for r in values]
        errors = [r['paired_delta_mae_sd'] or 0. for r in values]
        ax.barh(y, delta, xerr=errors, capsize=3, color=['#b55243' if v > 0 else '#337c9b' for v in delta])
        ax.set_yticks(y, [r['group_label'] for r in values])
        ax.invert_yaxis()
        ax.axvline(0, c='black', lw=.8)
        ax.set_xlabel('Test MAE change (' + values[0]['unit'] + ')')
        ax.set_title(TARGET_LABELS.get(target, target) + ' (' + target + ')')
        ax.grid(axis='x', alpha=.2)
    _save_panels(fig, axes, out, 'group_ablation', targets)
    chart = _figure(fig, out, 'group_ablation', '群ごとの列を除いて再学習したときの、同じseedの全列モデルに対するテストMAEの差。棒とエラーバーは対応するseed差の平均±標本標準偏差。正の値は群除去による誤差の増加を示す。記述子は再fitしない。各群の因果的寄与を表すものではない。', figures)
    return chart, rows


def _stress(summary, run_dir, out, figures):
    result = Path(summary.get('result_dir', ''))
    # 返送ZIPを別端末に展開した場合にも、解析hashで同じ相対位置を解決する。
    if not result.is_dir():
        result = run_dir / 'stress' / 'responses' / summary['analysis_hash'][:20]
    descriptor_path = result / 'descriptor_response_summary.json'
    if not descriptor_path.is_file():
        raise FileNotFoundError('合格と記録されたstressの集計がありません: ' + str(descriptor_path))
    rows = _load(descriptor_path)
    _csv(out / 'stress_descriptor_response.csv', rows)
    text = ''
    kinds = list(dict.fromkeys(r['kind'] for r in rows))
    if rows:
        fig, axes = _panels(len(kinds), width=6.8, height=5.2)
        # Allを含む全群を表示する。凡例は外側にまとめ、文字を縮小しない。
        groups = list(dict.fromkeys(r['group'] for r in rows))
        for ax, kind in zip(axes, kinds):
            for group in groups:
                values = sorted((r for r in rows if r['kind'] == kind and r['group'] == group), key=lambda r: r['level'])
                if not values:
                    continue
                ax.plot([r['level'] for r in values], [r['mean'] for r in values], marker='o', markersize=3,
                        linewidth=2.3 if group.lower() == 'all' else 1.4, label=GROUP_LABELS.get(group, group))
            title, xlabel = KIND_LABELS.get(kind, (kind, 'Perturbation level'))
            n = sorted({r['n'] for r in rows if r['kind'] == kind})
            ax.set_title(title + ' (n=' + '/'.join(map(str, n)) + ')')
            ax.set_xlabel(xlabel)
            ax.set_ylabel('Mean standardized feature RMS change')
            ax.grid(alpha=.2)
        axes[-1].legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=11)
        _save_panels(fig, axes, out, 'stress_descriptor', kinds, legend=True)
        text += _figure(fig, out, 'stress_descriptor_response', '構造摂動に対する、9情報群および全列の標準化記述子のRMS変化。局所幾何群も含む。各変形ではグリッド全体で同じ適用可能分子を用い、対象数をパネル内に示す。', figures)
    paper_path = result / 'table2_figure2_nine_group_responses.json'
    if paper_path.is_file():
        paper = [{**row, 'group_label': GROUP_LABELS.get(row['group'], row['group'])} for row in _load(paper_path)]
        _csv(out / 'table2_nine_group_responses.csv', paper)
        fields = [('torsion_amplitude_median', 'Torsion amplitude median'),
                  ('mirror_distance_median', 'Mirror distance median'),
                  ('noise_distance_median_at_max', 'Noise response median at max level')]
        fig, axes = _panels(len(fields), width=6.2, height=5.7)
        for ax, (key, title) in zip(axes, fields):
            selected = [r for r in paper if r.get(key) is not None]
            ax.barh(np.arange(len(selected)), [r[key] for r in selected], color='#327d9b')
            ax.set_yticks(np.arange(len(selected)), [r['group_label'] for r in selected])
            ax.invert_yaxis()
            ax.set_title(title)
            ax.set_xlabel('Standardized feature RMS distance')
            ax.grid(axis='x', alpha=.2)
        _save_panels(fig, axes, out, 'figure2', [key for key, _ in fields])
        text += _figure(fig, out, 'figure2_nine_group_responses', '局所幾何を含む9情報群と全列の構造変換応答。torsion振幅は各親分子の全配座対の最大RMS距離の中央値。mirrorは鏡映前後の距離、noiseは指定した最大強度における距離の中央値を示す。各パネルは異なる試験であり、値の大小を同じ物理的変形量の比較とは解釈しない。', figures)
        text += _table(paper, [('group_label', 'Information group'), ('n_columns', 'Columns'),
                 ('n_torsion_parents', 'Torsion n'), ('torsion_amplitude_median', 'Torsion amplitude median'),
                 ('torsion_responsive_fraction', 'Torsion responsive fraction'),
                 ('torsion_pairwise_spearman_median', 'Torsion Spearman median'),
                 ('torsion_collision_rate', 'Torsion collision rate'),
                 ('n_mirror_parents', 'Mirror n'), ('mirror_distance_median', 'Mirror distance median'),
                 ('mirror_collision_rate', 'Mirror collision rate')])
    prediction_path = result / 'prediction_response_summary.json'
    if summary.get('prediction_responses'):
        if not prediction_path.is_file():
            raise FileNotFoundError('stressの予測応答集計がありません。')
        prediction = _load(prediction_path)
        _csv(out / 'stress_prediction_response.csv', prediction)
        targets = list(dict.fromkeys(r['target'] for r in prediction))
        # 変形ごとに横軸の単位が異なるので、同じ軸に重ねない。
        for kind in kinds:
            if not targets:
                break
            fig, axes = _panels(len(targets), height=4.2)
            title, xlabel = KIND_LABELS.get(kind, (kind, 'Perturbation level'))
            for ax, target in zip(axes, targets):
                values = sorted((r for r in prediction if r['kind'] == kind and r['target'] == target), key=lambda r: r['level'])
                if not values:
                    ax.set_visible(False)
                    continue
                ax.plot([r['level'] for r in values], [r['mean'] for r in values], 'o-', c='#236b8e')
                ax.set_title(target + ': ' + title)
                ax.set_xlabel(xlabel)
                ax.set_ylabel('Mean absolute prediction shift (' + values[0]['unit'] + ')')
                ax.grid(alpha=.2)
            text += _figure(fig, out, 'stress_prediction_' + kind, '固定予測器の出力の変化量。元の構造の予測との差であり、変形後構造に対する予測誤差・MAEではない。変形後のDFT正解値は使用していない。', figures)
    return text


def run_report(run_dir, config=None):
    """正常終了済みの段階のみ図表化。未実行・失敗した段階は明示する。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 13, 'axes.titlesize': 14, 'axes.labelsize': 13,
                         'xtick.labelsize': 11, 'ytick.labelsize': 12,
                         'legend.fontsize': 11, 'svg.fonttype': 'none'})
    run_dir = Path(run_dir).resolve()
    out = run_dir / 'report'
    out.mkdir(parents=True, exist_ok=True)
    config = config or {}
    figures, sources, stages = [], {}, []
    ensemble, seeds, distribution, parameters = [], [], [], []
    synthetic = False
    training_paths = []
    if (run_dir / 'targets').is_dir():
        target_names = config.get('targets') or [p.name for p in sorted((run_dir / 'targets').iterdir()) if p.is_dir()]
        training_paths += [(run_dir / 'targets' / t / 'training' / 'summary.json', 'TRACE-3D', t) for t in target_names]
    else:
        training_paths.append((run_dir / 'training' / 'summary.json', 'TRACE-3D', ''))
    training_paths += [(p, p.parent.parent.name.replace('_', '+'), '') for p in sorted((run_dir / 'baselines').glob('*/training/summary.json'))]
    training_paths += [(p, p.parents[3].name.replace('_', '+'), p.parents[1].name) for p in sorted((run_dir / 'baselines').glob('*/targets/*/training/summary.json'))]
    for path, label, target_label in training_paths:
        stage_label = label + ' prediction' + (' / ' + target_label if target_label else '')
        if not path.exists():
            stages.append({'stage': stage_label, 'status': 'not_run', 'reason': ''})
            continue
        summary = _load(path)
        sources[str(path.relative_to(run_dir))] = _sha(path)
        status = summary.get('status', 'unknown')
        stages.append({'stage': stage_label, 'status': status, 'reason': summary.get('reason', '')})
        if status != 'passed':
            continue
        if summary.get('test_used_for_selection') is not False:
            raise ValueError('テスト集合をモデル選択に使用していないことを確認できません。')
        synthetic = synthetic or bool(summary.get('input_manifest', {}).get('synthetic'))
        a, b, c, d = _training_rows(summary, label)
        ensemble += a; seeds += b; distribution += c; parameters += d
    _csv(out / 'prediction_ensemble_metrics.csv', ensemble)
    _csv(out / 'prediction_individual_seed_metrics.csv', seeds)
    _csv(out / 'prediction_seed_mean_sd.csv', distribution)
    _csv(out / 'model_parameters.csv', parameters)
    body = '<h1>TRACE-3D 検証結果</h1>'
    if synthetic:
        body += '<p class="warning">このレポートには合成データのソフトウェアテスト結果が含まれます。論文用QM9の計算結果ではありません。</p>'
    body += '<p>正常終了した段階の保存結果を集計しています。未実行または失敗した段階は結果として扱いません。図・表内の表記は英語、説明は日本語です。</p>'
    body += '<h2>物性予測</h2><p>本文対象は μ、α、HOMO–LUMO gap、U₀、Cᵥの5物性です。物性ごとに独立して学習します。gapはHartreeからmeVに変換し、U₀は固定の原子参照エネルギーの和を差し引いてmeVに変換します。この変換は目的値へのfitを含みません。単位と変換定義はinput_receipt.jsonに記録します。モデル選択・早期停止には検証集合だけを用います。</p><p>このレポートは今回実行した検証範囲の結果です。未実行の比較記述子や論文の全実験が完了したことを意味しません。</p>'
    body += _prediction_plot(ensemble, distribution, out, figures)
    body += '<h3>個別seedの指標の平均とばらつき</h3><p>標準偏差はseed間の標本標準偏差です。同じ固定分割の繰り返しであり、データ分割に対する不確かさや信頼区間ではありません。1 seedの場合は標準偏差を表示しません。</p>'
    body += _table(distribution, [('model', 'Model'), ('target', 'Target'), ('unit', 'Unit'), ('n_seeds', 'Seeds'), ('n_test', 'Test n'), ('mae_mean', 'MAE mean'), ('mae_sd', 'MAE SD'), ('rmse_mean', 'RMSE mean'), ('rmse_sd', 'RMSE SD'), ('r2_mean', 'R² mean'), ('r2_sd', 'R² SD')])
    body += '<h3>予測ensembleの指標</h3><p>同じ分子に対するseed別予測を平均してから指標を計算しています。上のseed別指標の平均とは異なります。</p>'
    body += _table(ensemble, [('model', 'Model'), ('split', 'Split'), ('target', 'Target'), ('unit', 'Unit'), ('n', 'n'), ('mae', 'MAE'), ('rmse', 'RMSE'), ('r2', 'R²')])
    body += '<h3>入力列数とパラメータ数</h3>'
    body += _table(parameters, [('model', 'Model'), ('targets', 'Target'), ('n_features', 'Features'), ('parameters_min', 'Parameters min'), ('parameters_max', 'Parameters max'), ('n_seeds', 'Seeds'), ('selected_by_validation', 'Selected by validation')])
    ablation_paths = [run_dir / 'targets' / t / 'ablation' / 'summary.json' for t in target_names] if (run_dir / 'targets').is_dir() else [run_dir / 'ablation' / 'summary.json']
    pooled_ablation = {'ablations': [], 'full_model_by_target': {}}
    for path in ablation_paths:
        summary = _load(path) if path.exists() else {'status': 'not_run'}
        if path.exists():
            sources[str(path.relative_to(run_dir))] = _sha(path)
        stages.append({'stage': 'Group ablation' + (' / ' + path.parents[1].name if (run_dir / 'targets').is_dir() else ''), 'status': summary.get('status', 'unknown'), 'reason': summary.get('reason', '')})
        if summary.get('status') != 'passed':
            continue
        pooled_ablation['ablations'] += summary.get('ablations', [])
        full = summary['full_model_metrics']
        for row in full['test_metrics']:
            pooled_ablation['full_model_by_target'][row['target']] = full
    body += '<h2>群除去による再学習</h2>'
    if pooled_ablation['ablations']:
        chart, rows = _ablation(pooled_ablation, out, figures)
        body += chart + _table(rows, [('group_label', 'Removed group'), ('n_removed', 'Removed columns'), ('n_remaining', 'Remaining columns'), ('target', 'Target'), ('unit', 'Unit'), ('seed_mae_mean', 'Seed mean MAE'), ('paired_delta_mae_mean', 'Paired ΔMAE mean'), ('paired_delta_mae_sd', 'Paired ΔMAE SD'), ('n_seeds', 'Seeds')])
    else:
        body += '<p>この段階の正常終了結果はまだありません。</p>'
    for stage, relative in [('Stress response', 'stress/stress_summary.json')]:
        path = run_dir / relative
        summary = _load(path) if path.exists() else {'status': 'not_run'}
        if path.exists():
            sources[relative] = _sha(path)
        stages.append({'stage': stage, 'status': summary.get('status', 'unknown'), 'reason': summary.get('reason', '')})
        body += '<h2>構造摂動応答</h2>'
        if summary.get('status') != 'passed':
            body += '<p>この段階の正常終了結果はまだありません。</p>'
            continue
        body += _stress(summary, run_dir, out, figures)
        body += '<p>' + html.escape(summary.get('interpretation', '')) + '</p>'
        body += _table([{'kind': key, 'n': n} for key, n in summary.get('n_applicable_by_kind', {}).items()], [('kind', 'Perturbation'), ('n', 'Applicable molecules')])
    body += '<h2>実行状態</h2>' + _table(stages, [('stage', 'Stage'), ('status', 'Status'), ('reason', 'Reason')])
    body += '<p>実験条件と入力の識別情報はrun_identity.json、input_receipt.jsonおよび各段階のsummary.jsonに保存されています。図のSVG・PNG、表のCSVも同じreportフォルダに保存します。</p>'
    document = '<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TRACE-3D validation report</title><style>body{font:16px/1.7 system-ui,sans-serif;color:#172b3a;margin:32px auto;max-width:1500px;padding:0 24px}h1,h2{color:#164b68}h2{margin-top:2em;border-bottom:1px solid #b8ccd7}p{max-width:1100px}.warning{background:#fff1d6;padding:16px;border-left:5px solid #ac6a00}img{width:100%;height:auto}figure{margin:24px 0}figcaption{font-size:15px;margin-top:8px}.table-wrap{overflow:auto}table{border-collapse:collapse;font-size:15px;margin:16px 0;width:100%}th,td{padding:8px 10px;border-bottom:1px solid #d7e1e7;text-align:right;white-space:nowrap}th{background:#e7f0f5}th:first-child,td:first-child{text-align:left}tbody tr:nth-child(even){background:#f7fafc}</style><body>' + body + '</body></html>'
    (out / 'TRACE3D_Validation_Report.html').write_text(document, encoding='utf-8')
    result = {'status': 'passed', 'report_generated': True, 'all_reported_stages_passed': all(s['status'] == 'passed' for s in stages),
              'stages': stages, 'contains_synthetic_test_data': synthetic, 'input_summary_sha256': sources,
              'figures': figures, 'n_ensemble_metric_rows': len(ensemble), 'n_seed_metric_rows': len(seeds),
              'report_file': str(out / 'TRACE3D_Validation_Report.html')}
    _write_json(out / 'summary.json', result)
    return result
