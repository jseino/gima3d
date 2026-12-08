"""逐次 v2.0.3・独立 stress/ViSNet・追加比較を読み取り専用で照合する。

学習の実行、途中結果の修復、元フォルダへの書き込みは行わない。
予測値から指標を再計算し、全条件を満たすまで paper_ready にしない。
"""
from pathlib import Path
import argparse
import copy
import csv
import html
import json
import math
import os
import textwrap

import numpy as np

import gima3d_parallel as parallel
from gima3d_next import core, train
from gima3d_next.run import target_context

VERSION = "GIMA3D_paper_completion_merge_v1.1.0"
TARGETS = ["mu", "alpha", "gap", "U0", "Cv"]
FAMILIES = ["xgboost", "residual_flat", "residual_block"]
EXTERNAL_METHODS = ["SOAP", "MBTR", "HDAD", "MBDF", "RDKit-All", "RDKit-FP+2D"]

read_json = parallel.read_json
write_json = parallel.write_json
sha_file = parallel.sha_file
digest = parallel.digest
require = parallel.require
under = parallel.under


def _plot_label(value):
    """採用仕様の表示名を保持し、長い名称だけを図中で折り返す。"""
    return textwrap.fill(str(value), width=31, break_long_words=False, break_on_hyphens=False)


def _display_name(method, metadata):
    """内部キーを論文の手法名へ代用しない。検証済みの実装名を必須にする。"""
    if method == "GIMA-3D":
        return "GIMA-3D"
    name = metadata.get("display_name")
    require(isinstance(name, str) and bool(name.strip()), "比較記述子の表示名が保存されていません: " + method)
    if method == "RDKit-All":
        require("stable subset" in name.lower() and name != method,
                "RDKit の安定部分集合を完全な All と表示できません。")
    if method == "HDAD":
        require("adapt" in name.lower(), "修正 HDAD の表示名に修正版であることがありません。")
    if method == "MBDF":
        require("six" in name.lower() or "6" in name,
                "MBDF の表示名に著者公開6成分版であることがありません。")
    return name


def _csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _single_panel(rows, output, stem, title, value_key, xlabel, *, error_key=None,
                  quantization=False, collision=False, subtitle=""):
    """論文幅7 inchでも10 pt以上を保つ独立パネル。合成図の縮小による可読性低下を避ける。"""
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    with plt.rc_context({"font.size": 10.5, "axes.titlesize": 12, "axes.labelsize": 10.5,
                         "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
                         "legend.fontsize": 10, "svg.fonttype": "none", "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(7, 6.2), layout="constrained")
        pos = np.arange(len(rows)); values = [float(row[value_key]) for row in rows]
        colors = ["#2166ac" if r["representation"] == "GIMA-3D" else
                  "#555555" if r.get("family") == "ViSNet" else "#5aae9b" for r in rows]
        ax.barh(pos, values, color=colors, alpha=.92)
        errors = [(j, float(row[error_key])) for j, row in enumerate(rows)
                  if error_key and row.get(error_key) is not None and float(row[error_key]) > 0.]
        if errors:
            ax.errorbar([values[j] for j, _ in errors], [j for j, _ in errors],
                        xerr=[sd for _, sd in errors], fmt="none", ecolor="black", capsize=3)
        labels = [textwrap.fill(row["representation"] + (" (1 seed)" if row.get("family") == "ViSNet" else ""),
                  width=29, break_long_words=False, break_on_hyphens=False) for row in rows]
        ax.set_yticks(pos, labels); ax.invert_yaxis()
        ax.set_title(title + ("\n" + subtitle if subtitle else ""), pad=12)
        ax.set_xlabel(textwrap.fill(xlabel, width=49, break_long_words=False))
        ax.set_xlim(left=0); ax.grid(axis="x", alpha=.2); ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        if collision:
            ax.set_xlim(0, 1)
        if quantization:
            points = [(j, float(row.get("quantization_rms_bound", 0.))) for j, row in enumerate(rows)
                      if float(row.get("quantization_rms_bound", 0.)) > 0.]
            if points:
                ax.plot([q for _, q in points], [j for j, _ in points], linestyle="none",
                        marker="|", markersize=13, markeredgewidth=2, color="#b04a00",
                        label="Quantization bound")
                ax.set_xlim(0, max(ax.get_xlim()[1], max(q for _, q in points) * 1.08))
                ax.legend(loc="best")
        paths = []
        for suffix in ("png", "pdf", "svg"):
            path = Path(output) / (stem + "." + suffix)
            fig.savefig(path, dpi=300)
            paths.append(path.name)
        plt.close(fig)
    return paths


def figure4(distributions, output, *, complete):
    """単位の異なる5物性は別パネルで示す。ViSNet 1 seed に架空の誤差棒を付けない。"""
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    rows = [r for r in distributions if r["family"] in {"residual_block", "ViSNet"}]
    if not rows:
        return []
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12,
                         "xtick.labelsize": 11, "ytick.labelsize": 11, "svg.fonttype": "none",
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 2, figsize=(19, 15), layout="constrained")
    title = "QM9 property prediction" if complete else "QM9 property prediction — incomplete results"
    fig.suptitle(title + "\nMean ± sample SD of five seeds; ViSNet: seed 42 only", fontsize=17)
    for ax, target in zip(axes.flat, TARGETS):
        current = [r for r in rows if r["target"] == target]
        if not current:
            ax.set_title(target + ": not completed")
            ax.set_axis_off()
            continue
        positions = np.arange(len(current))
        colors = ["#2166ac" if r["representation"] == "GIMA-3D" else "#555555" if r["family"] == "ViSNet" else "#5aae9b" for r in current]
        means = [r["mae_mean"] for r in current]
        errors = [(j, float(r["mae_sd"])) for j, r in enumerate(current)
                  if r.get("mae_sd") is not None and float(r["mae_sd"]) > 0.]
        labels = [_plot_label(r["representation"] + (" (1 seed)" if r["family"] == "ViSNet" else "")) for r in current]
        ax.barh(positions, means, color=colors, alpha=.92)
        if errors:
            ax.errorbar([means[j] for j, _ in errors], [j for j, _ in errors],
                        xerr=[sd for _, sd in errors], fmt="none", ecolor="black", capsize=3)
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()
        ax.set_title(target)
        ax.set_xlabel("Test MAE (" + current[0]["unit"] + ")")
        ax.set_xlim(left=0)
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
    axes.flat[-1].set_axis_off()
    axes.flat[-1].text(.03, .8, "Fixed 10,000-molecule QM9 cohort\nTrain / validation / test: 8,000 / 1,000 / 1,000\nGrouped ResidualMLP for fixed descriptors\nViSNet uses atomic numbers and QM9 coordinates\n\nModel capacity differs with feature dimension/group count.\nError bars describe seed variability on one fixed split.",
                       fontsize=13, va="top", transform=axes.flat[-1].transAxes, linespacing=1.6)
    paths = []
    for suffix in ("png", "pdf", "svg"):
        path = Path(output) / ("figure4_five_property_comparison." + suffix)
        fig.savefig(path, dpi=220, bbox_inches="tight")
        paths.append(path.name)
    plt.close(fig)
    for target in TARGETS:
        current = [r for r in rows if r["target"] == target]
        if current:
            paths += _single_panel(current, output, "figure4_" + target + "_panel",
                target + " property prediction" + (" — incomplete results" if not complete else ""),
                "mae_mean", "Test MAE (" + current[0]["unit"] + ")", error_key="mae_sd",
                subtitle="Mean ± sample SD of five seeds; ViSNet: seed 42")
    return paths


def figure3(comparison, output):
    """照合済みの段階別応答をまとめる。距離の大小を予測精度の順位に置き換えない。"""
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    stages, full = [], []
    for method in comparison["methods"]:
        display_name = _display_name(method["method"], method)
        rows = [{**row, "descriptor": method["method"], "representation": display_name}
                for row in method["summary"]]
        require(bool(rows), "階層比較の集計が空です。")
        stages.extend(rows)
        # 同じ列数の段階が複数ある場合は最後の完成表現を選ぶ。
        full.append(max(enumerate(rows), key=lambda item: (item[1]["n_columns"], item[0]))[1])
    _csv(Path(output) / "figure3_all_hierarchy_stages.csv", stages)
    _csv(Path(output) / "figure3_complete_representations.csv", full)
    metrics = [("torsion_amplitude_median", "Torsion response", "Median standardized RMS amplitude"),
               ("mirror_distance_median", "Mirror response", "Median standardized RMS distance"),
               ("torsion_collision_rate", "Conformer collisions", "Fraction of eligible torsion pairs"),
               ("mirror_collision_rate", "Mirror collisions", "Fraction of mirror pairs"),
               ("noise_distance_median_at_max", "Response to coordinate noise", "Median standardized RMS distance"),
               ("nearest_distance_p01", "Intermolecular separation", "First percentile of nearest-neighbor RMS distance")]
    with plt.rc_context({"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12,
                         "xtick.labelsize": 11, "ytick.labelsize": 11, "svg.fonttype": "none", "pdf.fonttype": 42}):
        fig, axes = plt.subplots(3, 2, figsize=(21, 16), layout="constrained")
        fig.suptitle("Descriptor response under matched QM9 transformations\nResponse magnitude describes sensitivity; it is not prediction accuracy\nOrange ticks: quantization bounds. Responses within a bound are unresolved.", fontsize=17)
        for ax, (key, title, label) in zip(axes.flat, metrics):
            values = [float(row[key]) for row in full]
            require(np.isfinite(values).all(), "Figure 3 の集計値が非有限です。")
            ax.barh(np.arange(len(full)), values,
                    color=["#2166ac" if r["representation"] == "GIMA-3D" else "#5aae9b" for r in full])
            ax.set_yticks(np.arange(len(full)), [_plot_label(r["representation"]) for r in full])
            ax.invert_yaxis()
            ax.set_title(title)
            ax.set_xlabel(label)
            ax.set_xlim(left=0)
            if key.endswith("collision_rate"):
                ax.set_xlim(0, 1)
                ax.text(.01, -.25, "Fixed collision threshold; see resolution flags in CSV.",
                        transform=ax.transAxes, fontsize=10)
            else:
                quantified = [(j, float(row.get("quantization_rms_bound", 0.)))
                              for j, row in enumerate(full) if float(row.get("quantization_rms_bound", 0.)) > 0.]
                if quantified:
                    ax.plot([bound for _, bound in quantified], [j for j, _ in quantified],
                            linestyle="none", marker="|", markersize=14, markeredgewidth=2,
                            color="#b04a00", label="Quantization bound")
                    ax.set_xlim(0, max(ax.get_xlim()[1], max(q for _, q in quantified) * 1.08))
                    ax.legend(loc="best", fontsize=10)
            ax.grid(axis="x", alpha=.2)
            ax.set_axisbelow(True)
        paths = []
        for suffix in ("png", "pdf", "svg"):
            path = Path(output) / ("figure3_descriptor_response_comparison." + suffix)
            fig.savefig(path, dpi=220, bbox_inches="tight")
            paths.append(path.name)
        plt.close(fig)
    for key, title, label in metrics:
        collision = key.endswith("collision_rate")
        paths += _single_panel(full, output, "figure3_" + key + "_panel", title,
            key, label + ("; fixed collision threshold" if collision else ""),
            quantization=not collision, collision=collision,
            subtitle="Matched QM9 transformations; raw response values" +
                     ("\nResponses within a quantization bound are unresolved" if not collision else ""))
    return paths


def _html_report(result, output):
    checks = "".join("<tr><td>" + html.escape(name) + "</td><td>" + html.escape(value["status"]) + "</td><td>" + html.escape(value.get("reason", "")) + "</td></tr>" for name, value in result["checks"].items())
    figures = "".join('<p><a href="' + html.escape(name, quote=True) + '">' + html.escape(name) + '</a></p>' for name in result.get("figures", []))
    content = f'''<!doctype html><meta charset="utf-8"><title>GIMA-3D 論文用計算の照合</title>
<style>body{{font:17px/1.7 sans-serif;max-width:1100px;margin:40px auto;padding:0 22px;color:#202a35}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bbc;padding:10px;text-align:left}}td{{overflow-wrap:anywhere}}code{{background:#eee}}img{{max-width:100%}}</style>
<h1>GIMA-3D 論文用計算の照合</h1>
<p>計算成果物の充足・整合性: <strong>{"合格" if result["paper_ready"] else "未完了または不整合あり"}</strong>。</p>
<p>現在の逐次 v2.0.3 の予測・9群除去、独立 stress、ViSNet、追加6記述子の比較を統合しています。この処理は学習を実行せず、元の結果を変更しません。</p>
<p>表の平均と標準偏差は各 seed のテスト指標から計算し、アンサンブル予測の指標とは区別しています。ViSNet は seed 42 の参照値です。固定した一つの分割の比較であり、異なる分割間の不確実性は評価していません。</p>
<table><tr><th>Check</th><th>Status</th><th>Details</th></tr>{checks}</table>
<p>論文本体は自動更新していません。旧 2,802 列・旧分子集合・旧 stress の数値、旧 EvenCharge/Chiral 比較は今回の結果に流用できません。2,756 列・9群の定義、今回の実装名と設定、実際に得られた結果へ置き換える必要があります。</p>
<p>各比較記述子の採用仕様と原法からの変更は descriptor_definitions.json と descriptor_definitions.csv に保存しています。HDAD は明示した修正版、MBDF は著者公開6成分版、RDKit の3D比較は WHIM・GETAWAY を定義から除いた stable subset です。元の完全な RDKit-All と同じ構成ではありません。自動的な追加の列除去・値補完・分子除外は行いません。</p>
<p>Figure 3 の距離・衝突率は保存した値をそのまま示します。公式実装の量子化に由来する分解能の限界は橙色の目印と CSV の quantization_rms_bound に示し、その範囲内の微小応答を鏡像識別などの物理的な応答と解釈しません。衝突率の固定閾値は変更していません。</p>
<p>各物性・指標の panel ファイルは幅7 inch、本文ラベル10.5 pt以上で出力しています。論文へ挿入する際はこれらの独立SVG/PDFを使用し、一覧用の大きな合成図をそのまま小さく縮小しないでください。</p>
{figures}<p>正確な値と各条件は同じフォルダ内の CSV、readiness.json、verified_provenance.json に保存しました。</p>'''
    (Path(output) / "paper_completion_report.html").write_text(content, encoding="utf-8")


def _metric_equal(recorded, actual, label):
    """丸め済み表示値ではなく保存された倍精度値を照合する。"""
    for key in ("target", "unit", "n"):
        require(recorded.get(key) == actual[key], f"{label}: {key} が一致しません。")
    for key in ("mae", "rmse", "r2"):
        a, b = recorded.get(key), actual[key]
        require((a is None and b is None) or
                (isinstance(a, (float, int)) and b is not None and
                 math.isfinite(a) and np.isclose(a, b, rtol=1e-8, atol=1e-10)),
                f"{label}: 保存指標 {key} と予測値からの再計算が一致しません。")


def prediction_metrics(path, row, ctx, target, representation, *, removed_group=None):
    """固定入力に対する分子 ID・目的値・単位および seed 指標を照合する。"""
    sub = target_context(ctx, target)
    seeds = row["seeds"]
    parallel._predictions(path, target, sub["target_units"][0], seeds,
                          bool(ctx["manifest"].get("synthetic", False)))
    per_seed = []
    with np.load(path, allow_pickle=False) as data:
        for split in ("valid", "test"):
            indices = np.asarray(ctx["splits"][split], dtype=int)
            expected_ids = np.asarray(ctx["gdb_ids"])[indices]
            require(np.array_equal(data[split + "_gdb_ids"], expected_ids),
                    "固定入力の分子順が一致しません: " + str(path))
            require(np.array_equal(data[split + "_target"], sub["y"][indices]),
                    "固定入力の目的値が一致しません: " + str(path))
            actual = train._metrics(sub, sub["y"][indices], data[split + "_prediction"])
            recorded = row.get(split + "_metrics", [])
            require(len(recorded) == 1, "保存指標が不足・重複しています。")
            _metric_equal(recorded[0], actual[0], f"{representation}/{target}/{split}")
        values = data["seed_test_predictions"]
        records = row.get("seed_test_metrics", [])
        require(len(records) == len(seeds), "seed 別保存指標が不足しています。")
        for seed, prediction, saved in zip(seeds, values, records):
            actual = train._metrics(sub, data["test_target"], prediction)[0]
            require(len(saved) == 1, "seed 別指標の出力数が一致しません。")
            _metric_equal(saved[0], actual, f"{representation}/{target}/seed {seed}")
            item = {"representation": representation, "family": row["family"],
                    "seed": int(seed), **actual}
            if removed_group is not None:
                item["removed_group"] = removed_group
            per_seed.append(item)
    distribution = {"representation": representation, "family": row["family"],
                    "target": target, "unit": sub["target_units"][0],
                    "n_seeds": len(seeds), "n_test": len(ctx["splits"]["test"])}
    if removed_group is not None:
        distribution["removed_group"] = removed_group
    for key in ("mae", "rmse", "r2"):
        numbers = [x[key] for x in per_seed if x[key] is not None]
        distribution[key + "_mean"] = float(np.mean(numbers)) if numbers else None
        distribution[key + "_sd"] = float(np.std(numbers, ddof=1)) if len(numbers) > 1 else None
    counts = [v for v in row.get("parameter_counts", []) if v is not None]
    distribution.update(parameters_min=min(counts) if counts else None,
                        parameters_max=max(counts) if counts else None)
    return per_seed, distribution


def discover_sequential(root, config, expected_identity):
    """latest ポインタだけを信用せず、直下から科学定義の一致する唯一の実行を選ぶ。"""
    root = Path(root)
    paths = [root] if (root / "run_identity.json").is_file() else sorted(
        p for p in root.iterdir() if p.is_dir() and (p / "run_identity.json").is_file()) if root.is_dir() else []
    candidates, rejected = [], []
    for path in paths:
        try:
            identity = read_json(path / "run_identity.json")
            require(identity.get("config") == config, "計算設定が異なります。")
            require(parallel.scientific_identity(identity) == parallel.scientific_identity(expected_identity),
                    "入力または科学計算ソースが異なります。")
            candidates.append(path)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            rejected.append({"path": str(path), "reason": str(exc)})
    require(len(candidates) == 1,
            f"逐次結果の一致候補は {len(candidates)} 件です。結果の実行フォルダを明示してください。\n" +
            json.dumps({"candidates": list(map(str, candidates)), "rejected": rejected}, ensure_ascii=False))
    return candidates[0]


def _verify_selection(training_base, summary, sub, cfg):
    selection = read_json(training_base / "selection.json")
    scores = {}
    valid = np.asarray(sub["splits"]["valid"], dtype=int)
    for row in summary["models"]:
        family = row["family"]
        predictions = [train._load_valid(training_base / family / f"seed_{seed}") for seed in cfg["seeds"]]
        require(all(p.shape == sub["Y"][valid].shape and np.isfinite(p).all() for p in predictions),
                "seed 別の検証予測の形状または有限性が不正です。")
        average = np.mean(predictions, axis=0)
        scores[family] = train._nmse(sub["Y"][valid], average)
        with np.load(under(training_base, row["predictions_file"]), allow_pickle=False) as saved:
            require(np.allclose(train._original_units(sub, average), saved["valid_prediction"], rtol=1e-8, atol=1e-7),
                    "モデルに保存した検証予測と集計した検証予測が一致しません。")
        require(np.isclose(scores[family], selection["valid_nmse_by_family"][family], rtol=1e-8, atol=1e-10),
                "検証予測から再計算したモデル選択指標が一致しません。")
    selected = min(cfg["models"], key=lambda family: (scores[family], cfg["models"].index(family)))
    require(selected == selection["selected_family"] == summary["selected_family"],
            "検証集合だけから再現した選択モデルが一致しません。")


def verify_sequential(run_dir, ctx, config, expected_identity=None):
    """300 学習の保存記録と全モデル bytes を検証する。元結果に seal は書かない。"""
    run_dir = Path(run_dir).resolve()
    identity = read_json(run_dir / "run_identity.json")
    receipt = read_json(run_dir / "input_receipt.json")
    synthetic = bool(ctx["manifest"].get("synthetic", False))
    cfg = parallel._config(config, synthetic=synthetic)
    require(parallel.scientific_receipt(receipt) == parallel.scientific_receipt(ctx["manifest"]),
            "逐次結果と現在の固定入力が一致しません。")
    require(identity.get("config") == config and read_json(run_dir / "paper_config.json") == config,
            "逐次結果の設定が一致しません。")
    require(identity.get("source_results") == receipt["source"] and
            identity.get("targets_sha256") == receipt["targets_sha256"], "逐次結果の入力識別情報が不一致です。")
    if expected_identity is not None:
        require(parallel.scientific_identity(identity) == parallel.scientific_identity(expected_identity),
                "逐次結果の科学計算ソースが配布版と一致しません。")
    if not synthetic:
        parallel.compatible_software(identity["software"])
        for name, expected in identity["source_hashes"].items():
            require(sha_file(under(run_dir / "source", name)) == expected,
                    "逐次結果の保存ソースが変更されています: " + name)
    require(read_json(run_dir / "stages/preflight.json").get("status") == "passed",
            "逐次結果の短い修正検証が未完了です。")
    for stage in ("prediction", "ablation"):
        require(read_json(run_dir / "stages" / (stage + ".json")).get("status") == "passed",
                "逐次結果の実行段階が未完了です: " + stage)
    require({p.name for p in (run_dir / "targets").iterdir() if p.is_dir()} == set(TARGETS),
            "逐次結果の物性フォルダが5物性と一致しません。")
    seed_rows, distributions, ablation_rows, ablation_distribution = [], [], [], []
    all_artifacts = []
    for target in TARGETS:
        artifacts, _ = parallel._validate_target(run_dir, target, receipt, cfg, True, identity)
        all_artifacts.extend(artifacts)
        base = run_dir / "targets" / target
        summary = read_json(base / "training/summary.json")
        _verify_selection(base / "training", summary, target_context(ctx, target), cfg)
        full_rows = {}
        for row in summary["models"]:
            expected_columns = list(range(receipt["n_features"]))
            for seed in cfg["seeds"]:
                record = read_json(base / "training" / row["family"] / f"seed_{seed}/completed.json")
                require(record["identity"]["column_indices"] == expected_columns,
                        "全特徴モデルの入力列が一致しません。")
            per_seed, dist = prediction_metrics(under(base / "training", row["predictions_file"]),
                                                row, ctx, target, "GIMA-3D")
            seed_rows.extend(per_seed)
            distributions.append(dist)
            full_rows[row["family"]] = per_seed
        ablation = read_json(base / "ablation/summary.json")
        for row in ablation["ablations"]:
            group = row["removed_group"]
            expected_columns = [i for i in range(receipt["n_features"]) if i not in set(ctx["groups"][group])]
            folder = base / "ablation" / ("drop_" + group)
            for seed in cfg["seeds"]:
                record = read_json(folder / f"seed_{seed}/completed.json")
                require(record["identity"]["column_indices"] == expected_columns,
                        "群除去の入力列が一致しません: " + group)
            per_seed, dist = prediction_metrics(folder / "predictions.npz", row, ctx, target,
                                                "GIMA-3D", removed_group=group)
            for item, full in zip(per_seed, full_rows[cfg["ablation_family"]]):
                require(item["seed"] == full["seed"], "対比較の seed が一致しません。")
                for metric in ("mae", "rmse", "r2"):
                    item["delta_" + metric] = item[metric] - full[metric] if item[metric] is not None else None
            for metric in ("mae", "rmse", "r2"):
                numbers = [item["delta_" + metric] for item in per_seed if item["delta_" + metric] is not None]
                dist["delta_" + metric + "_mean"] = float(np.mean(numbers)) if numbers else None
                dist["delta_" + metric + "_sd"] = float(np.std(numbers, ddof=1)) if len(numbers) > 1 else None
            ablation_rows.extend(per_seed)
            ablation_distribution.append(dist)
    inventory = []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file() or "feature_cache" in path.parts or "checkpoints" in path.parts:
            continue
        if path.name.endswith(".partial") or path.suffix not in {".json", ".npz", ".csv", ".py", ".txt"}:
            continue
        stat = path.stat()
        checksum = sha_file(path)
        require(path.stat().st_size == stat.st_size and path.stat().st_mtime_ns == stat.st_mtime_ns,
                "照合中に逐次結果が更新されました。完了後に再実行してください。")
        inventory.append({"path": str(path.relative_to(run_dir)), "size": stat.st_size, "sha256": checksum})
    return {"status": "passed", "run_dir": str(run_dir), "run_identity": identity,
            "input_receipt": receipt, "inventory": inventory, "model_artifacts": all_artifacts,
            "prediction_fits": len(seed_rows), "ablation_fits": len(ablation_rows),
            "seed_rows": seed_rows, "distributions": distributions,
            "ablation_rows": ablation_rows, "ablation_distributions": ablation_distribution}


def verify_stress(parallel_root, ctx, config, expected_identity, sequential_run=None):
    marker = Path(parallel_root) / "stress/parallel_completed.json"
    if marker.is_file():
        result = parallel.verify_worker(marker, config, verify_weights=True)
        require(result["role"] == "stress", "stress 以外の完了記録です。")
        require(parallel.scientific_identity(result["run_identity"]) ==
                parallel.scientific_identity(expected_identity), "stress の科学計算定義が異なります。")
        receipt = result["input_receipt"]
        run_dir = Path(result["run_dir"])
        inventory = result["inventory"]
    else:
        require(sequential_run is not None, "03 stress または逐次 stress の完了結果が必要です。")
        run_dir = Path(sequential_run)
        receipt = read_json(run_dir / "input_receipt.json")
        require(read_json(run_dir / "stages/stress.json").get("status") == "passed", "逐次 stress が未完了です。")
        inventory = [{"path": str(p.relative_to(run_dir)), "size": p.stat().st_size, "sha256": sha_file(p)}
                     for p in sorted((run_dir / "stress").rglob("*")) if p.is_file() and not p.name.endswith(".partial")]
    require(parallel.scientific_receipt(receipt) == parallel.scientific_receipt(ctx["manifest"]),
            "stress の固定入力が一致しません。")
    response = parallel._validate_stress(run_dir, receipt, config)
    summary = read_json(run_dir / "stress/stress_summary.json")
    train_ids = set(np.asarray(ctx["gdb_ids"])[np.asarray(ctx["splits"]["train"], dtype=int)].tolist())
    require(all(set(ids) <= train_ids for ids in summary["cohorts"].values()),
            "stress の分子集合に学習集合以外の分子があります。")
    return {"status": "passed", "run_dir": str(run_dir), "inventory": inventory,
            "table2": read_json(response / "table2_figure2_nine_group_responses.json"),
            "summary": summary}


def verify_visnet(parallel_root, ctx, config, expected_identity):
    import gima3d_visnet_run as visnet_run
    marker = visnet_run.verify_visnet(Path(parallel_root) / "visnet/visnet_completed.json", config)
    identity = marker["run_identity"]
    require(parallel.scientific_identity(identity["gima_contract"]) ==
            parallel.scientific_identity(expected_identity), "ViSNet の共通科学計算定義が異なります。")
    require(identity["source_hashes"] == visnet_run._module_hashes(),
            "ViSNet の実装が現在の 05 v1.0.1 と一致しません。")
    require(parallel.scientific_receipt(marker["input_receipt"]) ==
            parallel.scientific_receipt(ctx["manifest"]), "ViSNet の固定入力が一致しません。")
    root = Path(marker["run_dir"])
    visnet_run._check_saved_targets(root, marker["input_receipt"], identity["visnet_config"])
    seed_rows, distributions = [], []
    for target in TARGETS:
        base = root / "targets" / target / "training"
        summary = read_json(base / "summary.json")
        row = summary["models"][0]
        per_seed, dist = prediction_metrics(under(base, row["predictions_file"]), row, ctx, target, "ViSNet")
        seed_rows.extend(per_seed)
        distributions.append(dist)
    return {"status": "passed", "run_dir": str(root), "inventory": marker["inventory"],
            "seed_rows": seed_rows, "distributions": distributions, "prediction_fits": len(seed_rows)}


def _run_check(name, function, checks, provenance):
    try:
        result = function()
        checks[name] = {"status": "passed"}
        provenance[name] = result
        print(name + ": 照合完了", flush=True)
        return result
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError) as exc:
        checks[name] = {"status": "incomplete_or_invalid", "reason": type(exc).__name__ + ": " + str(exc)}
        print(name + ": " + checks[name]["reason"], flush=True)
        return None


def merge(input_dir, sequential_root, parallel_root, external_root, output_root, local_root,
          paper_config, *, strict=False, comparative_root=None):
    """現在の途中結果も診断可能。strict は完了後の最終提出時だけ True にする。"""
    ctx = core.load_context(input_dir, Path(local_root), paper_config)
    expected_identity = core.run_identity(paper_config)
    checks, provenance = {}, {}
    sequential_path = _run_check("sequential_discovery",
        lambda: discover_sequential(sequential_root, paper_config, expected_identity), checks, provenance)
    if sequential_path is not None:
        provenance.pop("sequential_discovery", None)
    seq = _run_check("GIMA_prediction_and_ablation",
        lambda: verify_sequential(sequential_path, ctx, paper_config, expected_identity)
        if sequential_path is not None else (_ for _ in ()).throw(ValueError("一致する逐次結果がありません。")), checks, provenance)
    stress = _run_check("GIMA_stress", lambda: verify_stress(parallel_root, ctx, paper_config,
                        expected_identity, sequential_path), checks, provenance)
    visnet = _run_check("ViSNet", lambda: verify_visnet(parallel_root, ctx, paper_config, expected_identity), checks, provenance)
    # 外部記述子検証器は追加計算モジュールに実装する。欠落時に完了扱いしない。
    ext = _run_check("external_descriptors", lambda: verify_external(external_root, ctx, paper_config), checks, provenance)
    comparative = _run_check("comparative_stress", lambda: verify_comparative_stress(
        external_root, ctx, stress["run_dir"] if stress else None, comparative_root), checks, provenance)
    if ext and comparative:
        _run_check("prediction_stress_descriptor_agreement",
            lambda: verify_definition_agreement(ext, comparative), checks, provenance)
    rows = sum((x["seed_rows"] for x in (seq, visnet, ext) if x is not None), [])
    distributions = sum((x["distributions"] for x in (seq, visnet, ext) if x is not None), [])
    result = {"version": VERSION, "status": "passed" if all(x["status"] == "passed" for x in checks.values()) else "incomplete",
              "paper_ready": all(x["status"] == "passed" for x in checks.values()), "checks": checks,
              "input_receipt": ctx["manifest"], "scientific_identity": parallel.scientific_identity(expected_identity),
              "counts": {"GIMA_prediction_fits": seq["prediction_fits"] if seq else 0,
                         "GIMA_ablation_fits": seq["ablation_fits"] if seq else 0,
                         "VisNet_fits": visnet["prediction_fits"] if visnet else 0,
                         "external_fits": ext["prediction_fits"] if ext else 0},
              "manuscript_text_updated": False,
              "descriptor_names": {d["method"]: d["display_name"] for d in ext["definitions"]} if ext else {},
              "quantization_interpretation": "Raw stress distances and fixed-threshold collision rates are retained. Responses within quantization_rms_bound are numerically unresolved.",
              "note": "paper_ready は計算成果物の整合性と充足性。論文本体の旧数値・旧方法の置換は別途必要。"}
    # 同じ出力先で途中診断と最終結果を混ぜず、過去の利用者ファイルは削除しない。
    report_hash = digest({"version": VERSION, "checks": checks,
                          "scientific_identity": result["scientific_identity"], "provenance": provenance})
    output = Path(output_root) / report_hash[:20]
    output.mkdir(parents=True, exist_ok=True)
    result["output_dir"] = str(output.resolve())
    result["report_identity_sha256"] = report_hash
    definitions = ext["definitions"] if ext else []
    write_json(output / "descriptor_definitions.json", definitions)
    _csv(output / "descriptor_definitions.csv", [{
        "descriptor": d["method"], "representation": d["display_name"],
        "raw_n_features": d["raw_n_features"], "selected_n_features": d["selected_n_features"],
        "engine_identity_sha256": digest(d["engine_identity"]),
        "settings_json": json.dumps(d["engine_identity"].get("settings", {}), ensure_ascii=False, sort_keys=True),
    } for d in definitions])
    _csv(output / "prediction_per_seed.csv", rows)
    _csv(output / "prediction_mean_sd.csv", distributions)
    _csv(output / "table3_mu_learner_comparison.csv", [r for r in distributions if r["target"] == "mu" and r["family"] in FAMILIES])
    _csv(output / "table4_five_property_comparison.csv", [r for r in distributions if r["family"] in {"residual_block", "ViSNet"}])
    if seq:
        _csv(output / "figure5_ablation_per_seed.csv", seq["ablation_rows"])
        _csv(output / "figure5_ablation_mean_sd.csv", seq["ablation_distributions"])
    if stress:
        _csv(output / "table2_figure2_GIMA_nine_groups.csv", stress["table2"])
    result["figures"] = figure4(distributions, output, complete=result["paper_ready"])
    if comparative:
        result["figures"] += figure3(comparative, output)
    _html_report(result, output)
    write_json(output / "readiness.json", result)
    write_json(output / "verified_provenance.json", provenance)
    write_json(output / "aggregation_inventory.json", {"files": [{"path": p.name, "sha256": sha_file(p), "size": p.stat().st_size}
        for p in sorted(output.iterdir()) if p.is_file() and p.name != "aggregation_inventory.json" and not p.name.endswith(".partial")]})
    print("集計結果:", output, "論文用計算の完了:", result["paper_ready"], flush=True)
    if strict and not result["paper_ready"]:
        raise RuntimeError("未完了または不整合があります。readiness.json の各項目を確認してください。元の計算結果は変更していません。")
    return result


def verify_external(root, ctx, config):
    import gima3d_external_run as external
    rows, distributions, methods, failures, definitions = [], [], [], [], []
    for method in EXTERNAL_METHODS:
        try:
            path = external.discover_method(root, method)
            checked = external.verify_method(path, ctx=ctx, verify_weights=True)
            require(checked.get("status") == "passed", "外部記述子の学習が未完了です: " + method)
            require(checked.get("fit_count") == 35, "外部記述子の学習数が35ではありません: " + method)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failures.append({"method": method, "reason": type(exc).__name__ + ": " + str(exc)})
            continue
        # verify_method は immutable train/models と今回の addon と固定論文設定を照合する。
        identity = read_json(Path(path) / "run_identity.json")
        require(digest(identity) == checked["identity_hash"], "検証後に比較記述子の定義が変わりました。")
        display_name = _display_name(method, identity["engine"])
        selected_schema = read_json(Path(path) / "features/schema.json")
        definitions.append({"method": method, "display_name": display_name,
            "engine_identity": identity["engine"],
            "raw_n_features": len(identity["engine_schema"]["names"]),
            "selected_n_features": len(selected_schema["names"]),
            "selected_schema_sha256": digest(selected_schema),
            "selection": selected_schema.get("selection"),
            "standardization": selected_schema.get("standardization")})
        summary = {k: v for k, v in checked.items() if k not in {"metrics", "summaries"}}
        summary["display_name"] = display_name
        methods.append(summary)
        for record in checked["metrics"]:
            item = dict(record)
            require(item.pop("display_name", None) == display_name, "予測結果の表示名と実装定義が不一致です。")
            item["representation"] = display_name
            rows.append(item)
        for record in checked["summaries"]:
            item = dict(record)
            require(item.pop("display_name", None) == display_name, "予測集計の表示名と実装定義が不一致です。")
            item["representation"] = display_name
            distributions.append(item)
    require(not failures, "外部記述子の未完了・不整合:\n" + json.dumps(failures, ensure_ascii=False))
    expected = {(method, target, family, seed) for method in EXTERNAL_METHODS for target in TARGETS
                for family in (FAMILIES if target == "mu" else ["residual_block"]) for seed in config["seeds"]}
    observed = [(r["descriptor"], r["target"], r["family"], r["seed"]) for r in rows]
    require(len(observed) == len(set(observed)) and set(observed) == expected,
            "外部6記述子の必要210学習が不足・重複しています。")
    return {"status": "passed", "methods": methods, "definitions": definitions, "seed_rows": rows,
            "distributions": distributions, "prediction_fits": len(rows)}


def verify_definition_agreement(external, comparison):
    """予測と stress が同じ実装・パラメータを使ったことを最終集計でも照合する。"""
    reference = {d["method"]: d["engine_identity"] for d in external["definitions"]}
    observed = {m["method"]: m["engine_identity"] for m in comparison["methods"] if m["method"] != "GIMA-3D"}
    require(reference == observed, "予測と stress の比較記述子定義が一致しません。")
    return {"status": "passed", "engine_identity_hashes": {m: digest(d) for m, d in reference.items()}}


def verify_comparative_stress(root, ctx, gima_stress_root, comparative_root=None):
    import gima3d_external_stress as comparison
    require(gima_stress_root is not None, "先に共通 GIMA stress の照合が必要です。")
    result = comparison.verify_completion_stress(ctx, root, gima_stress_root, output_root=comparative_root)
    require(result.get("status") == "passed", "記述子間 stress 比較が未完了です:\n" +
            json.dumps([{k: row[k] for k in ("method", "status", "reason") if k in row}
                        for row in result.get("methods", []) if row.get("status") != "passed"], ensure_ascii=False))
    methods = result.get("methods", [])
    require(len(methods) == 7 and {m["method"] for m in methods} == set(EXTERNAL_METHODS + ["GIMA-3D"]) and
            all(m.get("status") == "passed" for m in methods), "階層を含む7記述子の stress 比較が未完了です。")
    for method in methods:
        display_name = _display_name(method["method"], method)
        require(_display_name(method["method"], method["engine_identity"]) == display_name,
                "stress の表示名と実装定義が不一致です。")
        for row in method["summary"]:
            bound = row.get("quantization_rms_bound")
            require(isinstance(bound, (float, int)) and math.isfinite(bound) and bound >= 0,
                    "stress の量子化分解能が未記録または不正です。")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input-dir", "sequential-root", "parallel-root", "external-root", "output-root", "local-root", "config"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--comparative-root", default=None)
    args = parser.parse_args()
    merge(args.input_dir, args.sequential_root, args.parallel_root, args.external_root,
          args.output_root, args.local_root, read_json(args.config), strict=args.strict, comparative_root=args.comparative_root)


if __name__ == "__main__":
    main()
