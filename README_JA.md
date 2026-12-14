# GIMA-3D：公開用Pythonコード

GIMA-3Dの九群記述子、物性予測、群除去、構造変形試験、比較手法、および論文結果の再集計をまとめた参照実装です。バージョン`1.0.0rc3`では、完全性を確認した論文の原入力を、現在のGIMAコードから明示的に読み込む経路を追加しました。実行コードの名前空間は`gima3d`です。

[English README](README.md) / [詳しい再現手順](docs/REPRODUCIBILITY_JA.md) / [名称変更と過去データ](docs/NAMESPACE_MIGRATION_JA.md)


## 論文に対応するファイル

- [GitHubリポジトリ](https://github.com/jseino/gima3d)のソフトウェア版は `1.0.0rc3` です。予測・群除去・比較手法の評価・構造変形の保存記録は [provenance/historical/reference/results](provenance/historical/reference/results/) にあります。
- 分子入力、分割、10,000行×2,756列の特徴量行列、前処理の情報と検証記録はデータ版 `1.0.0` に収録しています。
- [論文の図](artifacts/chemrxiv/README.md)にFigure 1のPDFと、Figures 2–5の作図コード・数値を収録しています。計算記録からの再集計には後述の `reaggregate` を使います。

## 確定した論文の原入力を使う

データ配布版には、論文で実際に使用した原入力109ファイル、原計算の詳細検証記録、workstationでの独立再計算を収録しています。原入力を確認する例です。

```bash
PAPER_INPUT=/absolute/path/to/gima3d_paper_data/paper_input
python -m gima3d verify-input --input-kind historical-paper --input-dir "$PAPER_INPUT"
```

再学習には`configs/paper_original_input.json`を指定します。この設定は論文の学習条件を保持し、入力種別`historical-paper`を明示しています。原ファイルと数値を保持したまま、現在のGIMAオブジェクトへメモリ上で対応づけます。[原入力を使う詳しい手順](docs/PAPER_INPUT_RELEASE_JA.md)を参照してください。

独立に`prepare --mode paper`を実行した結果は、浮動小数点の微小差により元の行列・schemaとSHA256が異なる場合があります。nativeの入力検査は固定数値条件との厳密照合です。論文の保存結果に対応する再現には、上記の原入力を使用します。


## 最初に実行する例

Python 3.12または3.13を使い、このリポジトリを作業ディレクトリにします。全計算の基準環境はLinuxです。WindowsではWSL2を利用できます。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[analysis,dev]"
python -m gima3d doctor
python -m gima3d verify-source
python -m gima3d demo --schema artifacts/frozen/descriptor_schema.json --output-dir outputs/demo
python -m pytest -q
```

同梱した実在QM9四分子から、論文と同じ数値定義の2,756列の記述子を計算します。生の記述子、標準化後の記述子、列名・群・訓練平均・標準偏差、幾何変換の検査結果を出力します。この例ではダウンロードは不要です。`--schema`を省略すると、72列のsmoke定義を使用します。

`verify-source`は、現在の配布ソースのハッシュを現行source manifestと照合します。名称変更前後の確認は別途実施し、`provenance/historical/verification_rc2/namespace_audit.json`と`provenance/historical/verification_rc2/native_smoke_rename_equivalence.json`に記録しています。ZIPの全ファイル照合は`python scripts/verify_release.py`で実行できます。

## 原データから10,000分子を計算する

```bash
python -m gima3d prepare --mode paper \
  --output-root runs/descriptor --scratch-root scratch/descriptor
```

公式QM9を取得・照合し、固定10,000分子について共通入力、距離・角度基底、九群の特徴量、列選択、標準化係数、幾何検証を順に計算します。基底較正は訓練集合の先頭1,500分子、列選択と標準化は訓練8,000分子だけを使います。計算済み記述子行列を別途用意する必要はありません。

取得済みarchiveは`--archive /path/to/dsgdb9nsd.xyz.tar.bz2`で指定できます。少数分子での確認は`--mode smoke`です。同じ環境・出力先で同じコマンドを再実行すると、保存済みcheckpointから再開します。

出力は`runs/descriptor/<実行識別子>/`に置かれ、`runs/descriptor/latest.json`にその場所を記録します。以下の`GIMA_INPUT`はその結果ディレクトリを読み取ります。

```bash
GIMA_INPUT=$(python -c 'import json; print(json.load(open("runs/descriptor/latest.json"))["run_dir"])')
python -m gima3d verify-input --input-dir "$GIMA_INPUT"
python -m gima3d export-input --input-dir "$GIMA_INPUT" --output GIMA3D_Validated_Input.zip
```

`verify-input`は今回生成したGIMA形式の入力を検査します。Pythonを含む実環境・コード・分割・列定義・物性・行列・分子入力・全件検証の集計を照合します。分子ごとの検証checkpointがある場合は、その全件も照合します。記述子計算と後続学習は同じ専用環境を使用してください。

## 予測モデルを学習する

```bash
python -m pip install -e ".[train,analysis]"
python -m gima3d doctor --training
python scripts/runtime_smoke.py --output-dir outputs/runtime-smoke
python -m gima3d train --stage preflight \
  --input-dir "$PAPER_INPUT" --output-root runs/training \
  --local-root scratch/training --config configs/paper_original_input.json
```

続いて同じ引数で`prediction`、`ablation`、`stress`、`report`を実行します。固定seed、CPU/CUDAの選択、比較手法、ViSNet、並列実行の詳細は[再現手順](docs/REPRODUCIBILITY_JA.md)に記載しています。学習済み重みは計算時に生成・保存します。

## 保存記録から論文の表・定量図を再集計する

```bash
python -m gima3d reaggregate --output-dir outputs/paper --figures
```

`provenance/historical/reference/results/`に保存した論文の実験記録から、290件の個別評価と62件の集計を再構成します。GIMA-3Dは保存済み予測値からMAE・RMSE・R²を計算し、六つの比較記述子は記録されたseed別指標を集計します。ViSNetはハッシュを確認したCSVから単一seedの指標を読み込みます。四つの定量図と七つのLaTeX表も生成します。図1の編集可能な概念図は別のPowerPointファイルで管理します。

この再集計は過去の記録を読み取る処理です。現在の環境でモデルを再学習したという意味ではありません。

## 記述子と対象データ

九群は、局所幾何、大域形状、固定原子極性、結合極性、グラフ条件付き距離、結合角、極性三体、二面角、Gasteiger電荷です。今回の2,756列は保存済み訓練集合から選ばれた列数であり、九群の設計一般の次元数とは区別します。

この参照実装は、全水素を明示したH/C/N/O/Fの中性閉殻QM9分子と、固定の訓練8,000・検証1,000・テスト1,000分子を対象とします。別データセットへの適用には、その入力とfit方針を定義します。原子対応、共鳴割当て、基底、列順、標準化、対象分子を識別情報で結び付けています。

## 現在のコードと履歴の配置

| 場所 | 内容 |
|---|---|
| `src/gima3d/` | 公開API・CLI、入力検証・書出し・再構築、再集計 |
| `src/gima3d_fixed/` | 九群記述子・共通入力・特徴選択 |
| `src/gima3d_next/` | 学習・群除去・構造応答 |
| `src/gima3d_*.py` | 比較記述子・ViSNet・並列実行 |
| `artifacts/frozen/` | 現行GIMA形式の論文用descriptor schema |
| `provenance/historical/` | 以前のソース、入力metadata、評価記録、検証報告 |
| `verification/` | 今回の配布準備で実際に行った検証 |

過去の記録は当時の名称・内容を保持し、実行するコードはGIMA名で統一しています。旧結果を新しい結果として書き換えることはありません。移行時の扱いは[名称変更の説明](docs/NAMESPACE_MIGRATION_JA.md)を参照してください。

## 利用条件と引用

独自コードには[MITライセンス](LICENSE)を適用しています。MBDFの原著作権表示は保持しています。HDAD比較用の補助ファイルは[配布元からの取得方法](docs/THIRD_PARTY_NOTICES.md)をご覧ください。QM9の出典と条件は[データの出典](docs/DATA_SOURCES.md)に記載しています。

ソフトウェアの引用情報は [CITATION.cff](CITATION.cff) にあります。利用したソフトウェアとデータの各版、GIMA-3D論文およびQM9の出典を引用してください。
