# GIMA-3D 論文の再現手順

本資料では、①新しい分子の記述子計算、②保存済み評価記録からの論文表の再集計、③固定 QM9 入力を使う再学習、を区別します。①の Python API と実行例は README に記載しています。以下は論文実験を実行するための説明です。

## 1. 実装と実験の識別

公開版 `1.0.0rc3` は、実行するモジュール、import、実行時識別子、出力名を `gima3d` に統一しています。九群の計算は `gima3d_fixed`、学習は `gima3d_next`、比較・並列処理は `gima3d_*.py` が担当します。`python -m gima3d verify-source` は現行ソースのハッシュを現行source manifestと照合します。名称変更と数値の確認は別途実施し、`provenance/historical/verification_rc2/namespace_audit.json`と`provenance/historical/verification_rc2/native_smoke_rename_equivalence.json`に記録しています。

過去のソース、metadata、評価記録は `provenance/historical/` に当時の内容で保存しています。現行コードの識別子と、過去の実行を示す識別子は、それぞれの記録に対応します。[名称変更の説明](NAMESPACE_MIGRATION_JA.md)も参照してください。

論文では、公式の構造整合性注意リストを適用した後の QM9 10,000 分子を使用しています。訓練 8,000、検証 1,000、テスト 1,000 分子に分割し、基底較正には訓練 ID の先頭 1,500 分子を使用します。列選択と特徴量の標準化は訓練集合に基づきます。本論文の固定写像は九群・2,756 列です。この列数は当該データで確定した写像の値です。

| 実験 | 対象と学習条件 | 学習数 |
|---|---|---:|
| GIMA-3D の物性予測 | μ、α、gap、U₀、Cᵥ の各物性を XGBoost・flat residual MLP・block residual MLP で学習。seed は 11、22、33、42、55 | 75 |
| 群除去 | 五物性 × 九群について、一群ずつ除いて block residual MLP を再学習。同じ五 seed | 225 |
| 固定長比較表現一手法 | μ は三学習器、他四物性は block residual MLP。各五 seed | 35 |
| 固定長比較表現六手法 | SOAP、MBTR、HDAD-adapted、MBDF、RDKit の二構成に上記を適用 | 210 |
| ViSNet 参照計算 | 五物性それぞれを seed 42 で独立学習 | 5 |

主指標は各 seed のテスト指標の平均と標本標準偏差です。群除去差は物性と seed を対応させて計算します。ViSNet は単一 seed の参照結果として扱います。

## 2. 記録された計算環境

以下は原研究の実行記録です。補足データの `results/validation/protocol.json`、`results/paper5/run_identity.json`、`results/visnet/visnet_completed.json` に基づきます。表のPythonパッチ版は過去の実行環境を示します。現行版はPython 3.12または3.13に対応します。

| 項目 | 記述子生成の記録 | GIMA-3D 学習の記録 |
|---|---|---|
| Python | 3.13.18 | 3.13.16 |
| NumPy | 2.3.5 | 2.3.5 |
| NetworkX | 3.7 | 3.7 |
| RDKit | 2026.09.2 | 2026.09.2 |
| PyTorch | — | 2.9.1+cu126 |
| scikit-learn | — | 1.8.0 |
| XGBoost | — | 2.1.4 |
| CUDA runtime | — | 12.6 |
| GPU | — | Tesla T4 |

ViSNet では PyTorch Geometric 2.8.1 を使用しています。SOAP と MBTR のアダプターは DScribe 2.1.2、ASE 3.25.0 を要求します。比較実行ノートブックには Numba 0.68.1、llvmlite 0.50.0、SciPy 1.18.1、sparse 0.19.3、joblib 1.6.0、Matplotlib 3.10.8 も固定されています。この比較用環境の一覧は配布セットアップの指定値です。六比較の個々の `run_identity.json` は、完全な実験データを回収する際に原実行フォルダから保存する資料です。

READMEの手順でPython 3.12または3.13と指定版の依存パッケージを準備します。nativeの記述子計算と後続学習は同じ環境で行ってください。保存済みhistorical-paper入力の経路では、原入力の環境と現在の学習環境をそれぞれ記録します。現行のprotocol識別子には、実際のPythonパッチ版、数値ライブラリ版、現行ソースのハッシュを含めます。学習・比較用の追加パッケージも同じ環境へ導入し、コアの固定版を保持します。再実行では実環境を新しい実行記録へ保存します。固定seedに加え、機器やライブラリのビルドも学習時の数値に影響します。

## 3. 再学習に使う保存済み原入力

データ配布版の`gima3d_paper_data/paper_input/`に、論文で実際に使用した原入力109ファイルを収録しています。rc3では元のハッシュを厳密に確認し、現在のGIMAオブジェクトへメモリ上で対応づけて読み込みます。元ファイル、数値、実行記録は保持します。[原入力の詳しい説明](PAPER_INPUT_RELEASE_JA.md)も参照してください。

```bash
PAPER_INPUT=/absolute/path/to/gima3d_paper_data/paper_input
python -m gima3d verify-input --input-kind historical-paper --input-dir "$PAPER_INPUT"
```

原入力には7件のmetadata、10,000行×2,756列のfloat64行列、入力manifest、100入力chunkが含まれます。行列のSHA256は`c5fb73c60c9cb08b3a07a42f0b764779110fb805c04bbe198bc673cf3a4ab63d`です。原学習receiptと照合し、分子集合・分割・物性・schema・行列・分子順序と、保存された論文結果の対応を確認しています。原計算の詳細検証記録はデータ配布版内に別途保存しています。

以下の学習・比較例は`configs/paper_original_input.json`を使います。論文の設定を保持し、入力種別`historical-paper`を明示した設定です。`configs/paper.json`は既定のnative経路の設定として残しています。nativeの照合失敗を自動的に過去入力の合格として扱う処理はありません。

原入力を数値変換せず書き出す例です。

```bash
python -m gima3d export-input --input-kind historical-paper \
  --input-dir "$PAPER_INPUT" --output GIMA3D_Original_Study_Input.zip
```

現在のGIMA形式による新規計算も可能です。nativeのprotocolには現行ソースと実環境を含め、固定のschema・行列ハッシュとの一致を求めます。独立再fitで作成した行列は、全件幾何検証が合格しても浮動小数点の微小差によりハッシュが異なる場合があります。論文の保存結果に対応する再現には、上記の確定した原入力を使います。独立計算はその実行の識別値と検証記録を保持します。

### 新規の全件再構築

`rebuild-input`は、公開QM9から基底fit、列選択、標準化、全分子の幾何検証までを実行します。

```bash
python -m gima3d rebuild-input \
  --archive data/dsgdb9nsd.xyz.tar.bz2 \
  --output-dir runs/rebuilt-input --scratch-root scratch/rebuild
```

`--output-dir`は新しいディレクトリを指定します。実際の入力は `runs/rebuilt-input/<実行識別子>/` に生成し、最後に現行入力の検証を行います。過去の検証結果を現行版の実行記録に転記する処理ではありません。

中断した場合は環境を保持し、同じ出力ルートを `prepare` に指定して再開します。

```bash
python -m gima3d prepare --mode paper \
  --archive data/dsgdb9nsd.xyz.tar.bz2 \
  --output-root runs/rebuilt-input --scratch-root scratch/rebuild
```

この場合の入力場所は `runs/rebuilt-input/latest.json` から取得します。10,000分子の完了・検証は、その実行が出力する記録に基づいて判断します。公開用整理で実行する小規模検証は、別の検証記録として扱います。

## 4. 公開 QM9 からの記述子生成

元データは QM9 著者が公開する `dsgdb9nsd.xyz.tar.bz2` です。配布元は <https://ndownloader.figshare.com/files/3195389>、サイズは 86,144,227 bytes、SHA-256 は以下です。

```text
3a63848ac80691bdb8d41834b575afad345b9300d7a2db0c38adb7f6eaa8360c
```

46 分子でパイプラインを確認するコマンド:

```bash
python -m gima3d prepare --mode smoke \
  --archive data/dsgdb9nsd.xyz.tar.bz2 \
  --output-root runs/descriptor --scratch-root scratch/descriptor
```

10,000 分子全件を生成・検証するコマンド:

```bash
python -m gima3d prepare --mode paper \
  --archive data/dsgdb9nsd.xyz.tar.bz2 \
  --output-root runs/descriptor --scratch-root scratch/descriptor
```

`--archive` を省略すると公式データの取得と照合を行います。終了時に実行識別子を含む結果フォルダが表示されます。smoke モードでは小規模な訓練集合から別の特徴写像を構成します。論文用学習入口には全件検証を完了した paper 入力を渡します。

## 5. GIMA-3D の予測、群除去、構造応答

リポジトリ直下で実行します。前節で検証した現行GIMA入力を指定してください。

```bash
INPUT_DIR="$PAPER_INPUT"
python -m gima3d train --stage preflight \
  --input-dir "$INPUT_DIR" --output-root runs/gima3d \
  --local-root scratch/gima3d --config configs/paper_original_input.json
```

入力・保存先・環境・設定をそろえ、続けて以下を実行します。

```bash
for stage in prediction ablation stress report; do
  python -m gima3d train --stage "$stage" \
    --input-dir "$INPUT_DIR" --output-root runs/gima3d \
    --local-root scratch/gima3d --config configs/paper_original_input.json || exit 1
done
```

`prediction` は全特徴による 75 学習、`ablation` は群除去 225 学習、`stress` は同じ固定写像による構造変形応答、`report` は結果の集計です。論文設定では変形構造について予測値の応答を調べる機能を無効にしています。変形構造の評価対象は表現の応答であり、元構造の平衡物性値を変形構造の参照値として用いる計算とは区別します。

学習器と構造変形の詳細設定は `configs/paper_original_input.json` にあります。XGBoost は鏡映平均後の検証 MAE で早期終了の反復数を選びます。ニューラルモデルは検証正規化 MSE に基づき早期終了し、保存された最良重みを使用します。スカラー物性予測では元構造と鏡映構造の予測を平均します。特徴標準化後の鏡映には、符号反転とともに平均・尺度に由来するアフィン項を適用します。

`gap` は Hartree から meV へ変換します。`U0` は `gima3d_next/core.py` に記録された外部固定原子参照エネルギーを差し引き、meV へ変換します。その他の単位は `mu` が D、`alpha` が bohr³、`Cv` が cal mol⁻¹ K⁻¹ です。変換と目的値標準化の定義は実行時の input receipt に保存されます。

完了済み個別モデルは識別情報を照合して再利用します。ニューラルモデルは定期保存した epoch から再開します。XGBoost の途中停止分は該当 seed の学習から再実行します。再開には同じ出力先と設定を使用します。

## 6. 比較する固定長表現

選択した計算環境に、学習・集計用パッケージと比較記述子用パッケージを導入します。

```bash
python -m pip install -e ".[train,analysis,comparators]"
python -m gima3d doctor --training --comparison
```

六比較は同じ完全入力と `configs/paper_original_input.json` を使用します。内部の指定キーは `SOAP`、`MBTR`、`HDAD`、`MBDF`、`RDKit-All`、`RDKit-FP+2D` です。`HDAD` は本文で説明した adapted 実装、`MBDF` は著者公開コードの六汎関数版、`RDKit-All` は指定した安定部分集合による FP + 2D + 3D 表現を表します。

SOAP の一連の実行例:

```bash
for stage in preflight features train verify; do
  python -m gima3d_external_run --stage "$stage" --method SOAP \
    --input-dir "$INPUT_DIR" --output-root runs/comparators \
    --local-root scratch/comparators --config configs/paper_original_input.json || exit 1
done
```

他の手法は `--method` を切り替えます。各表現について、μ は三学習器、他四物性は block residual MLP とする計 35 学習を行います。MBDF は同梱の著者コードと MIT ライセンスのハッシュを照合します。HDAD には著者補足データの bin ファイル 186 件が必要です。取得・検証方法は `THIRD_PARTY_NOTICES.md` に記載し、GIMA-3D のコードライセンスと著者配布データの権利を分けて扱います。

比較構造応答では、先に完了した GIMA-3D の実際の実行フォルダを指定します。`GIMA_RUN` の末尾は実行時に表示される hash 固有ディレクトリに置き換えます。

```bash
GIMA_RUN="runs/gima3d/actual_run_hash_directory"
for stage in preflight run verify; do
  python -m gima3d_external_stress --stage "$stage" \
    --input-dir "$INPUT_DIR" --external-root runs/comparators \
    --parallel-root "$GIMA_RUN" --local-root scratch/comparative_response \
    --config configs/paper_original_input.json || exit 1
done
```

`--parallel-root` は旧版からの引数名ですが、逐次実行の run フォルダ、その内部の `stress` フォルダ、元の並列実行ルートを受け付けます。`runs/gima3d` のような一つ上の親フォルダではなく、対象の実行フォルダを指定してください。元の構造応答の `stress/feature_cache` と対象分子の選択記録も必要です。

## 7. 並列実行と ViSNet

並列実行は、共通の `--parallel-root` と担当ごとの `--local-root` を使います。

```bash
python -m gima3d_parallel --role train_A \
  --input-dir "$INPUT_DIR" --parallel-root runs/parallel \
  --local-root scratch/train_a --config configs/paper_original_input.json
```

担当は `train_A`（μ、gap、Cᵥ）、`train_B`（α、U₀）、`stress` です。各学習担当は指定物性の全群予測と群除去を実行します。三担当の終了後に `--role merge` で照合・統合します。同じ担当の二重起動を避けます。回復 token は保存先の中断ロックに関するもので、元 worker の終了を確認した上で使用します。

ViSNet 用パッケージは、CPU または CUDA 用の PyTorch を選択した環境へ導入します。

```bash
python -m pip install -e ".[visnet,analysis]"
python -m gima3d doctor --training
```

ViSNet の CLI にも `configs/paper_original_input.json` を渡します。ViSNet 固有の構造・学習条件は `gima3d_visnet.DEFAULT_CONFIG` に固定され、原結果の `visnet_completed.json` に記録されています。

```bash
python -m gima3d_visnet_run --stage preflight \
  --input-dir "$INPUT_DIR" --parallel-root runs/parallel \
  --local-root scratch/visnet --config configs/paper_original_input.json
python -m gima3d_visnet_run --stage train \
  --input-dir "$INPUT_DIR" --parallel-root runs/parallel \
  --local-root scratch/visnet --config configs/paper_original_input.json
```

入力は原子番号と保存された QM9 座標です。実装は半径グラフを前計算し、PyG の ViSNet を使用します。モデル固有の設定とソースハッシュは実行記録へ保存されます。

## 8. 保存結果から論文表を再集計する

本コード配布版には、必要な評価記録を `provenance/historical/reference/results/` に同梱しています。リポジトリ直下から以下を実行すると、指定した出力先へ指標・集計・検証結果を保存します。

```bash
python -m gima3d reaggregate --output-dir runs/reanalysis
```

図 2〜5 と元の LaTeX 表も生成する場合:

```bash
python -m gima3d reaggregate --output-dir runs/reanalysis --figures
```

別の作業ディレクトリから実行する場合は `--repository-root /path/to/gima3d` でリポジトリ位置を指定できます。図は過去の解析コードと結果を読み取り、元の数値を保持して表示名をGIMA-3Dに統一します。図 1 は編集可能な PowerPoint 図として別管理します。出力名は `group_response.pdf`（図 2）、`cumulative_response.pdf`（図 3）、`property_mae.pdf`（図 4）、`ablation.pdf`（図 5）です。表の元ファイル名は保持し、最終番号は本文・別冊 SI に従います。

過去の解析スクリプトは `provenance/historical/analysis/` に保存しています。現行の入口が一時作業ディレクトリに必要な相対配置を準備し、これらを読み取って再集計します。歴史資料そのものは書き換えず、結果は指定の出力先へ保存します。

指標の再集計にはNumPyとpandas、図の生成にはMatplotlibを使用します。seed別指標、集計表、モデル規模表、verification JSONを保存し、`--figures`では四つの定量図と七つのLaTeX表も出力します。元記録の種類は `provenance` 列に保持します。

| 元記録 | 再現する内容 |
|---|---|
| GIMA-3D の分子別テスト予測 | 各 seed の元単位の予測から MAE・RMSE・R² を再計算 |
| 六比較の完了記録 | 保存された各 seed の指標から平均・標本標準偏差を再集約 |
| ViSNet の指標 CSV | 完了記録のファイルハッシュと照合して単一 seed の値を読み取り |

この予測表再現スクリプトは、個別評価 290 行と集計 62 行を扱います。群除去については別途 225 モデルの予測記録があります。実験全体を公開する際には、六比較の分子別予測と完全な実行識別情報も原フォルダから保存すると、比較側も予測から指標を再計算できるようになります。

## 9. 論文用リリースに残す記録

コードの版と補足データの版を対応づけて保存します。固定入力 manifest、実行設定、ソフトウェア版、分割 ID、特徴写像、予測記録、ソースハッシュ、検証報告を保持し、論文から参照するコード tag とデータ版を確定します。今回の公開用整理で実施した検証は公開用検証報告に記載し、原研究で実行済みの学習結果と区別して示します。
