# GIMAへの名称統一と過去データの扱い

## 現行コードの名称

公開版 `1.0.0rc2`では、実行するコードをGIMA名に統一しました。名称だけを変更した公開用入口から旧名の計算パッケージを呼ぶ構成を整理し、記述子計算・学習・比較・並列処理まで現行名を使います。

| 以前の名称 | 現行の名称・用途 |
|---|---|
| `trace3d_fixed` | `gima3d_fixed`：共通入力、基底、九群記述子、検証 |
| `trace3d_next` | `gima3d_next`：予測、群除去、構造応答 |
| `trace3d_*.py` | `gima3d_*.py`：比較記述子、ViSNet、並列実行 |
| `TRACE3D`などの実行時タグ | 対応する`GIMA3D`タグ |
| 旧名の計算出力・schema識別子 | 現行GIMAコードから生成する新しい識別子 |

`np.trace`、`second_trace`、`traceback`はそのまま使用します。これらは行列のトレースなどの数学的名称やPython標準機能であり、手法名を表す識別子とは用途が異なります。

## 名称と数値の検証

コードの内容やpolicyの版名が変わるとSHA-256も変わります。`python -m gima3d verify-source`は、現行ソースのハッシュを現行source manifestと照合します。名称変更前後のソース・識別子の確認と、実際のsmoke行列の数値比較は別途実施し、それぞれ`provenance/historical/verification_rc2/namespace_audit.json`と`provenance/historical/verification_rc2/native_smoke_rename_equivalence.json`に記録しています。

論文用の基底、列名・順序、訓練平均、尺度などの数値定義は引き継ぎ、policyの版名とschemaハッシュを現行形式に移しました。現行の論文用schemaは `artifacts/frozen/descriptor_schema.json` に置きます。新規入力の検証では、現行実行のprotocolに加えて、固定分子集合・物性・schema・行列の所定値を確認します。分子入力は座標と化学ラベルを以前の識別規則でも照合します。

名称移行後の小規模動作確認、全10,000分子の計算、全モデルの再学習は、それぞれ実際に得られた検証記録で確認します。保存結果からの再集計と、新しい実行結果の生成も別の操作です。

## 過去資料の配置

| 配置 | 内容 |
|---|---|
| `provenance/historical/source_rc1.zip` | 以前のソースを当時の内容で保存したアーカイブ |
| `provenance/historical/frozen/` | 当時のschema、protocol、分割、物性、検証集計 |
| `provenance/historical/reference/results/` | 論文結果の保存済み予測・指標 |
| `provenance/historical/analysis/` | 過去の再集計・図表作成スクリプト |
| `provenance/historical/fresh/` | 過去形式の入力を照合するための保存コード |
| `provenance/historical/fixtures/` | 名称変更前の実分子fixture |
| `provenance/historical/verification_rc1/` | 以前の配布準備で行った検証 |

これらのファイルには、当時の旧名称、ハッシュ、パスが残ります。元の実行と照合するための出典資料として保持し、現行GIMAの入力を生成するコードからは分けています。再集計は照合済みの保存資料を読み取り、指定した出力先へGIMA表示の表・図を作成します。

## 新しい計算の進め方

Python 3.12または3.13と指定版の依存パッケージを用い、記述子計算から後続学習まで同じ専用環境で実行します。現在のPythonパッチ版とソースもprotocolに含まれます。

1. `prepare --mode smoke`で環境と短い計算を確認します。
2. `prepare --mode paper`で10,000分子の入力を生成し、全件の幾何検証を完了します。
3. その出力に `verify-input`を実行し、同じ環境から学習の`preflight`、予測、群除去、構造応答へ進みます。
4. 投稿用入力は`export-input`で検証対象ファイルとハッシュをまとめます。再開用には元の出力フォルダ全体を保持します。

`rebuild-input`も現行版では完全な新規計算です。基底fitと全件幾何検証を含み、指定した新しい出力ディレクトリの下にprotocol固有フォルダを作ります。中断時は同じ出力ルートを `prepare --mode paper` に渡して再開します。

## workstationの既存ジョブ

旧フォルダで起動済みのジョブは、そのフォルダ・環境・出力先を保って扱います。今回のworkstation版は別ディレクトリ `GIMA3D_Workstation_v2_20261207` に展開し、専用の仮想環境を準備します。以前のeditable installは以前のソースを指すため、新版の仮想環境で改めて導入します。

公式QM9の原データarchiveは版間で共通です。既に取得した `dsgdb9nsd.xyz.tar.bz2` を新版のdataディレクトリへコピーして使えます。生成済み入力・checkpoint・学習結果の再利用は、各版の実行識別情報に従います。

v2の投入スクリプトは、PBSが返す `Job has finished, use -x or -H to obtain historical job information` を明示的な終了通知として認識します。終了したジョブが`last_jobid.txt`に残っていても次の投入へ進めます。実行中・待機中のジョブ、またはサーバー接続失敗などで状態を確認できない場合は、引き続き投入を止めます。計算の合格判定にはPBSの終了通知に加え、保存された検証結果を使用します。

今回のrc2ローカルsmokeでは46分子・72列・4,164検査が合格し、行列は受領済みrc1 workstation smokeとバイト単位で一致しました。新しい一時領域でcheckpointから再開した際も同じ行列を確認しています。これは名称移行後のローカル検証結果であり、v2のworkstation実行記録は今後その環境で得た結果に対応させます。

## 過去の完全入力を保存する場合

以前の完全入力を保有している場合は、読み取り専用の照合と新しいZIPへの書き出しをPython APIから実行できます。

```python
from gima3d.historical import verify_historical_input, export_historical_input

receipt = verify_historical_input("/path/to/historical_input")
archive = export_historical_input(
    "/path/to/historical_input",
    "/path/to/export/GIMA3D_Historical_Input.zip",
)
```

この経路は当時の入力と識別情報をそのまま保存し、返り値に `historical_only: True` を記録します。rc3では `verify-input` / `export-input` に `--input-kind historical-paper` を指定しても原入力を検査・保存できます。既定のnative経路は現在のGIMA形式の入力を照合します。元資料の改名やmetadataだけの書き換えで新しい実行記録を作る操作は含めません。

## rc3：確定した原入力を現在のGIMAコードで使う

2026年12月8日、論文の原入力109ファイルを回収し、原行列SHA256と全分子入力を原学習receiptへ対応づけました。`configs/paper_original_input.json`は入力種別を`historical-paper`と明示します。この場合、原ファイルの完全性確認後に、保存されたグラフと座標から現在のGIMAクラスをメモリ上で構成します。元のmetadataやcheckpointを新実行の記録へ書き換える処理はありません。

学習receiptには元のprotocol・schema・行列・ファイル一覧と、現在のソース・環境を区別して保存します。実行する記述子・モデルの数学的処理はGIMAコードです。原基底、列、平均、尺度、行列値を保持し、元入力を使うための記述子再fitや5時間の全件再計算は不要です。詳しくは[原入力の再現手順](PAPER_INPUT_RELEASE_JA.md)を参照してください。
