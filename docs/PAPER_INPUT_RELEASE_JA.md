# 保存済み原入力によるGIMA-3D論文の再現

更新日：2026年12月8日。公開準備版1.0.0rc3では、論文で実際に使用した10,000分子の入力を厳密に照合し、現在のGIMAコードで読み込む `historical-paper` 経路を追加しました。

## 1. 確定したデータ

データZIPを展開すると、`gima3d_paper_data/`が作成されます。

| 場所 | 内容 |
|---|---|
| `paper_input/` | 論文で実際に使用した原入力109ファイル。元のバイト列を保持 |
| `paper_validation/` | 原計算の詳細な全件検証記録 |
| `workstation_reproduction/` | 別環境で行った10,000分子の独立再計算と検証 |
| `verification/` | 元入力の完全性、元入力と再計算の直接比較、対応付けの記録 |

原行列は10,000行×2,756列のfloat64です。SHA256は次のとおりです。

```text
c5fb73c60c9cb08b3a07a42f0b764779110fb805c04bbe198bc673cf3a4ab63d
```

原学習のinput receiptと照合し、元の行列・schema・protocol・物性・分割・分子入力の対応を確認しました。原計算とworkstation再計算は、それぞれの実行記録を保ちます。

## 2. 元入力の確認

コードのリポジトリ直下から、実際の保存先を指定します。

```bash
PAPER_INPUT=/absolute/path/to/gima3d_paper_data/paper_input
python -m gima3d verify-input --input-kind historical-paper --input-dir "$PAPER_INPUT"
```

行列、7件のmetadata、入力manifest、100個の入力chunkを検査し、10,000分子の構造・座標・並び順も確認します。追加で原入力をそのままZIPへ書き出す場合は、`export-input`にも同じ`--input-kind historical-paper`を指定します。

## 3. 現在のGIMAコードによる学習

```bash
python -m pip install -e ".[train,analysis]"
python -m gima3d doctor --training
python -m gima3d train --stage preflight \
  --input-dir "$PAPER_INPUT" --output-root runs/paper-training \
  --local-root scratch/paper-training --config configs/paper_original_input.json
```

この設定は論文の設定に`"input_kind": "historical-paper"`を明示したものです。対象物性、seed、学習器のパラメータ、構造応答試験の設定は同じです。以後は同じ引数で`prediction`、`ablation`、`stress`、`report`へ進みます。これらのステージは新しい学習・解析を実行します。今回行った元入力の照合や保存結果の再集計とは別の処理です。

`train`と`compare`のCLIでは、`--input-kind historical-paper`を明示して設定を上書きすることもできます。比較手法・ViSNet・並列処理をモジュールの入口から実行する場合も、`--config configs/paper_original_input.json`を渡します。対応する追加ライブラリや比較手法の外部資料は再現手順書に記載しています。

## 4. 読み込み時の処理と来歴

原入力ファイルは読み取り専用で検査します。その後、保存された元素・結合ラベル・座標・全対応候補を用いて、現在の`gima3d_fixed`オブジェクトをメモリ上で構成します。ソフトウェアの名称変更に伴う識別値の変化は、元の識別値との対応を確認して記録します。

記述子の基底、列順、平均、標準偏差、行列の数値を保持します。この読み込み処理での再fit、結合再割当て、記述子行列の再計算、全件幾何検証の再実行はありません。新しい学習記録には、元入力の識別値とファイルハッシュ、現在のソースハッシュと実行環境を、それぞれ保存します。

`native`経路は現在のGIMA形式・実行環境と固定数値条件を厳密に照合します。`historical-paper`は元の原入力を明示的に指定する別の経路です。nativeの照合失敗を自動的に過去入力の合格へ読み替える処理はありません。

## 5. 独立再計算との照合結果

元の論文行列とworkstation行列を全27,560,000要素で直接比較しました。raw値の最大絶対差は約1.42×10⁻¹⁴、各々に対応する係数で標準化したfloat64の最大絶対差は約2.45×10⁻¹³でした。raw値の微小差は九群にあるため、角度基底だけを差の原因とはしていません。

NNの実際の前処理順序に従い、float64で標準化・鏡映のアフィン変換を行った後、それぞれをfloat32へ変換しました。通常向きと鏡映向きは、学習8,000・検証1,000・テスト1,000分子のすべてで、合計55,120,000個のfloat32要素がビット単位で一致しました。

ここで確認したのはNNへ渡す入力です。物性モデルの再学習や全学習器の予測値の新しい評価は含みません。

新規の記述子作成は従来の`prepare --mode paper`で実行できます。その独立再fit結果は、全件検証が合格しても元の行列やschemaのSHA256と異なることがあります。論文の保存結果を対応づけて再現する際は、ここで確定した原入力を使用します。

## 6. 保存結果からの表・図の再集計

```bash
python -m gima3d reaggregate --output-dir outputs/paper-reanalysis --figures
```

原評価記録はコード配布版に同梱しています。GIMA-3Dは分子別の保存予測値から指標を再計算し、比較手法は保存されたseed別指標から集計します。ViSNetはハッシュを確認した指標を読み込みます。出力には元資料の種類を記録します。元データが確定した今回も、論文に採用した保存済み結果はそのまま保持しています。
