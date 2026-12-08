# GIMA-3Dコードの公開・投稿手順

更新日：2026-12-08。現段階の版は `1.0.0rc3`（投稿準備版）です。

## 公開先と原稿との対応

コードはGitHubへ公開し、論文に対応するリリースをZenodoへ保存して版別DOIを引用する構成を推奨します。GitHubではコード、実行手順、更新を管理し、Zenodoでは投稿に対応する版を固定します。ACSのコード・再現性指針とJCIMのData Availability Statementの案内を参照し、実際に公開するコード・データと原稿の記載を対応させます。[1,2]

## この配布版に含めたもの

- 九群記述子、共通分子入力、等価な結合割当て、訓練集合に限定した基底fit・列選択・標準化。
- XGBoost、単一分岐型／群別分岐型残差MLP、全九群の一群除去、構造変形試験。
- 六つの固定長比較表現とViSNet参照計算の実行コード。
- 現行GIMA形式の論文用schema、計算設定、保存済み実験記録とその出典。
- 保存結果から290件の個別評価、62件の集計、図2–5、七つのLaTeX表を生成する入口。
- 実QM9四分子の動作例、回帰テスト、CI、環境記録、引用情報。
- 公開QM9からの全件入力生成・検証・書き出し、および新規の全件再構築。

現行コードの内部モジュール、import、実行識別子、出力名はGIMAへ統一しました。以前のソースと数値記録は `provenance/historical/` に当時の内容で保存しています。現行ソースの照合は `verify-source`、配布全体の照合は `scripts/verify_release.py` が担当します。名称変更と過去資料の扱いは [NAMESPACE_MIGRATION_JA.md](NAMESPACE_MIGRATION_JA.md) に記載しています。

## 配布版の検証記録を確認する

`verification/`には今回の版で実際に行った検証を保存します。以前の配布準備で行った検証は `provenance/historical/verification_rc1/` と `provenance/historical/verification_rc2/` に保存します。投稿時は対象リリースの記録を参照し、コードの動作確認、保存結果の再集計、実際の全件計算・再学習をそれぞれ対応する実行記録で示します。

| 確認する対象 | 対応する記録 |
|---|---|
| 配布ファイルと現行ソース | 配布manifest、source manifest、名称対応記録、`verify-source`の結果 |
| 九群の計算と対称性 | 実QM9分子のdemo、回帰テスト、保存数値との比較 |
| 論文表・図の再集計 | 290個別評価・62集計、CSV、四つの定量図、七つのLaTeX表と検証報告 |
| 学習・比較入口 | 実行した最小学習・比較記述子・インストールの検証記録 |
| 新規10,000分子入力 | 実際のpaper出力、全件検証記録、`verify-input` receipt |
| 新規学習結果 | 各モデルの完了記録、設定、予測値、実環境・ソースの識別情報 |

workstationでは、名称統一前の保存実装による10,000分子・900,051件の全件検証が正常終了しました。さらに、論文の原入力109ファイルを回収し、原学習receiptと行列・分子入力の完全一致を確認しています。元入力とworkstationのraw値には最大約1.42×10⁻¹⁴の差があり、通常・鏡映のNN入力は全55,120,000個のfloat32要素がビット単位で一致しました。これらはそれぞれの実行記録として保存しています。

## 投稿データの確定

データ配布版 `GIMA3D_Paper_Data_v1.0.0_20261208.zip` には、原入力、原計算の詳細検証資料、独立workstation計算、および直接比較の根拠を収録しています。コード配布版には原予測・評価記録を保持し、データ側の原input receiptと対応づけています。

```bash
PAPER_INPUT=/absolute/path/to/gima3d_paper_data/paper_input
python -m gima3d verify-input --input-kind historical-paper --input-dir "$PAPER_INPUT"
```

学習には `configs/paper_original_input.json` を使用します。[確定した原入力の手順](PAPER_INPUT_RELEASE_JA.md)に、現在のGIMAコードによる読み込みと、元実行・現在の実行の識別方法を記載しています。元の論文数値を、新しい再計算結果へ差し替える処理は行いません。

行列の配列部分だけで220.48 MBとなるため、入力データは通常のGit履歴に含めず、データ用アーカイブとして管理します。コードのリリースとデータの版を結び付けるSHA256一覧も保持します。

### ライセンスと著者表記

独自コード用にMITライセンス案を置き、著作権者を現原稿の著者であるJunji Seinoとしています。公開版を確定する際に採用条件と権利者表記を確認します。

MBDFの原MIT表示は同梱しています。HDAD補助binは著者の配布元から取得し、186ファイルのSHA-256を照合して取り込む構成です。QM9原データのCC0条件と出典は [DATA_SOURCES.md](DATA_SOURCES.md) に記載しています。GIMAの九群計算自体にはHDAD binを使用しません。

`CITATION.cff`には確認済みの著者情報を記載し、実際のGitHub URL、コードの版別DOI、論文DOIを発行時に追記します。

## GitHub・Zenodoでの公開手順

1. GitHubに `gima3d` などの公開リポジトリを作り、この配布版のリポジトリルートを登録します。
2. 同梱手順で検証し、コード・設定・README・引用情報を確定します。CIの小規模検証と全件計算の記録を対応づけます。
3. 検証済み入力、論文に使用する予測・評価記録、設定・環境情報をデータ用保存先へ登録し、取得先と版を記載します。コードとデータを別レコードにすると更新単位を管理しやすくなります。
4. ZenodoのGitHub連携で対象リポジトリを有効にし、GitHub Releaseを作成します。確定版の例は `v1.0.0`、今回の準備版を公開する場合の例は `v1.0.0rc3` です。[3]
5. 保存されたリリースファイルと版別DOIを確認します。原稿では再現対象を固定できる版別DOIを用います。[4] コードとデータを別レコードにする場合は両者を相互に関連付け、データZIP自体もZenodoのデータレコードへアップロードして収録を確認します。[6,7]
6. README、`CITATION.cff`、ChemRxiv原稿、JCIM原稿のData and Software Availabilityと参考文献へ、実際のURL・版・DOIを記載します。後の修正は新しい版として保存します。

外部公開の実施状況は、作成したGitHub ReleaseとZenodoレコードのURLで確認します。この配布資料は公開準備用です。

## 原稿用の記載案

コードとデータの公開後に、角括弧を実際の情報へ置き換えます。列挙するデータは公開した内容に合わせてください。

### 日本語

> GIMA-3Dの実装、計算条件、および結果の再集計に用いたPythonコードはGitHub（[リポジトリURL]）で公開し、本研究に対応する版[版番号]をZenodo（[コードの版別DOI]）に保存した。保存済みの特徴量定義、データ分割、学習入力および再現用数値資料は[データURL/DOI]から取得できる。QM9の原データは原著者の公開データセットから取得した。

### English

> The GIMA-3D implementation, experiment configurations, and Python scripts for reproducing the reported analyses are available at [GitHub URL]. Version [version] corresponding to this study is archived at [version-specific software DOI]. The frozen descriptor definition, dataset splits, training inputs, and numerical reproducibility materials are available at [data URL/DOI]. The original QM9 data were obtained from the public dataset released by its authors.

## 公式資料

1. ACS Research Data Guidelines, Machine Learning / Code and Reproducibility: <https://researcher-resources.acs.org/publish/data_guidelines>
2. JCIM Author Guidelines, Research Data Policy: <https://researcher-resources.acs.org/publish/author_guidelines?coden=jcisd8>
3. GitHub Docs, Referencing and citing content: <https://docs.github.com/en/repositories/archiving-a-github-repository/referencing-and-citing-content>
4. Zenodo, Manage versions: <https://help.zenodo.org/docs/deposit/manage-versions/>
5. Zenodo, software metadata: <https://help.zenodo.org/docs/vcs/describe-software/>
6. Zenodo, Archive a release from GitHub or GitLab: <https://help.zenodo.org/docs/vcs/archive-software/vcs-upload/>
7. Zenodo, Manage files: <https://help.zenodo.org/docs/deposit/manage-files/>

ACS・GitHub資料の参照日は2026-12-07、Zenodo資料の再確認日は2026-12-08。
