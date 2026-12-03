# MetaDrive PPO実験の履歴

**4回のPPO実験を通じて、最終モデルが交差点を通過したのは0/32条件でした。** 実施順4の連続行動では初速0 km/hでも発進できましたが、交差点では8条件すべてが進入前に道路を逸脱しました。次回以降は、交差点を初期状態から学ぶA系列で検証します。

## 目的と実験設計

交差点（SXS）で車両が停止する問題について、カーブ（SCS）での事前学習、初速0・30 km/h、先読み位置ペナルティの重み、離散・連続の行動空間で走行結果が変わるかを調べました。SCSは直線・カーブ・直線、SXSは直線・交差点・直線です。

| 実施順 | 先読みの重み | 行動 | 確かめたこと |
|---|---:|---|---|
| 1 | 0.1 | 離散 | SCS事前学習の転移と初速の影響を比較する基準 |
| 2 | 1.0 | 離散 | ペナルティを強くしたときの変化 |
| 3 | 0.6 | 離散 | 重み1.0から緩めたときに停止が改善するか |
| 4 | 0.6 | 連続 | 操舵とペダルを連続値にしたときに走行が変わるか |

離散は操舵3段階とペダル3段階の9通り、連続は両方を −1〜+1 の実数で指定します。設定を照合すると、離散3回の比較では先読みの重み、実施順3と4の比較では行動空間とそれに対応するPPOの出力が異なります。いずれも進捗報酬の重み1.0、速度報酬の重み0.1、最高速度設定60 km/h、等加速度の先読み1秒、横加速度ペナルティの基準0.8 m/s²と重み0.1、終端報酬を使いました。

| 系列 | 学習 | 最終評価 |
|---|---|---|
| **P** | 初速0 km/h。SCSのシード1・5・10から1モデルを学習 | SCSの5道路。学習に使用した1・5・10と、評価専用の2・9 |
| **A** | SXSの各条件で4モデルを個別に新規学習 | 学習時のSXS・初速で各1走行 |
| **C** | 同じPから分岐し、Aに対応するSXSの各条件で4モデルを個別に追加学習 | 学習時のSXS・初速で各1走行。さらに初速0 km/hでPと同じSCSの5道路を各モデルで再評価 |

SXSの条件は、**01がシード0・初速0 km/h、02がシード0・30 km/h、03がシード1・0 km/h、04がシード1・30 km/h**です。各回で9モデルを学習し、最終評価33条件と途中評価292条件を保存しました。PとAの学習量は各606,208遷移（指定60万）、Cの追加学習は各163,840遷移（指定15万）です。PPOのロールアウト単位は16,384遷移（4並列×4,096）です。

## 最終モデルの結果

| 実施順 | PのSCS（5条件） | AのSXS（4条件） | CのSXS（4条件） | CのSCS再評価（20条件） |
|---|---|---|---|---|
| **1　離散0.1** | 5件進入、通過0件。全5件が道路逸脱で終了 | 全4件が時間切れ | 3件進入、通過0件。全4件が道路逸脱で終了 | 15件進入、3件通過、ゴール到達1件 |
| **2　離散1.0** | 全5件が発進地点で時間切れ | 全4件が時間切れ | 全4件が時間切れ | 全20件が発進地点で時間切れ |
| **3　離散0.6** | 全5件が発進地点で時間切れ | 全4件が時間切れ | 全4件が時間切れ | 全20件が発進地点で時間切れ |
| **4　連続0.6** | 全5件が発進し、約9.5〜9.8 m進んで道路逸脱 | 全4件が進入前に道路逸脱 | 全4件が進入前に道路逸脱 | 15件が道路逸脱で終了。C-04の5件は約10 m進んで停止し、時間切れ |

- **離散0.1での事前学習と転移。** Pは学習済み3道路と評価専用2道路のすべてで旋回に進入しました。SXSではCが4件中3件で交差点に進入した一方、Aは0件でした。SCS再評価での3件の通過はすべてC-04です。学習済みシード5・10は誤車線到達で終了し、評価専用シード9のみゴール到達と判定されました。シード9でも走行中に指定車線を逸脱しており、指定車線を維持して旋回・到達した厳密成功は0件でした。 [シード5のログ](../outputs/scs_transfer/evaluation/C-04-SCS-5/result.json) · [シード10のログ](../outputs/scs_transfer/evaluation/C-04-SCS-10/result.json) · [シード9のログ](../outputs/scs_transfer/evaluation/C-04-SCS-9/result.json)
- **離散1.0から0.6への変更。** 両方とも最終33条件が停止して時間切れになりました。初速0 km/hの29件は発進地点、30 km/hの4件は交差点手前で停止しました。離散0.1のAでも、初速0 km/hの2件は発進地点、30 km/hの2件は交差点手前で停止しました。 [重みの比較CSV](../outputs/scs_transfer_w0p6/report/weight_comparison.csv)
- **重み0.6での連続化。** 最終33条件すべてで指定車線の逸脱があり、道路逸脱で終了したのは28件でした。C-04のSCS再評価5件は指定車線の逸脱後に停止し、時間切れで終了しました。連続Pの途中評価では147,456遷移時点で学習済みシード5・10のカーブに進入し、どちらも通過前に道路を逸脱しました。 [離散・連続の比較CSV](../outputs/scs_transfer_w0p6_continuous/report/action_comparison.csv) · [途中評価CSV](../outputs/scs_transfer_w0p6_continuous/evaluation/checkpoint_comparisons.csv)

旋回進入・通過は目標経路に沿った旋回区間で判定しました。指定車線から外れたことと、環境が道路逸脱として走行を終了したことは別々に記録しています。評価は各実施順で学習乱数シード0を1回、各条件で決定論的に1走行です。この範囲で確認した結果は、**Aの最終モデルは4回・計16条件すべてで交差点に進入せず、Cも計16条件すべてで交差点通過に至らなかった**ことです。停止や逸脱の原因と、他の学習乱数・道路での再現性は未確定です。

## 次回以降の実験とHTML

当面はSXSで新規学習する**A系列のみ**を実施します。マップシード、初速、比較元などは依頼対象に合わせます。結果HTMLは依頼された条件の比較に絞り、全部入りHTMLは別途依頼があるときに作成します。

## 保存済みの実効設定と集計

| 実施順 | 実効設定の例 | 最終評価CSV |
|---|---|---|
| 離散0.1 | [Pの実効設定](../outputs/scs_transfer/P/effective_config.json) | [PのSCS](../outputs/scs_transfer/report/pretraining_scs.csv) · [A/CのSXS](../outputs/scs_transfer/report/comparison_sxs.csv) · [CのSCS](../outputs/scs_transfer/report/retention_scs.csv) |
| 離散1.0 | [Pの実効設定](../outputs/scs_transfer_w1/P/effective_config.json) | [PのSCS](../outputs/scs_transfer_w1/report/pretraining_scs.csv) · [A/CのSXS](../outputs/scs_transfer_w1/report/comparison_sxs.csv) · [CのSCS](../outputs/scs_transfer_w1/report/retention_scs.csv) |
| 離散0.6 | [Pの実効設定](../outputs/scs_transfer_w0p6/P/effective_config.json) | [PのSCS](../outputs/scs_transfer_w0p6/report/pretraining_scs.csv) · [A/CのSXS](../outputs/scs_transfer_w0p6/report/comparison_sxs.csv) · [CのSCS](../outputs/scs_transfer_w0p6/report/retention_scs.csv) |
| 連続0.6 | [Pの実効設定](../outputs/scs_transfer_w0p6_continuous/P/effective_config.json) | [PのSCS](../outputs/scs_transfer_w0p6_continuous/report/pretraining_scs.csv) · [A/CのSXS](../outputs/scs_transfer_w0p6_continuous/report/comparison_sxs.csv) · [CのSCS](../outputs/scs_transfer_w0p6_continuous/report/retention_scs.csv) |
