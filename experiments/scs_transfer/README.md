# SCS事前学習とSXSへの転移実験

これまでの目的・実験条件・結果は[4回のPPO比較実験の記録](../../docs/metadrive_ppo_experiment_history.md)にまとめています。[同じ記録をHTMLで開く](../../docs/metadrive_ppo_experiment_history.html)。

## 今後の実験方針

当面はSXSを新規に学習するA系列のみを対象とします。A-01〜04は順に「シード0・初速0」「シード0・初速30」「シード1・初速0」「シード1・初速30」です（初速はkm/h）。毎回のHTMLには依頼された条件・比較の結果と対応する走行を掲載します。全系列をまとめるHTMLは明示的に依頼されたときに作ります。

## 過去のP・A・C実験を再現する場合

以下は過去の転移実験専用の一括コマンドです。重み1.0の入力TOMLは `lookahead_learning/examples/time_prediction_acceleration_lateral.toml` です。同じ設定をP、A、Cの学習と推論で使用します。

```bash
SCS_TRANSFER_OUTPUT=outputs/scs_transfer_w1
.venv/bin/python -B -m experiments.scs_transfer.run --jobs 3 --output-root "$SCS_TRANSFER_OUTPUT"
```

`--jobs` は同時に学習するSXS条件の数です。各PPOは4環境並列です。Pを学習・評価してからSXSを実行します。全体の進捗ログは出力先の `commands/`、各条件の最新の更新番号と実遷移数は `<ID>/training_summary.json` にあります。同じコマンドで、検証済みの学習チェックポイントと完了した評価ケースを再利用できます。独立に最初から再現する場合は `--output-root outputs/scs_transfer_w1_repeat` など新しい出力先を渡します。設定ファイルを明示する場合は `SCS_TRANSFER_PROFILE` にパスを設定します。

| 読む対象 | 実験出力先からの相対パス |
|---|---|
| 分析用HTML・GIF比較HTML・走行解説 | `report/analysis.html`、`report/gifs.html`、`report/driving_walkthrough.html` |
| 実装・実効値の調査 | `report/environment_audit.html`、`report/training_audit.html`、`report/evaluation_audit.html` |
| 保存時のSHA-256と一致する入力TOML | `report/experiment_profile.toml` |
| 初速、先読み、横加速度、終端の事前確認 | `preflight/preflight.json` |
| 道路形状・固定目標車線 | `geometry/summary.csv` と7組のJSON・PNG |
| 学習中の更新と使用シード | `<ID>/ppo_updates.csv`、`<ID>/seed_usage.csv`、`<ID>/training_episodes.csv` |
| 学習モデル・実効設定 | `<ID>/final.zip`、`<ID>/effective_config.json`、`<ID>/checkpoints/` |
| 生の走行ログ | `evaluation/<case_id>/steps.jsonl.gz`、`evaluation/<case_id>/result.json` |
| 最終33条件の集計 | `report/pretraining_scs.csv`、`report/comparison_sxs.csv`、`report/retention_scs.csv` |
| SCS保持・SXS比較の差分 | `report/scs_retention_differences.csv`、`report/sxs_comparison_differences.csv` |
| 道路境界と報酬・先読みの分析 | `route_analysis/index.html` |
| 端から端までの照合結果 | `report/verification.json`、`report/replay_check.csv` |

ブラウザーでHTMLを直接開けます。移動時は出力先全体をコピーしてください。訓練を繰り返さず、保存済みのモデルから評価・HTML・照合を行う手順は次のとおりです。

```bash
SCS_TRANSFER_OUTPUT=outputs/scs_transfer_w1
export SCS_TRANSFER_PROFILE="$SCS_TRANSFER_OUTPUT/report/experiment_profile.toml"
.venv/bin/python -B -m experiments.scs_transfer.evaluate --output-dir "$SCS_TRANSFER_OUTPUT" --diagnostics
.venv/bin/python -B -m experiments.scs_transfer.replay_check --output-dir "$SCS_TRANSFER_OUTPUT" --require-complete
.venv/bin/python -B -m experiments.scs_transfer.walkthrough --output-root "$SCS_TRANSFER_OUTPUT" --require-complete
.venv/bin/python -B -m experiments.scs_transfer.report --output-root "$SCS_TRANSFER_OUTPUT" --require-complete
.venv/bin/python -B -m experiments.scs_transfer.verify_results --output-root "$SCS_TRANSFER_OUTPUT"
```

各固定条件の正式評価は、既存の評価入口と同じく決定論的な1エピソードです。確認用の再推論は別に数えます。先読み誤差重み0.1の保存済み結果からHTMLを再生成する場合は、`report --output-root outputs/scs_transfer` を使います。レポートは指定先の実効設定から重みを読み取ります。

## 先読み誤差重み0.6を1.0と比較

重み0.6の設定は `experiments/scs_transfer/profiles/w0p6.toml` にあります。検証済みの重み1.0の出力を参照して、別の出力先に学習・評価・比較を作成します。

```bash
SCS_TRANSFER_PROFILE=experiments/scs_transfer/profiles/w0p6.toml \
  .venv/bin/python -B -m experiments.scs_transfer.run --jobs 3 \
  --output-root outputs/scs_transfer_w0p6 --compare-to outputs/scs_transfer_w1
```

保存済みの評価ログから比較だけを再生成できます。

```bash
.venv/bin/python -B -m experiments.scs_transfer.compare_weights \
  --baseline outputs/scs_transfer_w1 --output-root outputs/scs_transfer_w0p6 --require-complete
```

比較ページは `outputs/scs_transfer_w0p6/report/weight_comparison.html`、対応する33条件のCSVは同じフォルダの `weight_comparison.csv` です。出力フォルダごと移せば、比較値・CSV・重み0.6の分析、GIF、走行解説をローカルで開けます。

### 2026-12-03 の比較結果

先読み位置ペナルティの重みを1.0から0.6に下げても、最終モデルの停止は改善しませんでした。各重みで9モデルを学習し、同じ33条件を各1回、決定論的に評価した結果です。

| 最終評価 | 重み1.0 | 重み0.6 |
|---|---:|---:|
| 発進地点で停止した条件数（初速0 km/h、SCSとSXS） | 29/29 | 29/29 |
| 交差点の手前で停止した条件数（初速30 km/h、SXS） | 4/4 | 4/4 |
| 旋回通過 / 全条件 | 0/33 | 0/33 |
| ゴール到達 / 全条件 | 0/33 | 0/33 |

全33条件が時間切れで終了し、うち30条件は両重みで全ステップの操作・位置・方位・速度も一致しました。各重みの学習乱数は1種類です。

## 重み0.6で離散行動と連続行動を比較

`experiments/scs_transfer/profiles/w0p6_continuous.toml` は、離散0.6の設定から `discrete_action` だけを `false` に変えたプロファイルです。連続PPOは操舵と符号付きペダルの2値を出力します。各値の範囲は −1〜1 で、ペダルは正がアクセル、負がブレーキです。評価では方策の平均をこの範囲にクリップします。PとAはそれぞれ新規学習し、Cの4条件は今回学習した連続Pを共通の初期モデルに使います。

```bash
SCS_TRANSFER_PROFILE=experiments/scs_transfer/profiles/w0p6_continuous.toml \
  .venv/bin/python -B -m experiments.scs_transfer.run --jobs 3 \
  --output-root outputs/scs_transfer_w0p6_continuous --compare-actions-to outputs/scs_transfer_w0p6
```

結果は `outputs/scs_transfer_w0p6_continuous/report/action_comparison.html` で離散版と1条件ずつ比較できます。同じフォルダの `driving_walkthrough.html` は映像付き解説、`gifs.html` は33条件の走行、`analysis.html` は学習と評価の詳細です。メディアは出力フォルダからの相対パスで参照します。

### 2026-12-03 の連続行動での走行結果

最終33条件では、離散と連続の双方で旋回進入・通過・ゴール到達が0件でした。連続PはSCSの学習済み3道路・未学習2道路すべてで発進し、約9.5～9.8 m前進したところで道路を逸脱しました。

| 最終評価 | 離散0.6 | 連続0.6 |
|---|---|---|
| PのSCS 5条件 | 発進地点で時間切れ5 | 道路逸脱5 |
| A・CのSXS 8条件 | 発進地点で時間切れ4、交差点手前で時間切れ4 | 交差点進入前の道路逸脱8 |
| CのSCS再評価20条件 | 発進地点で時間切れ20 | 道路逸脱15、カーブ手前で時間切れ5 |

連続版で時間切れになった5条件はいずれもC-04を初速0 km/hでSCS再評価した走行です。途中評価では、Pの147,456遷移時点で学習済みシード5・10のカーブに進入し、両方とも通過前に道路を逸脱しました。各方式で学習乱数は1種類、各条件の最終評価は決定論的な1走行です。
