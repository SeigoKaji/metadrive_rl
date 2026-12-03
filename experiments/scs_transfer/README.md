# SCS事前学習とSXSへの転移実験

リポジトリのルートで次を実行します。今回の入力TOMLは `lookahead_learning/examples/time_prediction_acceleration_lateral.toml` で、先読み誤差重みは1.0です。同じ設定をP、A、Cの学習と推論で使用します。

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
