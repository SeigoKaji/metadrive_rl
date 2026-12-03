# 推論・走行計測の実装確認

## 実効条件

現行プロファイル `lookahead_learning/examples/time_prediction_acceleration_lateral.toml` 44行目の `[evaluation]` は `deterministic = true`、乱数シード0、CPUを指定する。82行目の `[environment.evaluation]` は1シナリオを指定する。既存の `evaluate.py` の `_evaluate` は409行目で評価するシード一覧を作り、495行目からシードごとに1回走行する。今回も各固定マップ・初速につき、決定論的な1エピソードを評価する。成功率や停止率の0%・100%は当該走行の結果を表す。

`experiments/scs_transfer/evaluate.py` の `_cases` が、PのSCS 5条件、A/CのSXS 8条件、CのSCS再評価20条件を作る。Cの再評価はSCSシード1、5、10、2、9の全てで0 km/hから開始する。途中チェックポイントのSCS評価は学習済みシード1、5、10を使用する。診断としてファインチューニング開始前のPをSXSの4条件でも評価する。

`_evaluate` は学習側の実効設定からVecNormalizeの有無を確認し、`PPO.load(..., device="cpu")`、先読み設定の照合、観測・行動空間の一致確認を行う。学習・評価用の同じ `make_env` に評価マップ、固定シード、初速を渡す。`_rollout` は毎ステップ `model.predict(..., deterministic=True)` を呼び、ZIPのSHA-256を評価前後で照合する。離散行動は最高確率の操作、連続行動は正規分布の平均を行動範囲に収めた結果を使う。連続行動の要求値 `requested_action` は2成分の操舵・ペダル指令で、適用値の操舵・アクセル・ブレーキとともに保存する。ケース単位で結果を保存し、同じモデルと条件で成果物が揃っている評価は再実行時に再利用する。

## 走行指標

- マップの幾何と目標経路は `geometry.py` の `RouteGeometry` から得る。指定車線はリセット時に指定された車線を道路区間間で接続した経路で、車体中心と目標車線中心の距離を計測する。車線境界には現行の5%許容幅を適用する。同じ指定経路に沿ったlane IDの更新は走行上の逸脱に数えない。道路逸脱は環境の終了フラグから取得する。
- 旋回通過は、目標旋回区間と同方向車道に進入し、連続して走行した後、出口側の車道に達したことを条件とする。旋回内速度と停止の範囲はSCSで同方向旋回車道、SXSでMetaDriveの交差点コネクターが占める車道領域を使用する。進入・通過時速度のサンプルは各境界を越えた時点で採用する。進入10 m手前から進入までと、通過から10 m先までの速度差も算出する。
- 評価用の持続停止の既存定義が見つからなかったため、同じ物理領域で1 km/h未満が連続2秒以上の走行を停止とし、速度1 km/h以上への復帰を再発進として記録する。初期状態から継続する停止、進入前、旋回中、通過後を区別する。時間切れまで継続した停止を別のフラグで保存する。途中無停止かつ車線維持のゴール到達には、ゴール到達と旋回通過の両方を要求する。
- 横加速度の0.8 m/s²超過頻度と超過量は、報酬が参照する所要横加速度と実測横加速度についてそれぞれ計算する。超過量は `max(|a| − 0.8, 0)` で、平均は有効サンプル全体から算出する。無効サンプルは欠測として扱う。再発進率の分母は該当する停止が発生したエピソード数とする。
- `_record` はstepごとの実際の5報酬値と返却された総報酬を読み、誤差1e-8以内で整合することを照合する。リセット行は速度・位置・初期観測確認用で、報酬集計の対象外とする。進捗を参照した車線、予測位置・距離・目標と先読み誤差の一致確認に必要なデータを圧縮ログに保存する。
- `reward_windows` は同一物理領域の連続区間を一行に集計する。初動2秒、各持続停止の直前2秒と停止中の診断窓は、走行領域別の窓と重なり得る。行ごとに対象ステップ数、時間、位置、速度、報酬項の割引なし合計とステップ平均を持つ。
- `matched_stop_rewards.csv` は、同じマップ・シード・初速の最終モデル間で、初期位置、進入前、旋回内、通過後の各領域における停止の報酬を比較する。同一の物理領域で、停止区間の経路位置に前後2.5 mを加えた範囲を、比較先が同方向車道内で1 km/h以上で移動したステップを採用する。採用サンプル数、相当する走行時間、区間の両端の経路位置と世界座標、速度を記録する。報酬項ごとの平均差は停止側から移動側を引いた1ステップ当たりの観測値とし、累積値も両側で記録する。

## 既存スクリプトと呼び出し

| 既存の入口・関数 | 入力と出力 | 今回の利用 |
|---|---|---|
| `evaluate.py --config <TOML> --model <ZIP> --record-gif --deterministic` | 学習済みPPOと既存実験TOMLを読み、`outputs/<profile>/evaluation/` に評価JSON、JSONL、GIF、MP4、フレームPNGを出力する。 `--seed` は方策側の乱数に使用する。 | 同じ `PPO.load` と決定論的 `predict`、SHA-256と終了理由の既存処理を使用する。今回の環境と条件表に対応する入口は `experiments.scs_transfer.evaluate`。 |
| `evaluation_visualization.py` の `derive_timing`、`make_step_telemetry`、`overlay_lookahead_bev`、`compose_telemetry_panel` | リセット済み環境、経路、行動、ステップ情報を読み、制御周期を計算してMetaDriveの俯瞰フレームに注視点と走行情報を重ねる。 | 既存の描画をリセットと全実行ステップに適用する。初期速度、ステアリング、アクセル・ブレーキ、走行軌跡、終了理由をGIFで表示する。横加速度と先読み誤差は時系列PNGに表示する。 |
| `input_attribution/visuals.py` の `render_rollout_gif` | 相対PNGパス付きフレーム記録、走行ディレクトリ、出力GIFパス、制御周期を受け取り、GIFとフレーム・時間の整合検証を返す。 | 一時PNGからGIFを作る。リセット状態を先頭に1フレーム置き、以後を制御周期1フレームで終端まで保存する。再生時間は走行時間よりリセットの1周期分長い。 |
| `tools/scene_catalog.py` の `_write_html`、`tools/scene_catalog_gallery.py` の `build_gallery` | カタログ設定と道路GIF等を使い、シナリオ一覧をローカルHTMLに集約する。 | 既存のシーンGIF一覧の生成経路。 |
| `input_attribution/reporting.py` の `generate_report`、`_image_link`、`_media_grid` | 既存の走行分析データを読み、GIFやグラフへの相対リンクを含む静的レポートHTMLを生成する。 | 今回のGIF・グラフの組み合わせに使える既存HTML描画処理。 |

## 出力と再現

```bash
MPLCONFIGDIR=/tmp/scs-transfer-mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -B -m experiments.scs_transfer.evaluate \
  --output-dir "$SCS_TRANSFER_OUTPUT" --diagnostics
```

`--model P` などで完了済みのモデルを指定できる。各最終条件の `evaluation/<case_id>/result.json` には使用モデル、ステップ数、終端、GIFの検証情報を記録する。`steps.jsonl.gz` にリセットから終端までの行を保存し、`timeseries.png` と `trajectory.png` を作る。横断集計は `summary.csv`、`diagnostics.csv`、`episodes.csv`、`termination_reasons.csv`、`phase_rewards.csv` に保存する。

`checkpoint_comparisons.csv` は、同じ道路と初速で評価したモデルのうち、旋回通過から旋回内停止へ、旋回進入から持続停止での時間切れへ、旋回進入から進入前の道路逸脱へと走行結果が変化した代表ペアを記録する。各種類について後の評価時点を優先し、その時点より前で最も新しい該当チェックポイントと対にする。既存の診断にGIFを追加する際は、再走行した初回観測と全ステップのログを保存済みの値と照合し、走行ログを保持したままGIFと図の参照を追記する。

`python -m experiments.scs_transfer.replay_check --output-dir "$SCS_TRANSFER_OUTPUT" --require-complete` は各最終評価と同じZIP・マップ・初速で1回再走行する。初回観測、全ステップの操作指令、座標軌跡、返却報酬、終了理由の差と件数を `report/replay_check.csv` に逐次保存する。再走行は再現性確認用で、成功率などの分母は元の1回を用いる。

### 道路逸脱終端の再走行確認

`replay_check.py` の `_end_road_checks` は再走行の最終ステップ直後に車両フラグを読み、正式ログの終端と照合する。MetaDriveの `metadrive/envs/metadrive_env.py:234` の `_is_out_of_road` が道路逸脱に分類する条件は、車線表面が検出されないこと、設定に応じた経路外フラグまたは実線・歩道接触、および設定に応じた破線接触である。実線フラグは `metadrive/component/vehicle/base_vehicle.py:751` の `_state_check` が物理ワールド上の車体シャーシ接触を使って設定する。

車線維持指標は車体中心を、実線・歩道への接触判定は車体シャーシを参照する。各走行の終端で成立した条件、中心横偏差、許容幅は、当該実行の `report/replay_check.csv` と分析HTMLの操作表を参照する。
