# SCS × SXS 比較実験の環境・報酬監査

実験は等加速度併用のTOML設定を読み込む。保存済みの実効値を本ページ冒頭に掲げる。MetaDrive公式の参考実験はSACを使い、本実験ではPPOでSCS事前学習からSXSへの転移を評価する。 [採用した設定](../../lookahead_learning/examples/time_prediction_acceleration_lateral.toml) · [MetaDrive公式参考実験](https://metadrive-simulator.readthedocs.io/en/latest/multigoal_intersection.html)

## 呼出経路と実効設定

- 既存の `train.py:_run_training` は実験TOMLから `env_factory.make_training_env` と `PPO` を作成し、`learn` 後にモデルを保存する。既存入口の `evaluate.py:_evaluate` は同種の方法で環境を作成し、`model.predict(..., deterministic=True)` を各指定シードで1回実行する。評価はシナリオ一覧または範囲を1回ずつ巡回するため、ベース設定を採用すると評価は固定条件あたり1エピソードになる。 [train.py 286行](../../train.py#L286) · [evaluate.py 400行](../../evaluate.py#L400) · [evaluate.py 494行](../../evaluate.py#L494)
- 実験用 `make_env` は、既存の `StartLaneMetaDriveEnv` を継承したホストを作り、既存の `wrap_lookahead_env` で包む。`LookaheadEnv.step` は行動前の履歴を読み、MetaDriveを1制御ステップ進め、行動後の観測を作る。`_lateral_diagnostic`、`_prediction_diagnostic` を呼び、ホスト報酬に両方の結果を加える。等加速度分岐は `prediction_penalty(..., motion_model="constant_acceleration", reference_at_distance=...)` を実際に呼ぶ。 [environment.py make_env 237行](environment.py#L237) · [adapter.py 1572行](../../lookahead_learning/adapter.py#L1572) · [env.py 969行](../../lookahead_learning/env.py#L969) · [env.py 1434行](../../lookahead_learning/env.py#L1434)
- MetaDrive 0.4.3 の実行元は隣接checkout `../metadrive` のコミット `85e5dadc6c7436d324348f6e3d8f8e680c06b4db`。Stable-Baselines3 2.9.0、Gymnasium 1.3.0、Torch 2.13.0 を短時間検証で確認した。
- `[training]` はCPU上の `MlpPolicy`、4並列、乱数シード0、`n_steps=4096`、`learning_rate=0.0003`、`batch_size=64`、`n_epochs=10`、`gamma=0.99`、`gae_lambda=0.95`、`clip_range=0.2`、`ent_coef=0.0`、`vf_coef=0.5`、`max_grad_norm=0.5`、`normalize_advantage=True` を基準とする。ネットワークはSB3既定の `FlattenExtractor` とActor/Critic各64→64の `Tanh`。Actorは離散行動で9個のカテゴリのロジット、連続行動で2次元の正規分布の平均と学習可能な対数標準偏差を使う。Criticは状態価値を1個返す。スカラー学習率はSB3で定数スケジュールになる。学習予算、チェックポイント間隔、実行回数、継承状態は各条件の学習実効設定に保存される。 [採用した設定 25行](../../lookahead_learning/examples/time_prediction_acceleration_lateral.toml#L25) · [SB3 ActorCriticPolicy](https://github.com/DLR-RM/stable-baselines3/blob/v2.9.0/stable_baselines3/common/policies.py#L416)
- 観測は `Box(0,1,(262,),float32)`。MetaDriveの自車・ナビゲーション・Lidar 259次元と固定経路への注視点3次元を連結する。注視点の車体座標を `±10 m` でクリップして `[0,1]` に写し、有効フラグを付ける。観測と報酬に `VecNormalize` を使わない。Advantageの正規化はPPO内の処理。離散行動の `Discrete(9)` は、操舵とアクセル・ブレーキの各指令を `−1, 0, +1` の3段階で組み合わせる。連続行動の `Box(-1,1,(2,),float32)` は、各指令を −1～+1 の範囲で直接渡す。第1成分は操舵、第2成分は正でアクセル、負でブレーキ、0で中立を表す。物理周期0.02秒、1制御5物理tick、制御周期0.1秒。 [adapter.py 1599行](../../lookahead_learning/adapter.py#L1599) · [geometry.py 778行](../../lookahead_learning/geometry.py#L778) · [MetaDrive EnvInputPolicy 40行](../../../metadrive/metadrive/policy/env_input_policy.py#L40) · [MetaDrive BaseEnv 189行](../../../metadrive/metadrive/envs/base_env.py#L189)
- 交通密度・事故確率は0。スポーン車線は従来の ordinal 0、中心線上の縦距離5 m、ランダムスポーン車線は無効。学習側の4 workerはMetaDriveのプロセス内エンジンを各1個所有する。Pは実遷移数が最少のシードをエピソードの開始時に選び、同数の場合の順序をworkerごとにずらす。1 episode の上限500ステップがあるため、各workerでシード間の遷移差は最大500ステップ。SXSの条件は単一シードで固定し、SB3から渡るRL用seedはspaceだけに用いる。 `env_seed` をリセットとステップで検証し、開始数・完了数・遷移数を保持する。 [environment.py 129行](environment.py#L129) · [MetaDrive MetaDriveEnv 60行](../../../metadrive/metadrive/envs/metadrive_env.py#L60) · [MetaDrive BaseEnv 143行](../../../metadrive/metadrive/envs/base_env.py#L143)

## 報酬の式と適用条件

`v` は行動後の平面速度、`Δt=0.1 s`。基礎の進捗・速度項に使う `σ` は、現在のローカライズ車線が現在の経路候補にあれば `+1`。候補に含まれない場合は候補先頭の車線を使い、現在道路の向きに応じて `±1` を使う。 [MetaDrive MetaDriveEnv.reward_function 246行](../../../metadrive/metadrive/envs/metadrive_env.py#L246)

| 実効項 | 式・係数 | 条件 |
|---|---|---|
| 進捗 `progress` | `1.0 · σ · (s_now − s_last)`。`s` は同じ選択車線に射影した縦座標 [m] | `use_lateral_reward=false` で横方向倍率は1。符号付き。クリップなし。終端上書きなら0 |
| 速度 `speed` | `0.1 · σ · min(v_km/h, 60)/60` | MetaDriveの基礎式に今回指定の上限を適用。終端上書きなら0 |
| 必要横加速度 `lateral_accel` | `−0.1 · Δt · max(0, v² · K / 0.8 − 1)²`。`v` [m/s]、`K=max(abs(κ))` [1/m] | 行動前の有効な経路先読み区間から `K` を取得し、行動後の速さを使う。`v² K > 0.8 m/s²` でのみ負値。直線、参照無効、リセット、終了時は0 |
| 先読み位置誤差 `prediction` | `−w_pred · Δt · ||p_pred − q||₂ / d_pred` | 等加速度・一定曲率予測。w_pred は先読み誤差重み、d_pred は誤差の尺度。実効値は冒頭。誤差にノルムを使用 |
| 終端 `terminal` | 指定車線で到達 `+10`、道路逸脱 `−200`、車両・物体衝突は通常 `−5`、誤車線で到達 `−200` | 既存ホストが密な進捗・速度報酬を置換。上書きは `terminal` に全量を割り当てる。単独の時間切れでは0 |

必要横加速度の `0.8` は単位 m/s² の閾値と規格化分母を兼ねる。二乗するのは閾値からの超過比。基準速さは `sqrt(0.8 / K)`。ここでいう必要横加速度は参照経路の曲率に対する要求量。別途計測する実測横加速度は、速度ベクトル差/`Δt` の行動後車体横方向成分で、別列 `measured_lateral_accel_mps2` に記録する。 [lookahead_learning/env.py 918行](../../lookahead_learning/env.py#L918) · [lateral_acceleration.py 96行](../../lookahead_learning/lateral_acceleration.py#L96) · [environment.py 192行](environment.py#L192)

事前確認では旋回の入口手前に車両を置き、同じ中立操作で低速・高速の所要横加速度と罰則を比較する。速度、参照曲率、閾値、実際の報酬を事前確認JSONの `lateral_threshold_checks` に記録する。

進捗・速度は既存ホスト内で `step_reward` に合算されてから終端報酬で上書きされる。今回のホストは既存 `step_reward` から元の速度項を差し引いて進捗を取り出し、上限を適用した速度項を通常ステップに入れる。PP重み、独立した車線中央・誤車線ペナルティ係数、低速ペナルティ率、時間切れペナルティを0にして、代替の車線内進捗方式も無効化した。ホストの `cost` は診断値で、5項には加算されない。返却された環境報酬は毎ステップ `info["scs_transfer"]["rewards"]` の5項の和と照合する。 [environment.py 31行](environment.py#L31) · [environment.py 73行](environment.py#L73) · [start_lane_env.py 758行](../../start_lane_env.py#L758) · [env.py 1518行](../../lookahead_learning/env.py#L1518)

ホストの `return` モードは事故・逸脱優先、誤車線到達は失敗とする既存の終了判定を維持する。道路逸脱は車道外や連続線、歩道との接触で、破線単独と `out_of_route` は終了条件に含めない。車両、物体、建物、人への衝突は既存条件で終了する。建物・人の専用重みはなく、既存の失敗処理が報酬を0以下に抑える。最大500決定の単独打ち切りは `terminated=False, truncated=True`。その最終ステップは進捗・速度を通常どおり計算し、両先読み関連項はスキップする。SB3は純粋な時間切れで `γV(terminal_observation)` を学習用ロールアウト報酬に加える。5項の計測とエピソード報酬にはこのブートストラップを含めない。 [start_lane_env.py 710行](../../start_lane_env.py#L710) · [start_lane_env.py 861行](../../start_lane_env.py#L861) · [MetaDrive MetaDriveEnv 133行](../../../metadrive/metadrive/envs/metadrive_env.py#L133) · [SB3 OnPolicyAlgorithm.collect_rollouts](https://github.com/DLR-RM/stable-baselines3/blob/v2.9.0/stable_baselines3/common/on_policy_algorithm.py#L233)

## 等加速度先読みの実行経路

1. リセット直後または直前の制御ステップの観測状態を `pre` として持ち、行動後 `post` の位置と車体ヨー角を予測の起点とする。行動前後の平面速度ノルム `v_pre, v_post` から `a=(v_post−v_pre)/Δt` [m/s²] を計算する。
2. ヨー角差を `[-π,π)` に折り返し、前後速度の平均×`Δt` で除して曲率を推定する。ステアリング指令はこの式に直接入らず、指令による実際の車体向きの変化が反映される。
3. `T=lookahead_time_s` とし、減速で先読み時間内に停止するときは `τ=v_post/(-a)`、それ以外は `τ=T`。移動距離は `D=v_post τ + a τ²/2`。予測停止後の速度を0とし、距離を停止地点で固定する。負の予測速度や後退距離は出さない。
4. `p_pred` は行動後の車体ヨー角から、一定曲率の円弧上を距離 `D` だけ進めた地点。曲率0では直進。`q` は固定した目標経路に `post` 位置を射影した縦座標 `s_post` から距離 `D` を加えた地点。`s_post + D` が有効な経路外ならその項は0。
5. 前後どちらかで車体前方成分が負、行動後速度が `≤0.1 m/s`、履歴距離 `≤10⁻⁴ m`、予測参照無効、リセットまたはエピソード終了では予測項を適用しない。観測用の注視距離は `v_post T` を使い、報酬用の目標距離 `D` は等加速度式で別に求める。

実際の呼出は `LookaheadEnv.step` → `LookaheadEnv._prediction_diagnostic` → `prediction_penalty` → `estimate_acceleration` / `constant_acceleration_travel` / `MetaDrivePreviewProvider.reference_at_distance` / `predict_position`。 最初の遷移で実際に使用したモデルと重みは事前確認JSONの `initial_steps[].first_transition_prediction` に記録する。 [env.py 969行](../../lookahead_learning/env.py#L969) · [prediction.py 63行](../../lookahead_learning/prediction.py#L63) · [prediction.py 82行](../../lookahead_learning/prediction.py#L82) · [prediction.py 147行](../../lookahead_learning/prediction.py#L147) · [prediction.py 186行](../../lookahead_learning/prediction.py#L186) · [adapter.py 1303行](../../lookahead_learning/adapter.py#L1303)

## 初速・上限確認の実測

`spawn_velocity=[initial_kmh/3.6, 0]` を車体座標で指定する。車両の `reset` がこの速度を `set_velocity` に渡し、同時に車両の `last_velocity` と `last_speed` を設定する。その後、MetaDriveの `BaseEnv._get_reset_return` が最初の観測を作り、`LookaheadEnv.reset` が同じ時点の位置・速度を予測履歴に保存する。新規学習の車両設定は80 km/hで、これを超えると正方向の駆動力がゼロになる。速度報酬の分母と頭打ちは60 km/h。修正前の保存実験では車両設定も60 km/hだった。標準の速度観測は車両設定を使うため、同じ初速30 km/hで旧設定は31/61、新設定は31/81となる。 [environment.py 31行](environment.py#L31) · [MetaDrive BaseVehicle 396行](../../../metadrive/metadrive/component/vehicle/base_vehicle.py#L396) · [MetaDrive BaseVehicle 493行](../../../metadrive/metadrive/component/vehicle/base_vehicle.py#L493) · [MetaDrive BaseVehicle 855行](../../../metadrive/metadrive/component/vehicle/base_vehicle.py#L855) · [MetaDrive BaseEnv 572行](../../../metadrive/metadrive/envs/base_env.py#L572) · [env.py 1366行](../../lookahead_learning/env.py#L1366)

`preflight.py` は初速0・30 km/hでのリセット、初回観測の速度成分、操作前後の速度と加速度を事前確認JSONへ保存する。先読み誤差と停止予測は `first_transition_prediction`、5項の値は `first_transition.rewards` にある。最高速度超での速度報酬と、道路逸脱・ゴール・時間切れの終端報酬は `reward_checks` で照合する。連続行動では中間値の操舵とペダル指令を実際に適用し、要求値と車両が受け取った値を `continuous_control_probes` に記録する。これらは固定操作・位置設定での環境確認。学習した方策の初速と初回遷移は分析HTMLのSXS評価表で確認できる。 [MetaDrive StateObservation 114行](../../../metadrive/metadrive/obs/state_obs.py#L114) · [preflight.py](preflight.py)

## 既存の推論・図表出力

既存の単一bundle評価は `.venv/bin/python -B evaluate.py --config <bundle.toml> --model <model.zip>`。`--record-gif`、`--no-record-gif`、`--deterministic`、`--seed`、`--device`、`--output-prefix`、`--log-file` を受け取る。ログ、GIF、MP4、フレームPNGを `outputs/<bundle name>/evaluation/` に出す。`evaluation_results._EpisodeVisualizationRecorder` が記録を管理し、`evaluation_visualization.overlay_lookahead_bev` と `compose_telemetry_panel` に目標経路と注視点、速度・操作などを渡す。複数GIFをHTMLにまとめる `tools/scene_catalog_gallery.py` は、従来は `tools/scene_catalog.py` の各カタログが出力した `index.html` を入力とする。モデル評価ログからページを作るには今回の結果を同じ形式に渡す処理が必要になる。 [evaluate.py 296行](../../evaluate.py#L296) · [evaluation_results.py 314行](../../evaluation_results.py#L314) · [evaluation_visualization.py 511行](../../evaluation_visualization.py#L511) · [tools/scene_catalog_gallery.py 626行](../../tools/scene_catalog_gallery.py#L626)
