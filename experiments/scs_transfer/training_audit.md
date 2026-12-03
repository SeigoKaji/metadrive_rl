# PPO学習設定とチェックポイントの確認

実験用CLIの `experiments/scs_transfer/train.py` は、学習設定の参照元を環境と共有する。参照元は `lookahead_learning/examples/time_prediction_acceleration_lateral.toml` の `[training]` と `[evaluation]`。学習器は stable-baselines3 2.9.0 の PPO、環境は MetaDrive 0.4.3。既存の `train.py:329` と同様に `SubprocVecEnv` と `Monitor` を利用する。

## 学習設定

| 項目 | 実効値 |
|---|---|
| 学習器・デバイス | PPO、MlpPolicy、CPU |
| 学習乱数シード | 0。親プロセスの Python・NumPy・PyTorch と各workerの空間の乱数に使用 |
| 並列環境数 | 4 |
| 各環境のロールアウト長 | 4,096ステップ |
| PPO更新1回当たりの遷移数 | 16,384 |
| 学習率と学習率スケジューラ | 全更新で0.0003の定数 |
| ミニバッチサイズ・エポック | 64、ロールアウトあたり10エポック |
| `gamma`・`gae_lambda` | 0.99、0.95 |
| `clip_range`・`clip_range_vf` | 0.2の定数、`None` |
| `ent_coef`・`vf_coef` | 0.0、0.5 |
| `max_grad_norm` | 0.5 |
| Advantage正規化 | ミニバッチ内で有効 |
| その他のPPO設定 | `use_sde=False`、`sde_sample_freq=-1`、`target_kl=None` |
| ネットワーク | Flatten。Actor・Criticともに64、64の2隠れ層で各層Tanh。Actorは行動空間に応じた分布を、Criticは状態価値を出力 |
| Optimizer | Adam、`eps=1e-5` |
| 観測空間 | `Box(0.0, 1.0, (262,), float32)` |
| 行動空間 | 離散は `Discrete(9)`。連続は操舵と符号付きペダル指令の `Box(-1,1,(2,),float32)` |
| 正規化 | 環境側の観測のスケーリングを使用。VecNormalizeの観測・報酬正規化と移行する統計なし |
| 制御／物理周期 | 0.1秒／0.02秒。1制御につき5物理ステップ |
| チェックポイント | PPO最適化が完了するたびに1個。通常は16,384遷移間隔 |
| 推論 | 既存 `evaluate.py:494`・`:536` と同じ固定シナリオあたり1エピソード、決定論的な行動選択 |

ネットワーク、空間、終了条件を含むMetaDriveの設定、依存ライブラリのバージョンは各条件の `effective_config.json` に保存する。離散行動のActorはカテゴリ9個のロジットを出し、連続行動のActorは独立な2成分の正規分布を使う。連続行動のPPOは、学習時に分布からサンプリングした値を環境に渡す直前に範囲内に収める。決定論的評価では分布の平均を範囲内に収める。環境側で有効な終了条件と、速度・報酬や先読みの適用条件は環境の監査記録を参照。

学習用の乱数と道路生成用シードは独立に管理する。各PPOに学習乱数を設定した後、`PPO(seed=...)` は省略する。Pの各workerは、遷移数が最少の学習シードをエピソード開始時に選ぶ。選択候補は1・5・10に限定し、同数ならworker番号に応じて優先順をずらす。各シードの遷移数の差はエピソード長の上限によってworkerあたり500以下、4 worker合計で2,000以下となる。A・Cの各workerは条件表の単一シードを使用する。実際の各遷移の `info["env_seed"]` を検査して `seed_usage.csv` に記録する。`episodes_started` は遷移を1件以上収集したエピソード数、`episodes_completed` は終了まで収集した件数。

## ステップ数と転移

| 実験 | `learn(total_timesteps=...)` の初回要求 | 通常設定の実遷移数 | ロールアウト更新 | Optimizerエポック | モデルごとの累積遷移数 |
|---|---:|---:|---:|---:|---:|
| P | 600,000 | 606,208 | 37 | 370 | 606,208 |
| A各条件 | 600,000 | 606,208 | 37 | 370 | 606,208 |
| C各条件 | 150,000 | 163,840 | 10 | 100 | 770,048 |

SB3 `common/on_policy_algorithm.py:323` は要求遷移数に達するまで16,384遷移のロールアウトを収集して最適化する。表の値はその丸めに基づく通常設定の計算値で、実測は各条件の `training_summary.json` に記録する。AとCのSXS同経験量の比較には、双方の `checkpoints/00163840.zip` を使用する。Pを4条件で共有するので、全条件の要求遷移数は360万、ロールアウトへの丸めを含む実遷移数は3,686,400の見込みとなる。

各CはPの `final.zip` のSHA-256と完了記録を検証する。同じ初期化手順で新しいPPOを作成し、Actor・Criticのテンソルを `load_state_dict(..., strict=True)` でコピーする。コピー済みテンソルのハッシュと元のPのポリシーハッシュが完全に一致し、Adamの状態エントリが0であることを `transfer_verification.json` に記録する。学習率は新しい定数スケジュールを用いる。SXSのPPOカウンターは0から開始。Scs経験の実測総数を各Cの進捗メタデータに別途保持する。

## ログ、再開、検証

`RecordedPPO.train` は既存PPOの更新直後に `ppo_updates.csv`、`training_episodes.csv`、`seed_usage.csv`、`training_summary.json`、TensorBoardログを出力する。エピソードの集計は各更新までのロールアウト内に終了したエピソードを対象とする。エピソードの報酬はMonitorが取得した環境報酬。 `TransitionLedger` はVecEnvから得た各遷移の報酬を5項の和と照合する。照合はSB3 `on_policy_algorithm.py:234` で、時間切れの最終観測に対する `gamma * V(observation)` を学習用バッファへ加える前に行う。EntropyはSB3の `entropy_loss` の符号を反転した値。

中断時は `--resume` で、SHA-256を照合した最後の更新済みチェックポイントから再開する。Actor・Critic、Adamの状態、Stageのステップカウンター、シード別の使用済み遷移数を復元し、`model.learn(total_timesteps=要求値−既存遷移数, reset_num_timesteps=False)` を呼び出す。SB3 `common/base_class.py:414` は既存カウンターを内部目標値に足し戻す。物理シミュレーターと収集中だったエピソードはリセットされ、再開時の学習乱数は基準シードと保存済み遷移数から設定する。連続実行とのビット単位の同一性は要求しない。完了済みの条件はハッシュ検証後にスキップする。

Linux実行環境ではSB3既定の `forkserver` が、ローカルUnixソケットの作成時にサンドボックスで拒否された。匿名パイプを使う `fork` で実行し、各workerでMetaDriveのエンジンを初期化する。親のPyTorchは1計算スレッド。観測空間と行動空間がPとSXSで一致することを転移前に検証し、最終モデルは標準の `PPO.load` で再読込してポリシーのハッシュを比較。

短時間確認の実行例。上部で設定した変数を使い、正式な学習出力と別の未使用フォルダを指定する。

```bash
MPLCONFIGDIR=/tmp/metadrive-scs-transfer-mpl .venv/bin/python -B -m experiments.scs_transfer.train \
  --id P --id C-02 --smoke --resume --output-root "${SCS_TRANSFER_OUTPUT}_smoke"
```

本学習の実行および再開コマンド

```bash
MPLCONFIGDIR=/tmp/metadrive-scs-transfer-mpl .venv/bin/python -B -m experiments.scs_transfer.train \
  --id all --resume --output-root "$SCS_TRANSFER_OUTPUT"
```

`--id all` の処理順はP、A-01～A-04、C-01～C-04。条件を指定した起動にも対応し、Cの前に同じ出力先のPが完了していることを検証する。各条件は指定した実験出力先の `<ID>/` に保存する。
