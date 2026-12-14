# MetaDrive RL (Stable-Baselines3)

MetaDrive 環境を Stable-Baselines3 の PPO で学習・評価するためのプロジェクトです。学習・評価などの Python コマンドは、この README があるプロジェクトルートで実行します。 `configs/official.toml` は、MetaDrive公式の Stable-Baselines3 サンプル相当の例です。

報酬の定義・実験報告・再現手順は[共有資料](docs/README.md)から、調査中の問い・設計案・判断の経緯は[作業ノート](notes/README.md)から探せます。

実験を始める前に、[ファイルの配置](docs/project-structure.md)と[実験の計画・記録手順](docs/experiment-guide.md)を確認してください。[実験索引](docs/experiment-index.md)には既存の結果と、GitHub Copilot に Excel 報告書を依頼する例があります。

会社の PC に実験管理用のスキルを導入する場合は、別途配布する `copilot-experiment-kit.zip` の [導入手順](START_HERE.md)を参照してください。

[方針A・試験Dの走行GIF一覧](docs/other_participants/policy_a_gifs/README.md) で、交差点の右折・左折とカーブ3件を、速度超過の追加係数0.5と1.0で見比べられます。

[交差点の走行実験ダッシュボード](docs/experiment_dashboard.html) はブラウザーで直接開けます。Codexは交差点の学習・評価を終えるたびに、試した条件と結果をこのHTMLに追記します。

報酬の優先度と実験結果は[報酬の比較表](docs/MetaDrive_4手法比較_改善施策と実験履歴.html)に、4手法の比較と全施策は[実験履歴](docs/MetaDrive_4手法比較_改善施策と実験履歴.md)にまとめています。

第6回のPPOハイパーパラメータ実験については、[実験結果と別PCでの再開手順](docs/round6_handoff.md)に4試験の比較と、保存モデル・走行映像の復元方法をまとめています。

前方注視を使う実験も、専用CLIではなく通常の `train.py` / `evaluate.py` に同じ TOML を渡して実行します。`[lookahead]` を省略するとbaseline、tableがあり `pp_weight = 0.0` なら注視点3値だけ、正値ならPP不一致ペナルティも追加します。詳しくは [lookahead_learning の手順](lookahead_learning/docs/README.md) を参照してください。

## 別PCへlookahead_learningを移植する

配布ZIPをリポジトリ直下の [lookahead_learning_update_acceleration.zip](lookahead_learning_update_acceleration.zip) に配置しています。
別PCで空の場所へ展開し、出てきた `lookahead_learning_update/` を既存 `lookahead_learning/` の隣に置いてください。
Copilotには **「lookahead_learning_update/START_HERE.md を読んで実施してください」** と伝えるだけで進められます。
機能1・2を保持して機能3（等加速度予測）を追加する版です。旧 [lookahead_learning_update.zip](lookahead_learning_update.zip) は機能1・2版としてそのまま保存しています。
報酬の意味・数式・限界は [報酬解説](lookahead_learning/docs/time_prediction.md)、4条件と併用例の実行方法は [比較手順](lookahead_learning/docs/README.md) にあります。
依頼の詳細はZIP内のファイルに保存済みです。既存フォルダを上書きせず、バックアップ・不足差分の適用・軽量検証まで指示しています。

## 環境構築

`requirements.txt` は `../metadrive` を editable install します。このリポジトリと `metadrive/` を同じ親ディレクトリの直下に配置してください。

```text
<workspace>/
├── metadrive/
└── <this-project>/
```

`metadrive/` をまだ取得していない場合は、このリポジトリを含む親ディレクトリで MetaDrive公式リポジトリを clone します。

```bash
git clone https://github.com/metadriverse/metadrive.git metadrive
```

次に、この README があるプロジェクトルートへ移動して、仮想環境と依存関係を作成します。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m metadrive.pull_asset
```

最後のコマンドは MetaDrive の実行に必要な asset を取得します。この処理にはネットワーク接続が必要です。Python 3.12 で動作を確認しています。

## 学習方法

`configs/official.toml` は MetaDrive公式サンプルと同じ学習タスクと主要 PPO パラメータを使う例です。`map = "C"`、3×3 の離散 Action、`horizon = 500`、scenario seed 5 の1 scenario、4並列環境、`MlpPolicy`、`n_steps = 4096`、`total_timesteps = 300000` を指定し、実行 device は `cpu` に固定しています。

```bash
.venv/bin/python train.py --config configs/official.toml
```

学習が完了すると、モデルは `models/official.zip`、実行メタデータは `outputs/official/training/training_metadata.json` に保存されます。TensorBoard ログは TOML の `name` を使った `logs/tensorboard/<name>/`（この例では `logs/tensorboard/official/`）に保存され、連番は付きません。同じ `name` で再学習すると、その実験フォルダ内の前回のイベントファイルを学習開始時に削除し、最新の学習曲線に置き換えます。実際の保存先はメタデータの `artifacts.tensorboard_log_directory` に記録します。Monitor はエピソード統計の集計に使用し、CSV ファイルは出力しません。

## 評価方法

公式サンプル相当の設定で学習したモデルを評価します。

```bash
.venv/bin/python evaluate.py --config configs/official.toml
```

この設定では `models/official.zip` を読み込み、`outputs/official/evaluation/` に `evaluation.json`、`evaluation_steps.jsonl`、可視化成果物を保存します。可視化を出力しない場合は次を実行します。

```bash
.venv/bin/python evaluate.py --config configs/official.toml --no-record-gif
```

別のモデルを指定する場合は、`--model models/<model-name>.zip` を追加します。

`[lookahead]` 付きで学習したモデルを同じ設定で評価すると、各エピソードの GIF・MP4・PNG に、検証済みの車線中心線を青緑の線、そのステップの行動を選ぶ際に観測した注視点を橙色の輪で表示します。カメラは固定経路全体が収まる画角です。車両は行動後の位置に描きます。注視点が無効なステップは凡例に `Decision lookahead (unavailable)` と表示し、輪を省きます。点の世界座標は `evaluation_steps.jsonl` の `lookahead_learning.pre_step.preview.q_xy`、有効フラグは同じ箇所の `preview_valid` です。

学習・評価の成果物は、TOML の `name` を使った `outputs/<name>/training/` と `outputs/<name>/evaluation/` に保存します。同じ `name` で再実行すると同じ保存先を更新します。評価対象のモデルや `evaluation.output_prefix` を変えても、成果物ディレクトリは変わりません。この作業環境の既存成果物もこの構成へ移行済みです。同居していた `official_start_lane_return_penalty200` は別の実験フォルダに分けて保持しています。

## configファイル

設定は TOML で記述します。実験名と学習モデル名は `name` 一つで管理し、モデルは `models/<name>.zip` に保存します。

`default_model_name`、`training.model_name`、学習 CLI の `--model-name` は廃止しました。旧設定を使う場合はこれらの項目を削除し、`name` に実験名を指定してください。この作業環境の既存公式モデルも `models/official.zip` に移行済みです。別の保存済みモデルを評価する場合は `--model` でパスを指定できます。

- `configs/official.toml`: MetaDrive公式の Stable-Baselines3 サンプル相当の例です。
- `configs/generalization.toml`: 手続き生成道路で学習し、別の scenario 範囲で評価する設定です。
- `configs/example_experiment.toml`: 新しい実験を作るためのテンプレートです。
- `configs/official_start_lane_return.toml`: reset 時の開始レーンを維持して到着することを目指す baseline です。
- `configs/official_start_lane_return_penalty200.toml`: 保存済みの penalty200 実験を同名で学習・評価する設定です。
- `configs/official_start_lane_return_lookahead.toml`: `lookahead_m = 6.0`、
  `pp_weight = 0.0` の前方注視入力例です。
- `configs/01_official_start_lane_return_idle_penalty.toml`: 低速 penalty の一要因実験です。
- `configs/02_official_start_lane_return_progress_balance.toml`: 開始レーン中心 cost の係数を下げる一要因実験です。
- `configs/03_official_start_lane_return_timeout_penalty.toml`: 純粋な時間切れ penalty の一要因実験です。
- `configs/04_official_start_lane_return_duckietown_progress.toml`: 開始レーン内の前進距離だけを報酬化する Duckietown 方式の実験です。

開始レーン維持実験の実行順、設定差、評価結果、成果物、再現方法は [実験記録](docs/official_start_lane_return_experiments.md) を参照してください。

テンプレートをコピーして値を編集し、学習と評価に同じファイルを渡します。

```bash
cp configs/example_experiment.toml configs/my_experiment.toml
.venv/bin/python train.py --config configs/my_experiment.toml
.venv/bin/python evaluate.py --config configs/my_experiment.toml
```

**root**

| 項目 | 必須 | 意味 |
| --- | --- | --- |
| `schema_version` | はい | 設定形式の識別子です。テンプレートの値を変更しません。 |
| `name` | はい | 実験名とモデル名です。`models/<name>.zip`、成果物の `outputs/<name>/`、TensorBoard の `logs/tensorboard/<name>/` に使われます。 |
| `algorithm` | はい | 学習アルゴリズムです。`ppo` を指定します。 |
| `[training]` | はい | PPO の学習設定です。 |
| `[evaluation]` | はい | 保存済みモデルの評価設定です。table 自体は必須で、内部 key はすべて任意です。 |
| `[environment]` | はい | MetaDrive 環境設定です。 |

**`[training]`**

| 項目 | 必須 | 意味 |
| --- | --- | --- |
| `policy` | はい | PPO に渡す Policy 名です。公式設定は `MlpPolicy` です。 |
| `seed` | はい | PPO と学習 worker の乱数 seed です。 |
| `num_envs` | はい | `SubprocVecEnv` で並列に動かす環境数です。 |
| `n_steps` | はい | PPO 更新前に各環境から収集する rollout 長です。 |
| `total_timesteps` | はい | `model.learn()` に要求する最小環境 step 数です。 |
| `log_interval` | はい | `model.learn()` のログ出力間隔です。 |
| `device` | いいえ | PPO に渡す計算デバイスです。例: `cpu`、`cuda`、`auto`。 |
| `log_file` | いいえ | 標準出力と標準エラーの複製先です。相対パスはプロジェクト直下から解決されます。 |
| `learning_rate` | いいえ | PPO optimizer の学習率です。 |
| `batch_size` | いいえ | PPO 更新時の mini-batch サイズです。 |
| `n_epochs` | いいえ | 1 rollout に対する PPO 更新 epoch 数です。 |
| `gamma` | いいえ | 割引率です。 |
| `gae_lambda` | いいえ | Generalized Advantage Estimation の係数です。 |
| `clip_range` | いいえ | PPO の方策更新を制限する clip 範囲です。 |
| `normalize_advantage` | いいえ | advantage を正規化するかどうかです。 |
| `ent_coef` | いいえ | entropy bonus の係数です。 |
| `vf_coef` | いいえ | value function loss の係数です。 |
| `max_grad_norm` | いいえ | 勾配 clipping の最大ノルムです。 |

`learning_rate` から `max_grad_norm` までは省略時に PPO の標準値が補完されます。

**`[evaluation]`**

| 項目 | 必須 | 意味 |
| --- | --- | --- |
| `model_path` | いいえ | 読み込む `.zip` モデルのパスです。省略時は `models/<name>.zip` を読み込みます。 |
| `record_gif` | いいえ | 各評価 episode の GIF、MP4、PNG を記録するかどうかです。 |
| `output_prefix` | いいえ | 評価ログ名のベース名です。省略時は `name` を使います。評価成果物は `outputs/<name>/evaluation/` に保存します。 |
| `seed` | いいえ | 評価時の乱数 seed です。省略時は `training.seed` を使います。 |
| `device` | いいえ | `PPO.load()` に渡す計算デバイスです。省略時は `cpu` です。 |
| `log_file` | いいえ | 標準出力と標準エラーの複製先です。相対パスはプロジェクト直下から解決されます。 |
| `deterministic` | いいえ | `model.predict()` で決定論的に Action を選ぶかどうかです。 |

**`[environment]`**

`[environment.common]` の値は `[environment.train]` と `[environment.evaluation]` に再帰的に統合され、同じ項目は各 stage 側の値が優先されます。各 stage の有効な設定には `start_seed` と `num_scenarios` が必要です。

| 項目 | 必須 | 意味 |
| --- | --- | --- |
| `[environment.common]` | いいえ | 学習と評価に共通の MetaDrive 設定です。 |
| `[environment.train]` | はい | 学習環境だけに適用する設定です。 |
| `[environment.evaluation]` | はい | 評価環境だけに適用する設定です。評価は指定した scenario 範囲を先頭から1回ずつ実行します。 |
| `start_seed` | はい（各 stage） | scenario 範囲の先頭 seed です。 |
| `num_scenarios` | はい（各 stage） | scenario の数です。正の整数を指定します。 |

公式設定で `[environment.common]` に置く主要な MetaDrive 項目は次のとおりです。

| 項目 | 公式設定の値 | 意味 |
| --- | --- | --- |
| `map` | `"C"` | 使用する道路 map です。 |
| `discrete_action` | `true` | 離散 Action を使います。 |
| `discrete_steering_dim` | `3` | steering の離散段階数です。 |
| `discrete_throttle_dim` | `3` | throttle/brake の離散段階数です。3×3 で9 Actionになります。 |
| `horizon` | `500` | 1 episode の最大 step 数です。 |
| `random_spawn_lane_index` | `false` | spawn lane をランダムに選ぶかどうかです。 |
| `traffic_density` | `0` | 交通量です。 |
| `accident_prob` | `0` | 事故生成の確率です。 |
| `log_level` | `50` | MetaDrive のログレベルです。 |

そのほかの MetaDrive 設定も `common` または各 stage に記述できます。評価経路は single-agent の離散 Action を対象とするため、`discrete_action = true` が必要です。指定する場合は `use_multi_discrete = false`、`is_multi_agent = false`、`num_agents = 1` とし、離散 Action の各次元は2以上にします。
