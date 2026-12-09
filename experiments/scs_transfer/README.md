# SCS事前学習とSXSへの転移実験

これまでの目的・実験条件・結果は[4回のPPO比較実験の記録](../../docs/metadrive_ppo_experiment_history.md)にまとめています。[同じ記録をHTMLで開く](../../docs/metadrive_ppo_experiment_history.html)。

## 今後の実験方針

新規学習の既定は自車の最大速度設定80 km/h、速度報酬の基準・上限60 km/hです。第8回と初速0追加実験の保存モデルは両方60 km/hで学習しました。旧モデルの再評価、第8回の重みからの延長学習、およびその延長と条件をそろえる対照実験では、元モデルの実効設定を引き継ぎます。80 km/hで新しく学習する際は新しい出力先を指定してください。

第6・7回はSXSを新規に学習するA系列、第8回はXの右折・左折を対象としました。A-01〜04は順に「シード0・初速0」「シード0・初速30」「シード1・初速0」「シード1・初速30」です（初速はkm/h）。毎回のHTMLには依頼された条件・比較の結果と対応する走行を掲載します。全系列をまとめるHTMLは明示的に依頼されたときに作ります。

## 第11回　予測ペナルティの重みを比較（第10回の標準条件を含む）

右折・左折それぞれの試験A・Dを5条件で実施します。第10回の標準条件4モデルは1秒先1点・重み0.6で学習します。第11回の16モデルは、5秒先1点で重み0.6と0.02、1〜5秒先5点で重み0.6と0.05を比べます。観測に使う時間先読み座標の正規化幅は1秒版で±10 m、第11回で±100 mです。重みの効果は、先読み設定が同じ2条件で比較します。

### 保存したCPU実験の結果

- [Round 11の5条件・通常走行とGIF](../../docs/cpu_metadrive_artifacts/round11_metadrive_report.html)
- [追実験①　操舵と速度ペダルの切り分け](../../docs/cpu_metadrive_artifacts/round11_followup1_cpu_metadrive/report.md) ／ [追実験②　目標速度を観測に加えた比較](../../docs/cpu_metadrive_artifacts/round11_followup2_cpu_metadrive/report.md)
- [Round 12②　固定距離の経路点5点と15点の比較](../../docs/cpu_metadrive_artifacts/round12_fixed_points_cpu_metadrive/report.md) ／ 走行GIF 12本（Git管理外: `archive/docs/cpu_metadrive_artifacts/round12_fixed_points_cpu_metadrive/round12_gifs.html`）

公開用のコピーには最終モデル、学習条件、評価済みチェックポイントの記録、評価結果を収録しています。学習途中の重みを再び読み込む評価には、実験を実行したPCの `outputs/` にあるチェックポイントZIPを使います。

### MetaDrive標準の到達報酬でCPU再学習

MetaDrive標準の到達報酬を使用します。衝突や道路逸脱を伴わない到達は車線を問わず+10で、道路逸脱は−200です。評価では到着した車線を記録し、指定外の車線に到着した走行は「誤車線で到着」と集計します。各モデルは初速0 km/h、学習シード0から個別に初期化し、32環境で622,592遷移を学習します。学習中の19時点をモデルごとに決定論的に1走行ずつ評価します。

```bash
.venv/bin/python -B -m experiments.scs_transfer.run_round11 --device cpu --jobs 4 --resume
.venv/bin/python -B -m experiments.scs_transfer.round11_report --device cpu
```

`--jobs` は同時に実行するモデル数です。4モデル同時に起動できない環境では `--jobs 2` を指定します。学習・評価は第10回が `outputs/ppo_round10_cpu_metadrive`、第11回が `outputs/ppo_round11_cpu_metadrive` に保存されます。評価と走行GIFの一覧は `outputs/round11_metadrive_report.html` で開けます。評価途中はレポートコマンドに `--partial` を付けると `outputs/round11_metadrive_progress.html` が生成されます。

### 到達報酬を無効にした保存済みのGPU比較

各モデルは初速0 km/h、学習シード0から個別に初期化し、CUDAで60万ステップを指定して学習します。実際の学習量は622,592遷移です。両方向とも道路の制限速度は60 km/h、車両最高速度は80 km/hです。学習中の各19時点をCPUで決定論的に1走行ずつ評価します。

```bash
.venv/bin/python -B -m experiments.scs_transfer.run_round11 --jobs 2 --resume
.venv/bin/python -B -m experiments.scs_transfer.round11_report
```

リポジトリ直下で実行します。入力設定には、リポジトリに収録した第10回の配布用プロファイルを使います。学習・評価の出力先は、第10回の標準条件が `outputs/ppo_round10_gpu_no_arrival`、第11回が `outputs/ppo_round11` です。

別PCでは、`docs/round11_artifacts` を含むリポジトリを取得し、[比較結果と走行GIF](../../docs/round11_report.html)をブラウザーで開きます。到着報酬ありの保存結果は、[第10回の走行結果一覧](../../docs/round10_results_overview.html)で確認できます。

## 第10回　指定経路を基準にした進捗報酬

保存済みの比較では、第9回の280次元入力・Roach速度報酬・横加速度ペナルティありの結果を対照にしました。初速は0 km/h、制限速度は60 km/h、車両最高速度は80 km/hです。[図で見る進捗報酬の変更](../../docs/round10_progress_reward.html)・[到着報酬ありの16モデルの結果とGIF](../../docs/round10_results_overview.html)

現在の学習コマンドは到着報酬を無効にし、右折・左折を新規に学習して各19時点を評価します。学習には第9回の `outputs/ppo_round9_280` が必要です。新規出力の既定は `outputs/ppo_round10_no_arrival_reward`、到着報酬ありの既存出力は `outputs/ppo_round10` です。

```bash
.venv/bin/python -B -m experiments.scs_transfer.run_round10
```

### 同じ試験設定で右折と左折を比べる（60万・120万ステップ）

現在の学習コマンドは到着報酬を無効にし、60万・120万それぞれで右折A・左折A・右折D・左折Dを最初から学習・評価します。`--jobs` は同時に動かす実験の数です。各モデルは32環境で学習します。新規出力の既定は `outputs/ppo_round10_matrix_no_arrival_reward` です。到着報酬ありの既存比較では、60万の右折D・左折Aに `outputs/ppo_round10`、残りに `outputs/ppo_round10_matrix` の結果を使います。[保存済みの比較結果と走行GIF](../../docs/round10_matrix.html)

```bash
.venv/bin/python -B -m experiments.scs_transfer.run_round10_matrix --budget 600000 --jobs 4
.venv/bin/python -B -m experiments.scs_transfer.run_round10_matrix --budget 1200000 --jobs 4
```

### 5秒先の1点と、1〜5秒先の5点を比べる（60万ステップ）

右折・左折と試験A・Dを組み合わせ、先読み2種類で計8モデルを初速0から個別に学習します。学習はCUDA、評価はCPUで行います。各モデルは32環境×1,024ステップを19回、合計622,592遷移学習し、各時点を決定論的に1走行ずつ評価します。到着報酬を無効にした新規出力の既定は `outputs/ppo_round10_time_lookahead_no_arrival_reward`、到着報酬ありの既存出力は `outputs/ppo_round10_time_lookahead` です。1秒版は時間先読み座標を±10 mで正規化してCPUで学習しました。5秒版と1〜5秒版の正規化幅は±100 mです。[観測と報酬の定義](../../lookahead_learning/docs/time_prediction.md)・[保存済みの比較結果と走行GIF](../../docs/round10_lookahead.html)

```bash
.venv/bin/python -B -m experiments.scs_transfer.run_round10_lookahead --jobs 2
```

### 別PCで第10回の結果を開く

到着報酬ありの[全16モデルの結果とGIF](../../docs/round10_results_overview.html)をブラウザーで開けます。`docs/round10_artifacts` に、走行GIF・グラフ・各時点の評価JSONと走行ログ・学習設定とCSV・最終モデルを収録しています。60万・120万比較と先読み比較の新規学習では、元の `outputs/ppo_round10/input_profile.toml` がなければ、配布用フォルダーにある第10回の入力プロファイルを使用します。

次のレポートコマンドは到着報酬ありの既存出力を使って旧HTMLを再生成します。到着報酬オフの出力を指定した場合はエラーになります。各時点の走行ログを含む学習・評価出力がある環境で実行します。

```bash
.venv/bin/python -B -m experiments.scs_transfer.round10_report
.venv/bin/python -B -m experiments.scs_transfer.round10_matrix_report
.venv/bin/python -B -m experiments.scs_transfer.round10_lookahead_report
```

中間モデルの重みファイルは学習出力フォルダーに保存されます。

## 初速0 km/hからの新規学習　60万・120万stepの比較

R8で選んだ右折D（道路seed 0）と左折A（道路seed 5）で、それぞれ60万stepと120万stepのモデルを別々に初期化します。4本とも最初のエピソードから初速0 km/h、学習seed 0です。R8から使うのはコース・経路5点の入力・幅256のネットワーク構成とPPO設定です。操舵・ペダルの探索幅はどちらも標準偏差1.0から始まり、PPOが学習します。

32環境×1,024stepを単位として学習するため、実際の終了時点は622,592と1,212,416stepです。各方向でこの2本の最終モデルに加え、120万stepの学習途中（622,592step）も同じコースで評価します。右折Dは予算全体で学習率を0.0003から0.00003に下げるため、同じ622,592stepでも60万版の学習率は0.00003、120万版は0.000165です。左折Aは0.0003で一定です。

各モデルを1回ずつ走らせ、最初に指定車線を外れるまでに進めた距離を測りました。評価した6走行はすべて発進し、45 m先の旋回入口に届く前に道路を外れました。

| 方向 | 60万版の最終 | 120万版の途中（622,592step） | 120万版の最終 |
|---|---:|---:|---:|
| 右折 | 9.84 m | 5.46 m | 6.90 m |
| 左折 | 7.52 m | 7.52 m | 5.53 m |

今回の初期化記録、実効設定、保存モデルは `outputs/r8_from_rest_budget/<指定step数>/<方向>/` にあります。再現するにはリポジトリ直下で、まだ使用していない出力先を指定して次を実行します。[モデル別の比較と走行GIF](../../outputs/r8_from_rest_budget/report/index.html)・[比較CSV](../../outputs/r8_from_rest_budget/report/comparison.csv)

```bash
budget_dir=outputs/r8_from_rest_budget_repeat
for budget in 600000 1200000; do
  for model in X-R X-L; do
    .venv/bin/python -B -m experiments.scs_transfer.from_rest_budget_train \
      --model "$model" --budget "$budget" --output-root "$budget_dir" || exit 1
  done
done
.venv/bin/python -B -m experiments.scs_transfer.from_rest_budget_evaluate --output-root "$budget_dir" --media
```

## R8後の原因切り分け　初速0 km/hからの発進・操舵と追加学習

第8回の車が停止状態から発進し、車線を保って交差点まで走れるかを調べました。学習・診断・評価の各走行は、出発地点で初速0 km/hから始めます。起点の方策は第8回に初速30 km/hで学習した幅256・経路5点の最終モデルです。右折は試験D・道路seed 0・右端車線、左折は試験A・道路seed 5・左端車線で、旋回入口は発進位置の45 m先です。[Opus 5.5 Highによる実験設計レビュー](../../docs/r8_from_rest_diagnostics_review.md)

- **操舵の診断**では、まず元の方策を初速0で走らせ、その走行のペダル列を使って操舵0を試します。次に同じペダル列と同じ乱数で、各時点の方策の平均操舵に加えるノイズの標準偏差1.0と0.25を各方向32組で比べます。車速が1 km/hに達したら発進と記録します。[各走行の結果](../../outputs/r8_from_rest_diagnostics/diagnostics/episodes.csv)・[同じ乱数での比較](../../outputs/r8_from_rest_diagnostics/diagnostics/pairs.csv)
- **追加学習**では、第8回の622,592遷移時点の重みとAdamの状態を引き継ぎ、初速0で589,824遷移（32環境×1,024ステップ×18回）を追加します。再開時に環境をリセットし、乱数を再設定します。学習率は第8回の最終値（右0.00003、左0.0003）に固定し、32,768遷移ごとに初速0で決定論的に1走行します。累積1,212,416遷移のうち、初速0で学習したのは後半の589,824遷移です。[評価表と走行記録](../../outputs/r8_from_rest_diagnostics/report/extension.html)

次のコマンドは、このチェックアウトにある第8回の保存物を使用します。

```bash
.venv/bin/python -B -m experiments.scs_transfer.from_rest_diagnostics
.venv/bin/python -B -m experiments.scs_transfer.from_rest_extension --jobs 2
SCS_TRANSFER_PROFILE=outputs/ppo_round8/03_selected_256_points/input_profile.toml \
  .venv/bin/python -B -m experiments.scs_transfer.from_rest_evaluate --final-media
```

追加の対照は個別に実行できます。経路追従とペダルの入れ替えは `.venv/bin/python -m experiments.scs_transfer.from_rest_control_probe`、学習済み分布で両操作をサンプルするには `.venv/bin/python -m experiments.scs_transfer.from_rest_policy_sampling` を使います。同じ学習予算の新規学習は `.venv/bin/python -m experiments.scs_transfer.from_rest_scratch --phase train --model X-R` で実行し、同じモデルの `--phase evaluate` で評価します。左折は `X-L` を指定します。[対照・学習乱数を変えた比較結果](../../docs/r8_from_rest_diagnostics_review.md)

## 実施順8　Xの右折・左折

第8回の最終結果ZIP（Git管理外: `archive/docs/round8_artifacts/round8_report.zip`）を展開し、直下の `index.html` を開くと、会社PCで結果・コース図・走行GIFを閲覧できます。全10モデルの最終重みと学習記録、途中を含む190走行の評価を収録しました。7モデル時点の途中版（Git管理外: `archive/docs/round8_artifacts/round8_progress.zip`）

右折は道路seed 0の右端車線（番号2）、左折は道路seed 5の左端車線（番号0）から、各30 km/hで発進します。どちらも旋回入口は発進地点から45 m先です。試験D・Aの256幅を両方向で独立に学習し、方向ごとに選定した試験で経路5点を追加します。幅の比較用に同じX・同じ車線からD・Aの64幅も新規学習します。計10モデルとも学習乱数seedは0、指定600,000遷移、実収集622,592遷移です。

[学習・評価結果と最終走行GIF](../../outputs/ppo_round8/report/index.html) · [コースと発進車線の比較図](../../outputs/ppo_round8/seed_preview/index.html) · [入力・報酬・終了条件の事前確認](../../outputs/ppo_round8/lane_preflight.json)

全190評価で旋回進入・通過・ゴール到達は各0件でした。道路逸脱125件、時間切れ65件で、最終10モデルはすべて道路逸脱でした。最も入口に近づいたのは左折A・256幅＋5点の32,768遷移時です。発進から最大37.22 mまで進み、指定車線を外れる前の進捗は18.45 mでした。

学習、19時点の決定論的評価、最終モデルの再走行、HTML作成を一括で実行できます。別PCでは、最初に第7回の保存アーカイブにある3つの入力プロフィールを復元してください。リポジトリ直下で実行します。

```bash
unzip -n archive/docs/round7_artifacts/round7_report.zip 'ppo_round7/*/input_profile.toml' -d outputs
.venv/bin/python -B -m experiments.scs_transfer.run_round8
```

## 実施順7　PPOの隠れ層幅と経路5点の比較

別PCで結果を閲覧するには、第7回の結果ZIP（Git管理外: `archive/docs/round7_artifacts/round7_report.zip`）を任意のフォルダーに展開し、直下の `index.html` を開きます。

SXSのA-04（道路seed 1、右折、初速30 km/h）で、試験D・試験Aの順にActor/Critic各256×2を学習し、同じ試験の保存済み64幅と比較します。第3段階では前2本の評価から1条件を選び、経路弧長5・25・50・75・100 mの5点を追加して新規学習します。各点の車体座標には共通の±100 m尺度を使い、観測は262から277成分になります。[比較結果・学習曲線・走行GIF](../../outputs/ppo_round7/report/index.html) · [実験設計](../../docs/next_ppo_experiment_design.md)

全3本で各622,592遷移を学習しました。3本目に選んだ試験Aは、5点追加により最終の最大前進距離が12.39 mから13.92 m、指定車線を維持した距離が7.15 mから7.58 mになりました。途中を含む新規57評価の最大は5点追加の557,056遷移時の56.50 mで、旋回進入・通過・ゴールはいずれも0件でした。[全チェックポイントの比較CSV](../../outputs/ppo_round7/report/checkpoints.csv)

第6回の保存結果を復元し、次のコマンドで学習・評価・選定・HTML生成を順に実行できます。既定の出力先は `outputs/ppo_round7` です。別の実験として再実行する場合は `--output-root` で新しいディレクトリを指定します。

```bash
python3 -B -m experiments.scs_transfer.restore_round6
.venv/bin/python -B -m experiments.scs_transfer.run_round7
```

## 実施順6　連続PPOのハイパーパラメータ比較

別PCでの結果閲覧・保存モデルの利用手順と、条件ごとの結果を[第6回の実験記録と引き継ぎ](../../docs/round6_handoff.md)にまとめました。

実施順4と同じSXSの交差点4条件で、試験ごとに4モデル、合計16モデルを新規学習します。先読み位置ペナルティの重みは0.6、学習乱数シードは0です。各モデルに60万遷移を指定し、最後のロールアウトを完了した時点で学習を終えます。以下は1モデルあたりの設定と更新数です。

| 試験 | 並列環境数 | n_steps | batch_size | n_epochs | 学習率 | ロールアウト数 | 勾配更新数 |
|---|---:|---:|---:|---:|---|---:|---:|
| 第4回の保存モデル | 4 | 4,096 | 64 | 10 | 0.0003固定 | 37 | 94,720 |
| 試験A | 32 | 1,024 | 64 | 10 | 0.0003固定 | 19 | 97,280 |
| 試験B | 32 | 1,024 | 256 | 10 | 0.0003固定 | 19 | 24,320 |
| 試験C | 32 | 1,024 | 256 | 5 | 0.0003固定 | 19 | 12,160 |
| 試験D | 32 | 1,024 | 256 | 5 | 0.0003から0.00003に線形減衰 | 19 | 12,160 |

候補表の「現行」列は32並列を仮定した計算例です。比較に使う第4回の保存モデルは4並列・606,208遷移で、試験A〜Dは32並列・622,592遷移です。第4回と試験Aの比較には並列数と `n_steps` の両方の変更が含まれます。試験Dは第1ロールアウトの更新に0.0003、第19ロールアウトの更新に0.00003を使います。

```bash
.venv/bin/python -B -m experiments.scs_transfer.run_round6
```

保存先は `outputs/ppo_round6/trial_A` から `trial_D` です。同じコマンドで保存済みの更新から再開できます。各モデルで途中18回と最終1回を決定論的に評価し、最終走行を再実行して保存結果と照合します。[第4回との比較と走行映像](../../outputs/ppo_round6/report/index.html)

最終16走行、途中288走行とも交差点への進入・通過は0件でした。最終走行では、試験A・Bは各4件とも道路逸脱で終了しました。試験Cでは左折・初速30 km/hの1件、試験Dでは初速30 km/hの左折と右折の2件が交差点手前で停止して時間切れになり、残りは道路逸脱で終了しました。学習率だけを変えたCとDの比較でも、今回の4条件では交差点通過の改善は確認できませんでした。[条件別の最終評価CSV](../../outputs/ppo_round6/report/comparison.csv)

## 実施順5　SACと実施順4の連続PPOを比べる

交差点に入る前に道路を逸脱した実施順4のA系列について、学習アルゴリズムをSACに変えると、指定車線を維持して交差点を通過できるかを調べます。SXSのシード0・1と初速0・30 km/hを組み合わせ、4つの方策を独立に新規学習します。比較元は `outputs/scs_transfer_w0p6_continuous` に保存したPPOの4方策です。

```bash
.venv/bin/python -B -m experiments.scs_transfer.run_sac \
  --baseline outputs/scs_transfer_w0p6_continuous \
  --output-root outputs/sac_sxs_a_w0p6 --jobs 4
```

このコマンドで道路生成、学習、途中・最終評価、最終モデルの再走行、[4条件の比較HTML](../../outputs/sac_sxs_a_w0p6/report/a_sac_vs_ppo.html)と[比較CSV](../../outputs/sac_sxs_a_w0p6/report/a_sac_vs_ppo.csv)の生成まで行います。HTMLはローカルで開けます。フォルダーを移すときは `report/` と `evaluation/` を一緒に移してください。学習済みモデルは各条件の `final.zip`、進捗は `training_summary.json`、学習指標は `sac_updates.csv` にあります。

入力には実施順4で保存したTOMLを使い、環境、2成分の連続行動、等加速度先読みの重み0.6をそろえます。このTOMLにある `algorithm = "ppo"` は比較元の記録です。今回の学習コードはSB3の `SAC` を使い、設定を各条件の `effective_config.json` の `sac` 欄に保存します。4環境、学習乱数0、学習率0.0003、バッチ64、割引率0.99、隠れ層64×2とTanhを引き継ぎます。SACは双子Q、自動エントロピー調整、ターゲット更新係数0.005、リプレイ容量600,000遷移を使います。最初の100遷移を収集後、4遷移ごとに1回学習します。途中の成績は同じ遷移数の保存モデルで比較します。

中断後は同じコマンドで再開できます。確定済みチェックポイントの方策、価値関数、Optimizer、リプレイ、乱数状態を復元し、各シミュレーターは新しいエピソードから収集を再開します。

### 学習と評価の結果

SACは全4条件で交差点に到達する前に停止し、50秒で時間切れになりました。初速0 km/hでは発進地点に留まり、初速30 km/hでは開始1.1秒で1 km/h未満になり、そのまま50秒の終了まで再発進しませんでした。各条件の経路に沿った最大前進距離と、対応するPPOの終了時の挙動は以下のとおりです。

| 条件 | 道路シード・初速 | 発進位置から旋回開始まで | SAC（最大前進） | PPO（最大前進） |
|---|---|---:|---|---|
| A-01 | 0・0 km/h | 116.3 m | 発進位置で時間切れ（0.01 m未満） | 道路逸脱（10.21 m） |
| A-02 | 0・30 km/h | 116.3 m | 停止して時間切れ（3.97 m） | 道路逸脱（13.13 m） |
| A-03 | 1・0 km/h | 123.6 m | 発進位置で時間切れ（0.01 m未満） | 道路逸脱（15.30 m） |
| A-04 | 1・30 km/h | 123.6 m | 停止して時間切れ（4.20 m） | 道路逸脱（17.82 m） |

SACの指定車線逸脱は最終0/4、PPOは4/4でした。旋回進入・通過・ゴール到達は両方式とも最終0/4、途中0/144でした。各条件36個の共通チェックポイントでの途中評価は、SACが時間切れ137件・道路逸脱7件、PPOが時間切れ13件・道路逸脱131件です。SACでは逸脱が減りましたが、停止したまま車線内に留まる挙動が多く、交差点走行の改善は確認できませんでした。学習は各方式・各条件で乱数シード0の1回、評価は各モデル・各条件で固定初期状態の決定論的な1走行です。

SACは各600,000遷移・149,975勾配更新、4条件で計2,400,000遷移を収集しました。比較元PPOは各606,208遷移です。保存後にSACの最終4走行を再実行し、観測、操作、軌跡、報酬、終了理由が一致しました。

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
