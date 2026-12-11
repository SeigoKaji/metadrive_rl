# 自宅PCの実行担当への依頼

レビュー済みの版で、MetaDriveのシーン01・02・07を学習・評価してください。検収では、自車が各シーンの全参加者を一度も接触せずに通過し、道路外に出ずにゴールした走行を示してください。各シーンは初期重みから個別に学習し、学習と同じシーンで最終モデルを評価します。

本学習（1本あたり50万遷移以上）の開始には、ユーザーの明示承認が必要です。この文書の受領時は、対象の確認、環境の点検、設定差分の提示まで進めてください。確認済みの実効設定とレビュー済みSHA、および本学習の開始許可が引き継ぎで明示されている場合は、同じ承認を再度求めずに進めてください。依存ソースのパスと実行権限は自宅PCで確認してください。push とマージはそれぞれ別の承認事項です。マージは人が担当します。

## 対象の版と実行環境

1. 自宅PCの `metadrive_rl-main` を開いてください。作業ブランチは `experiment/sac-lag-stage2`、差分の基点は `d8788bb` です。作業票 `/tmp/claude-1000/saclag/ticket.md` の最終レビュー済み SHA を使ってください。別のPCで作業票を読めない場合は、引き継ぎ時に親が報告した最終レビュー済み SHA を使ってください。
2. `git rev-parse --verify HEAD` で現在の版がレビュー済み SHA と一致することを確認してください。`git diff --quiet HEAD --` で、追跡ファイルがその版と一致することを確認してください。`git status --short --branch --untracked-files=all` で未追跡ファイルを点検し、実行時に読み込むソースや設定に影響するものがないか確認してください。レビュー済み SHA を手元で参照できない場合は、承認済みの受け渡し方法を親かユーザーに確認してください。
3. `README.md` と `requirements.lock.txt` を参照してください。短い学習を確認した環境は Python 3.12.3、Stable-Baselines3 2.9.0、torch 2.13.0、MetaDrive 0.4.3 です。MetaDrive は `../metadrive` の editable install で、ロックファイルにソースの SHA `85e5dadc6c7436d324348f6e3d8f8e680c06b4db` を記録しています。実行する環境でソースの版、アセット、Python と主要依存の版を確認してください。
4. 段階1・2はCPUを使い、1本につき4個のシミュレータ環境を起動します。比較用PPO試験DはCUDAを使い、本学習では1本につき32環境を起動します。実行する `.venv/bin/python` で `torch.cuda.is_available()` とGPUを確認してください。CUDAが使える実行経路に権限が必要な場合は、その権限を確認してください。

## 開始承認の前に提示する設定

自宅PCで使う既存プロファイルを、同じ版の `MetaDriveEnv.default_config()` と比べてください。段階1・2は `train_sac_lag.stage_environment`、比較用PPOは `run_policy_a._profile` の試験D、地図 `S`、衝突罰の大きさ20を使います。`environment.env_description` は学習や物理エンジンの起動をせずに、展開後の環境とラッパーの設定を返します。プロファイルを指定するときは `SCS_TRANSFER_PROFILE` を環境モジュールの読み込み前に設定してください。世代の違う学習結果を混ぜないよう、旧出力先は参照のみに使ってください。

| 項目 | 実験で使う値 |
| --- | --- |
| シーン共通 | 地図 `S`、地図seed 0、同方向2車線、開始車線を固定、初速0 km/h、交通密度0です。01は自車線の30 m先に停止車1台、02は30 m先の自車線外側の端に静止歩行者1人、07は自車線の30 m先と隣車線の80 m先に停止車各1台を置きます。車両の最高速度は80 km/hです。 |
| 道路外とゴール | 道路外はMetaDrive既定の−5点で終了します。`start_lane_objective = "off"` で、どの車線のゴールも認めます。`start_lane_terminal_penalty` の値を表示する場合は、開始車線の目的が `off` のため罰の適用は無効と記載してください。 |
| 段階1とPPO試験D | 走行上限は500ステップです。01・07の車両衝突と02の歩行者衝突は−20点で終了します。前進報酬の横ずれ係数、向きの報酬0.05点/rad、重み0.02の5秒先予測罰、Roach式速度報酬を使います。道路の制限速度は60 km/hで、速度超過側の減点は1.5倍です。観測は経路点を含む310次元です。 |
| 段階2 | 走行上限は1,500ステップです。車両・物体・歩行者との衝突で走行を続けます。標準報酬は前進量の係数1.0、速度係数0.1と基準速度80 km/h、ゴール+10点、車両・物体との衝突−5点です。歩行者専用の報酬罰はありません。標準観測は259次元です。コストを制約する乗数には比例・積分・微分（PID）制御を使い、容量500,000遷移のリプレイバッファから一様に抽出します。 |

上の表に加えて、ホスト設定の既定との差分と、観測・報酬のラッパーの設定をシーン別に提示してください。制御に影響する値、値が無効な設定、表示やログだけに関わる設定を示してください。ユーザーが実効設定を確認し、本学習の開始を明示的に承認してから起動してください。段階ごとの詳細は `docs/other_participants/sac_lag_stage_differences.md` と `docs/other_participants/sac_lag_design.md` にあります。

## 承認後の起動

本学習は段階1の6本、段階2の3本、比較用PPO試験Dの3本の順です。各系列は01から始めます。段階1とPPO試験Dは1本につき622,592遷移、段階2は1本につき500,000遷移です。比較用PPOは新しいPPO出力先で短い学習（`--smoke`、各512遷移）を3シーンとも先に完了させてください。本学習の入口が同じ出力先の短い学習の評価、設定、モデルを照合します。短い学習ではコマンドの成功と成果物の生成を確認してください。

新規の一括実行では、`reviewed_sha` を最終レビュー済みの完全な SHA に差し替え、自宅PCのリポジトリ直下で以下を実行してください。新規ディレクトリを作って段階ごとに出力先を指定するため、旧設定や過去の試行のチェックポイントを引き継ぎません。`run_root` は実行記録に残してください。

```bash
(
  set -euo pipefail
  reviewed_sha='最終レビュー済みの完全なSHA'
  test "$(git rev-parse --verify HEAD)" = "$reviewed_sha"
  git diff --quiet HEAD --
  git status --short --branch --untracked-files=all

  mkdir -p outputs
  run_root=$(mktemp -d "$PWD/outputs/sac_lag_010207.XXXXXXXX")
  printf '%s\n' "$reviewed_sha" > "$run_root/reviewed_sha.txt"
  printf 'output root: %s\n' "$run_root"
  ppo_root="$run_root/ppo"
  python_bin=.venv/bin/python

  "$python_bin" -B -m experiments.scs_transfer.policy_a_stages \
    --static-study --recipe round13-D-5s-p002 --static-map S \
    --participant-collision-penalty 20 --jobs 1 --output-root "$ppo_root" --smoke

  "$python_bin" -B -m experiments.scs_transfer.run_sac_lag \
    --stage 1 --jobs 2 --output-root "$run_root/stage1"
  "$python_bin" -B -m experiments.scs_transfer.run_sac_lag \
    --stage 2 --jobs 1 --output-root "$run_root/stage2"
  "$python_bin" -B -m experiments.scs_transfer.policy_a_stages \
    --static-study --recipe round13-D-5s-p002 --static-map S \
    --participant-collision-penalty 20 --jobs 1 --output-root "$ppo_root"
)
```

一括実行は既存の計測で約8〜9時間の見積もりです。段階2の短い学習の後半から外挿した500,000遷移の時間は、シーン01が約65分、02が約83分、07が約76分です。同じ計測の最大RSSは1プロセスで約4.60 GiBです。自宅PCの速度と全プロセスのメモリ使用量を確認してください。SAC系列はリプレイだけで計約12 GBを書き出す見積もりです。チェックポイント、ログ、GIFの分も含めて空き容量を確認してください。

## 実行中の確認と再開

最初の `effective_config.json` が出たら、承認済みの設定と照合してください。SAC系列は各実行ディレクトリの直下にあります。PPOは各実行ディレクトリの `training/<scene>/effective_config.json` にあります。設定が違う場合は該当する学習を止め、設定名、期待値、実測値、実行した SHA を返してください。

中断した本学習を再開する場合は、最初に表示した `run_root` を使い、該当するコマンドだけを同じ設定で再実行してください。上の一括スクリプトを先頭から実行すると、新規試行になります。SAC系列は設定と保存済みの台帳を読み、最後の完全なチェックポイントからモデル、オプティマイザー、リプレイ、乗数の状態を復元します。PPOの一括入口は内部で `--resume` を付け、同じ出力先の完全な更新から再開します。各環境は再開時に走行を初期位置から始めるので、中断時に未完了だった走行の軌跡は引き継ぎません。再開先に異なる設定の記録や不完全なファイルがある場合は、ログと保存ファイルの整合性を確認してください。

## 検収の証拠

各最終モデルを学習と同じシーンで決定論的に1回評価してください。`evaluation.json` で `acceptance_passed`、`passed_all_participants`、`goal_reached`、`success` がすべて `true`、`ever_contact` と `out_of_road` がともに `false` の走行を合格とします。ゴール到着後の車線は問いません。走行全体の `ever_contact` を確認してください。段階2では、衝突後も走行を続けてゴールに着く場合があります。

- 01は `participants` の停止車に通過ステップがあることと、`arrival_lane_index` を確認してください。
- 02は歩行者の通過ステップ、通過車線、`minimum_clearance_m` を確認してください。最小外形間隔の目標は0.50 m以上です。
- 07は停止車2台それぞれの通過ステップを確認してください。開始車線に戻った場合は `return_to_start_lane` の復帰位置を記録してください。

12本の実績を、シーン・学習器・段階別に報告してください。実行した SHA、各本の学習遷移数、所要時間、合否、終了理由、接触の有無、最小外形間隔、ゴール到着の有無を残してください。結果が不合格の場合も、その走行の結果と停止・接触・道路外・時間切れなどの終了経緯を残してください。短い学習の結果は本学習の評価と区別してください。

SAC系列の集計は `stage1/full/summary.csv` と `stage2/full/summary.csv` にあります。PPOの集計とGIF一覧は `ppo/full/round13-D-5s-p002/` の `static_evaluations.csv` と `index.html` にあります。各走行の `evaluation.json`、`episode.gif`、`effective_config.json`、最終モデル、および学習中のCSVを保存してください。評価JSONのモデルハッシュとGIFのハッシュを実ファイルに照らし、同じ走行の証拠を開けるように報告してください。
