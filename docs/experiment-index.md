# 実験索引と GitHub Copilot への報告依頼

開始車線への復帰を比べるときは **E002 と E003** を指定する。どちらも未到着だが、E002 は 68 ステップで道路外に出て、E003 はほぼ停止したまま 500 ステップで時間切れになった。各条件の評価は 1 回に限られる。

新しい実験の計画、繰り返しの試行、実行後の記録は [実験の手順](experiment-guide.md) に沿い、末尾の「追加実験・試行」に記す。設定や出力の場所は [プロジェクト構成](project-structure.md) で確認できる。

## Excel 報告書を作る

1. リポジトリのルートを開き、下表の対象に対応する [手元の資料](#手元の資料) があるか確かめる。結果・ログ・モデル・GIF は Git 管理外のため、別の PC や作業ツリーに自動では引き継がれない。
2. Python 3.10 以上、openpyxl 3.1 以上、Pillow を用意する。数式を図にする場合は Matplotlib、印刷ページの確認には LibreOffice と Poppler も使う。
3. 新しい Copilot セッションで [実験管理](../.github/skills/experiment-management/SKILL.md)・[報告書](../.github/skills/experiment-report/SKILL.md)・[日本語の執筆](../.github/skills/writing-technical-japanese/SKILL.md)・[再現用ファイルの選定](../.github/skills/experiment-delivery/SKILL.md) の 4 件を確認する。VS Code ではチャットの `/`、Copilot CLI ではリポジトリ直下で `copilot skill list` を実行したときの `Project skills` を見る。
4. 新しい報告には、`.report-work/` と `reports/` の両方で未使用の案件番号を選ぶ。実験IDや試行IDとは別に付ける。下の例では `003` を使う。使用済みなら作業先と報告先の番号を両方替える。

試作 `001` の作業先は `.report-work/` 直下で、報告用の計画は `.report-work/plan.json` にある。この案件の納品を後日依頼された場合だけ、同じ作業先に `.report-work/delivery.json` を作る。既存の記録や `reports/001_開始車線復帰の比較/報告書.xlsx` は移動・上書きしない。

次の例で参照する `.report-work/002/inputs/` の検証用資料は、「手元の資料」に示す E002 と E003 の原本を、元の相対パスを保ってコピーしたもの。ファイル名だけで判断して別の試行の資料を混ぜない。別の PC では原本との対応と実際の保存先を確かめ、依頼文の参照先を手元の相対パスに替える。

```text
experiment-report で docs/experiment-index.md の E002 と E003 を比較してください。
docs/official_start_lane_return_experiments.md の「採用基準」を比較の目安とし、
.report-work/002/inputs/ 以下の outputs/、models/、logs/ を読み取り専用で参照して、
学習・評価の JSON、モデル、ステップ記録、ログ、GIF を照合してください。
各実験の目的、条件差、結果、考察、根拠と未確認事項を記し、採用した GIF を同梱してください。
学習・評価は実行せず、既存ファイルを変更しないでください。
作業先は .report-work/003/、出力先は reports/003_開始車線復帰の比較/報告書.xlsx です。
```

スキルの作例にある保存先も上の依頼に合わせる。報告書の `plan.json` と、後で再現用ファイルを選ぶときの `delivery.json` は同じ案件の作業先に置く。

GIF を同梱する場合、Copilot は `reports/` を用意してから `build_report.py --bundle` で新しい子フォルダーを作る。Excel からの相対リンクを保つため、`報告書.xlsx` と `assets/` は同じフォルダーに置く。`.report-work/` と `reports/` は Git 管理外とする。

## 対象の 6 実験

ID は索引用で、実行順とは異なる。全件でマップ `C`、シナリオ seed 5、学習・評価の RL seed 0 を使った。各モデルを 311,296 ステップ学習し、決定論的に 1 エピソードずつ評価した。進捗率は `episodes[0].route_completion` を百分率に換算した値。

| ID | 保存名 `<name>` | 目的と実行時の条件差 | 評価結果（ステップ数、進捗率） |
| --- | --- | --- | --- |
| E001 | `official` | 公式サンプル相当の条件で到着を確認する。 | 到着（127、97.66%） |
| E002 | `official_start_lane_return` | 開始車線に戻って到着できるかを調べる。終端ペナルティは 50。 | 道路外、衝突あり（68、43.96%） |
| E003 | `official_start_lane_return_penalty200` | E002 と比べて道路外に出るのを抑えられるかを調べる。開始車線の終端ペナルティと道路外ペナルティをともに 200 に設定。 | 時間切れ（500、3.14%） |
| E004 | `official_lateral_reward` | E001 に `use_lateral_reward = true` を加え、車線中央に寄せる報酬の影響を調べる。 | 到着（127、96.94%） |
| E005 | `official_no_lane_change` | E004 に破線接触時と道路外に出たときの終了条件を明示し、車線変更を制限する。 | 道路外（59、35.09%） |
| E006 | `official_no_lane_change_scaled_reward` | E005 から前進・速度の報酬係数をそれぞれ 0.05、0.005 に変え、早期終了時の利得を抑える。 | 時間切れ（500、3.11%） |

[開始レーン維持実験の記録](official_start_lane_return_experiments.md) の「採用基準」は、到着と車線維持の両立を判定する目安に使える。同資料の baseline は 500 ステップで時間切れとなった試行であり、E002 の評価値とは異なる。E002 は `start_lane_departure = false` だが、走行中の離脱を記録する `ever_departed_target_lane` は `true` だった。

## 手元の資料

`<name>` を表の保存名に置き換える。パスはリポジトリのルートを基準とする。古いログには移行前の絶対パスが残るため、別の PC では手元の相対パスと記録内容を照合する。場所が違う場合は依頼に実際の相対パスを添える。見つからない資料は不足として扱う。

| 確認する内容 | 相対パス |
| --- | --- |
| 学習条件、依存関係の版、モデルのハッシュ | `outputs/<name>/training/training_metadata.json` |
| 評価条件、成否、進捗率、速度、モデルのハッシュ | `outputs/<name>/evaluation/evaluation.json` |
| 各ステップの走行状態と終了理由 | `outputs/<name>/evaluation/evaluation_steps.jsonl` |
| 評価時の走行 GIF | `outputs/<name>/evaluation/episodes/episode_0001_scenario_000005/evaluation.gif` |
| 学習済みモデル | `models/<name>.zip` |
| 学習ログ、評価ログ | `logs/<name>_train.log`（E001 は `logs/full_train.log`）、`logs/evaluate_<name>.log` |

同じ `name` で学習・評価をやり直すと、以前の結果を上書きする。報告のために再実行しない。モデルの SHA-256 は学習時の `artifacts.model_sha256`、評価時の `model.sha256`、手元の ZIP で照合する。

## 実行時の設定を確かめる

6 件とも学習・評価の `config_source.sha256` は一致したが、索引作成時の `configs/<name>.toml`（`c022b12e517e`）とは一致しなかった。表に一致した設定の参照先を示す。実行時のコード全体の版は未確認。

| ID | 設定の SHA-256（先頭 12 桁） | 一致した TOML の参照先 |
| --- | --- | --- |
| E001 | `385bfe6cf30c` | `837c43756d56:configs/official.toml` |
| E002 | `db4802cdf4ac` | E003 の設定から再構成（下記）。 |
| E003 | `f2d0db5a59aa` | `e9f040a93083:configs/official_start_lane_return.toml` |
| E004 | `00063626ff9d` | `996ac382be8b:configs/official_lateral_reward.toml` |
| E005 | `07ba5cbc9b12` | `996ac382be8b:configs/official_no_lane_change.toml` |
| E006 | `ac9e3e37d97e` | `996ac382be8b:configs/official_no_lane_change_scaled_reward.toml` |

E002 と E003 は当時、同じパスの `configs/official_start_lane_return.toml` を別の内容で使った。E003 はモデル名を別途指定したため、保存名と当時の `profile` が異なる。索引作成時の同名 TOML では両ペナルティが 200 なので、E002 に転用しない。

**E002 の設定の復元**　手元の Git 履歴の `configs/` には当時のファイルが見つからなかった。次の例では、文字コードと改行を保つために `git show` の出力をバイト列で受け取り、メモリ上だけで設定を復元する。学習・評価記録の `config_source.sha256` と全 64 桁が一致し、`True` を確認した。道路外ペナルティの実効値はこの設定だけでは分からない。

```python
import hashlib
import subprocess

data = subprocess.check_output(["git", "show", "e9f040a93083:configs/official_start_lane_return.toml"])
data = data.replace(b"out_of_road_penalty = 200.0\n", b"")
data = data.replace(b"start_lane_terminal_penalty = 200.0", b"start_lane_terminal_penalty = 50.0")
print(hashlib.sha256(data).hexdigest() == "db4802cdf4ac962d947a3cb064b8c17811768eb7b823d0ffe83c3e938e588f51")
```

## 追加実験・試行

`experiment-management` で 1 試行につき 1 行を使う。新しい実験には未使用の実験IDを付ける。同じ実験の繰り返しは試行IDと保存名を変え、元の実績を残す。計画中は予定と未確定事項を明記し、実行後は該当行に実績と根拠の相対パスを追記する。詳細が必要なら表の下に実験IDと試行IDを添えて補足する。

| 実験ID | 試行ID | 状態 | 保存名 | 目的・比較対象・変更点 | 判定基準 | 設定・版・seed | 結果・根拠 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E007 | T01 | 学習・評価完了 | `X-R` | 第13回。先読み向き報酬を使って交差点 X を右折する。 | 交差点の通過、指定車線からの離脱、ゴール到達を確認する。 | 地図 seed 0、PPO seed 0 | 進入前に時間切れ。初期位置から最大 2.7 cm。モデルの SHA-256 先頭 12 桁は `1384ee515e0c`。 |
| E007 | T02 | 学習・評価完了 | `X-L` | T01 と同じ学習条件で交差点 X を左折する。 | T01 と同じ | 地図 seed 5、PPO seed 0 | 進入前に時間切れ。初期位置から最大 6.4 cm。モデルの SHA-256 先頭 12 桁は `7da5056997d4`。 |

### E007　交差点 X の右折・左折（2026年12月22日）

**学習条件**　`a3cf938` を基に [第13回の起動処理](../experiments/scs_transfer/run_round13.py) に `--photo15-h1000` を追加して実行した。横加速度ペナルティを有効にし、1 エピソードの上限を 1,000 ステップとした。初速は 0 km/h、交通量は 0。固定経路点は 15 点。位置と向きはともに 1〜5 秒先の 5 点で予測した。速度報酬は `roach_asymmetric`、速度超過の追加係数は 0.5。

**学習量**　方向ごとに PPO を CUDA で初めから学習した。各方向で 600,000 遷移を要求し、4 環境 × 4,096 ステップのロールアウトを 37 回完了した。実績は各 606,208 遷移。

**[最終モデルの評価](experiment_dashboard.html#round13)**　学習時と同じ地図で、決定論的に 1 回ずつ評価した。両方向とも全 1,000 ステップでアクセル入力が 0、ブレーキ入力が正だった。指定車線からの離脱はなく、交差点に進入できずに 100 秒で時間切れになった。交差点の通過、ゴール到達はともに 2 走行中 0 件。各モデルの SHA-256 は学習・評価の記録と保存したモデルで一致した。

**再現用の指定**　`python -m experiments.scs_transfer.run_round13` に `--seed 0 --photo15-h1000 --heading-mode predicted --heading-weight 0.05 --phase all` を渡す。T01 は `--direction X-R`、T02 は `--direction X-L` を加え、`--output-root` で新しい保存先を指定する。
