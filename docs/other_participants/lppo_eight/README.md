# 会社PCで著者版LPPOの8シーン実験を実装する

会社PCにある **`evaluate.py` で推論と録画を行い、指定された既存HTMLを `tools/generate_experiment_results_html.py` で更新する**。この実験のために別の評価ループ、録画処理、HTML生成器を作らない。

1. 配布用ZIPをプロジェクトの外の空のフォルダーに展開する。**汎用版は実装と軽量検証まで、A群本学習版は検証後にA群6本を実行する。** [同梱の依頼文](lppo_copilot_prompt.txt)の冒頭で範囲を確認し、GitHub Copilot の **GPT-6 Luna** に全文貼り付ける。
2. **貼り付けた本文**に `lppo_eight` の展開先と、更新したい既存HTMLのパスを記入する。対応するリストtxtの欄は省略できる。展開したファイルは照合用にそのまま残す。
3. 本学習は依頼された範囲だけで行う。本番の評価結果ができたら、会社PCの運用に従ってリストtxtを追加または追記し、指定HTMLを更新する。

## 移植前に確認すること

展開した `lppo_eight/` で `sha256sum -c SHA256SUMS` を実行する。利用できない場合は Python の `hashlib.sha256` で各ファイルのバイト列を照合する。欠落や不一致があれば、そのファイルを使わない。`SHA256SUMS` は配布資料の照合専用で、HTML生成用のリストとは用途が違う。

会社PCのプロジェクトで変更中のファイル、既存の推論コマンド、録画と結果の保存形式を確認する。HTML更新の準備として `python tools/generate_experiment_results_html.py --help`、ツール本体、過去の実行例、対象のHTMLと入力リストも照合する。**この生成ツールは移植元にない。** 会社PCの実際の書式と引数に従う。

### 参考ソースの使い方

`reference/` は移植元のパスを保ったテキスト資料である。旧実験の `static_transfer/` は使わない。配布物にモデル、著者版ライブラリ、MetaDriveのアセット、録画、HTMLは含まない。**導入済みの場合も `run_lppo_author.py` と `tests/test_lppo_author.py` を今回の版と照合する。** 自動評価・合否・録画・設定の対象がすべて学習群に一致するよう更新する。

| 配布物 | 会社PCに取り込む範囲 |
|---|---|
| `experiments/scs_transfer/lppo_scenes.py.txt` | 固定8シーン、観測と報酬、学習中の切り替え |
| `lppo_author.py.txt`、`run_lppo_author.py.txt`、`lppo_metrics.py.txt`（同じ階層） | 著者版の照合と読込、学習・保存と標準評価の呼び出し、走行の計測 |
| `lead_vehicle_env.py.txt`、`experiments/scs_transfer/` のその他の `.py.txt` | 停止車、静止歩行者、経路、通過と接触の判定。`geometry.py.txt` は経路計測部分の抜粋 |
| `evaluate.py.patch.txt`、`evaluation_results.py.patch.txt`、`evaluation_visualization.py.patch.txt` | 既存の評価ループにLPPOの読込、連続操作と計測を接続する差分例 |
| `tests/*.py.txt` | 移植先の入出力に合わせて使うテスト |

新規モジュールには `.py.txt` の末尾の `.txt` を外した名前を使う。同名ファイルがあれば比較して不足分だけを加える。差分の基準は移植元の `8932ec0e4b5c677b2adce3c3af5c5ad7246c398b`。会社PCの `evaluate.py` とその補助モジュールは上書きせず、実際の呼び出し先に合わせて統合する。`train.py`、`project_paths.py`、`start_lane_env.py`、`lookahead_learning/` などの共通機能は会社PCの既存版を確認して利用する。

### 著者版LPPOを分離する

既存のStable-Baselines3（SB3）と環境を残す。LPPO専用のPython環境に会社PCのMetaDrive、アセットと必要な依存を用意する。プロジェクトの外で[著者の公開リポジトリ](https://github.com/maymac00/mo-stable-baselines3/tree/b71bbdfacf9cb4f26a41cf6a1761913d68b06c58)を次の版に固定する。

```text
git clone https://github.com/maymac00/mo-stable-baselines3.git mo-sb3-lppo
git -C mo-sb3-lppo checkout --detach b71bbdfacf9cb4f26a41cf6a1761913d68b06c58
git -C mo-sb3-lppo rev-parse HEAD
```

著者版の `setup.py` は `gymnasium>=0.29.1,<1.1.0` を指定している。専用環境では、移植元の著者版テストに通った `gymnasium==1.0.0` を候補にする。移植元の通常環境の `gymnasium==1.3.0` は指定範囲外なので、通常環境の固定版を一括で適用せず、会社PCの専用環境でも依存関係と実際の動作を確かめる。

著者版と通常版は同じ `stable_baselines3` という名前で読み込まれる。LPPO用のプロセスと評価用の子プロセスに限り、`PYTHONPATH` の先頭に `mo-sb3-lppo` の絶対パスを置く。常用環境の設定は変更しない。

以降のコマンドは会社PCのプロジェクトルートで実行する。`check_source()` が著者版のソースとバージョンを照合する。出力が意図した場所か確認する。

```text
python -c "from experiments.scs_transfer.lppo_author import check_source; print(check_source())"
python -m experiments.scs_transfer.run_lppo_author --help
python evaluate.py --lppo-scene 01 --help
```

## 軽量検証

出力には未使用のパスを選ぶ。`--smoke` は8ステップ分の収集と更新を2回だけ行い、各回の更新後にその群の学習シーンだけを評価する。次の例ではA群で動作を確認し、最後に01で既存の録画経路を検査する。

```text
python -m pytest -q tests/test_lppo_scenes.py tests/test_lppo_author.py tests/test_evaluate_lppo.py
python -m experiments.scs_transfer.run_lppo_author --group A --seed 0 --smoke --no-record-gif --output-root outputs/lppo_group_check
python evaluate.py --lppo-scene 01 --model outputs/lppo_group_check/A/smoke/seed0/final.zip --lppo-output-dir outputs/lppo_group_check/record_01 --deterministic --record-gif
```

- `--lppo-output-dir` のディレクトリは事前に作成しない。評価ごとに新しいパスを使う。
- 著者版を使うテストがスキップされていないことを確認する。`A/smoke/seed0/effective_config.json` の `training_scenes` と `evaluation.scenes` の各一覧、`scene_specs` のキーがいずれも `01`・`02`・`07` の3種類だけか確かめる。
- `checkpoints/00000008/` と `checkpoints/00000016/` の各時点に、上記3シーンの `evaluation.json` が各1件だけあることを確認する。各ファイルでシーンID、評価成功、決定論的な操作を確かめ、`model.sha256` をその時点の `model.zip` のSHA-256と照合する。余分なシーンや欠落があれば本学習前に修正する。走行の不合格だけで本学習を止めない。
- 録画ありの確認では、`evaluation.json` の評価と録画の成否を別々に見る。標準の `evaluation_steps.jsonl` と `evaluate.log` があり、結果に記載された `evaluation.gif` が再生できることを確かめる。録画失敗時は既存のログから原因を調べる。代わりのGIFは生成しない。
- 通常環境でも従来のPPOの評価テストを実行する。`--smoke` と録画確認の結果は本番のリストに登録しない。

## 本学習と評価

各群の**全シーンを合わせた**学習量を、1シードあたり100万ステップ、次に1,000万ステップとする。全体計画は各段階4群×学習シード0・1・2の12本、計24本である。A群だけの依頼では各段階3本、計6本を実行する。すべてステップ0から個別に初期化し、100万のモデルを1,000万の初期値に使わない。各走行の開始時に、群内で累積ステップ数が最少のシーンを選ぶ。

| 群 | 学習・自動評価・最終録画の対象 | 地図と地図シード |
|---|---|---|
| A | `01` 停止車1台、`02` 静止歩行者1人、`07` 交互に止まる2台 | 直線 `S`、0 |
| B | `C-1`、`C-5`、`C-10` | 単一カーブ `C`、1・5・10 |
| C | `X-R` 右折、`X-L` 左折 | 交差点 `X`、0・5 |
| D | A・B・Cの全8シーン | 上記と同じ |

直線は2車線、カーブと交差点は3車線で、開始車線の番号は `X-R` が2、ほかは0である。`07` の停止車は1台目が自車線の30 m先、2台目が隣車線の80 m先にある。全シーンで初速0 km/h、1走行の上限は1,100ステップ。観測は周囲240、道路端40、自車6、経路10の計296次元。操作は操舵・加減速の連続2値。報酬は安全、走行の順で著者版LPPOに渡す。

### 著者の公開版と今回の設定

著者の公開版が[LPPO論文](https://iiia.csic.es/media/filer_public/b0/e5/b0e53ef5-91b2-4822-8589-8fa48a836886/modem_2025_paper_10.pdf)のMetaDrive実験に使われたコードと同一かは未確認である。旧実験の学習器から変わる点は次の3つである。

- 安全と走行のアドバンテージを重み付きで合成し、正規化してからPPOのクリップを適用する。
- 価値関数は共通の中間層から安全と走行の2値を出力する。
- 乗数の更新には、各収集後の第1周で求めた平均安全損失を1件ずつ記録する。25回目の収集後から、直近最大50件の履歴を前半と後半に分けて平均を比較する。

本実験では1環境で2,000ステップずつ収集し、125件ずつ10周学習する。収集1回につき方策と価値関数をそれぞれ160回更新する。学習率は方策0.0003、価値0.001で固定する。安全と走行の初期係数4・1は論文の図3から読み取った仮定である。許容幅は各学習の総量に合わせて0.005から0まで直線的に下げる。乗数の更新率0.001は正規化前の安全損失による急変を抑えるための暫定値である。

### 実行と件数の確認

次は本学習の指示があった場合の1本分の例である。`--steps` と `--smoke` は併用しない。

```text
python -m experiments.scs_transfer.run_lppo_author --group A --seed 0 --steps 1000000 --output-root outputs/lppo_group_runs --record-gif
```

**2万ステップごとに、更新後の同一モデルをその群の学習シーンだけで1回ずつ評価する。** A・Bは各3件、Cは2件、Dは8件となる。学習スクリプトは別プロセスでルートの `evaluate.py` の `main()` を呼び、評価シード0、CPU、決定論的な操作で推論する。途中は録画を省き、最終時点だけ群内の全シーンで標準録画を使う。

| 1本の学習量 | 収集回数 | 方策・価値関数それぞれの更新回数 | 1本の評価時点数（最終を含む） | A群3本の評価走行数 | 全4群12本の評価走行数 |
|---|---:|---:|---:|---:|---:|
| 100万 | 500 | 500 × 160 ＝ 80,000 | 50 | 450 | 2,400 |
| 1,000万 | 5,000 | 5,000 × 160 ＝ 800,000 | 500 | 4,500 | 24,000 |

**A群だけなら各PCで6本・3,300万ステップ、1,650評価時点、4,950走行（最終録画18件を含む）**となる。全4群なら24本で6,600評価時点、26,400走行（最終録画96件を含む）となる。PCごとに集計し、動作確認と再録画は除く。

各学習の保存先は `<出力先>/<群>/<学習量>/seed<学習シード>/` である。

- **モデルと評価**　`checkpoints/<8桁のステップ数>/` の `model.zip` と、同じ場所にある群内各シーンの `<シーンID>/evaluation.json` を対応付ける。最終モデルは各学習の直下の `final.zip` である。
- **走行の合否**　`evaluation.json` の `episodes[0].acceptance_passed` を使う。接触・道路外逸脱がなく1,100ステップ以内に到着し、静止参加者がいる場合は全員を通過すれば合格となる。`evaluation_status` の `success` は評価処理の成功を示す。`episodes[0].termination_reason` は到着と逸脱が同時でも `success` になり得る。どちらもLPPOの合格判定には使わない。
- **集計**　同じ保存モデルが群内の全シーンに合格した場合を同時合格とする。`history.jsonl` の各評価時点の `all_passed` を途中と最終に分け、最終値を `training_summary.json` の `final_passed` と照合する。500ステップ以内の到着、指定車線での到着、カーブや交差点の出口通過は該当するシーンで別に集計する。
- **録画の成否**　`training_summary.json` の学習完了状態とは別に、`last_evaluation.gif_status` と `gif_retry_scenes` を確認する。録画だけが失敗した場合は原因を調べ、対象シーンのみ同じ最終モデルと新規の出力先を指定して `evaluate.py --record-gif` で再評価する。元のモデルのSHA-256と走行結果を照合し、再評価を別の本番走行として二重計上しない。

## 本番のリストtxtに結果を追加し、指定HTMLを更新する

1. ユーザー指定の既存HTMLと、会社PCでそのHTMLを生成したコマンドを照合する。実行例・ツール本体・既存項目とHTMLの対応から、入力するリストtxtをすべて特定する。指定されたtxtも対応を確認する。**HTMLが未指定、対応や運用が不明、必要なファイルやツールがない場合は更新だけを保留**し、必要な情報を報告する。新しいまとめページを作らない。
2. 既存の入力リストとHTMLを退避し、更新前の内容とリンク先を記録する。全リストと今回の結果を照合し、本番の未登録分だけを追加する。走行が不合格でも評価処理が完了した結果は残す。既存の行・順序・コメント・文字コード・改行・相対パスの基準を保ち、会社PCで確認した方式に従う。
   - **実験ごとにリストtxtを追加する場合**　従来の命名規則と書式で今回の実験用の新しいtxtを用意する。既存のリスト群は変更せず、新しいtxtと合わせて入力する。
   - **単一のリストtxtに追記する場合**　対応するtxtの作業用コピーの末尾に追記し、そのコピーを入力する。
3. 会社PCで確認した引数を使い、**`tools/generate_experiment_results_html.py` だけ**で仮出力を作る。実ファイルと同じ相対パスが解決できる場所で試す。既存の全項目・リンク、新規結果と標準録画のリンクを確認し、ブラウザーで代表例を再生する。HTMLにLPPOの合否を表示する場合は、表示と `episodes[0].acceptance_passed` が一致することを確認する。再実行時の追加件数が0件になることも確かめる。HTMLを直接編集しない。
4. 元のファイルに並行変更がないことを確認する。検証したtxtを新規追加するか、追記したtxtで元のリストを差し替え、指定HTMLを元のパスで更新する。指定HTMLを開き直し、既存の結果と追加した結果を確認する。途中で失敗した場合は自分の変更を戻し、元のファイルを保つ。別の描画処理やHTML生成で補わない。

報告には、実行したコマンド、著者版の照合結果、テスト・評価・録画の成否、出力先、追加または追記したtxtと更新したHTMLのパス、追加前後の件数と重複で除外した件数を記す。実装・検証のみの場合や保留した工程は、実施済みの作業と分けて示す。
