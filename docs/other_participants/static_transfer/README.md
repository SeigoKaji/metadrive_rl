# 静止参加者の回避実験を移植する

**著者版LPPOの8シーン実験には、[新しい移植手順](../lppo_eight/README.md)と[新しい依頼文](../lppo_eight/lppo_copilot_prompt.txt)を使う。** このディレクトリのLPPO資料は直線3シーンの旧実験を記録したもの。学習器、群の意味、評価と録画の方法が異なる。8シーン実験には以下の手順と `reference/` を使わない。

## 旧LPPOとCurricuVLMの資料

CurricuVLMの移植では、このディレクトリを `docs/other_participants/static_transfer/` に置き、参照先の階層を保つ。GitHub Copilot で **GPT-6 Luna** を選び、[CurricuVLMの依頼文](curricuvlm_luna_prompt.md)を全文渡す。

| 依頼文 | 手法と学習条件 | 復元対象の一覧 |
|---|---|---|
| [旧LPPOの単独学習と合同学習](lppo_joint_luna_prompt.md) | 単独9本と合同6本をCPUでステップ0から学習する。計2,100万ステップ。Aでは今回の01単独学習の3本を再評価する | [44本](lppo_joint.sha256) |
| [CurricuVLM](curricuvlm_luna_prompt.md) | 失敗した走行を画像で分析し、TD3の学習中だけ配置を変える。1本10万ステップ、GPUと推論用の別のPythonを使用 | [39本](curricuvlm.sha256)と[別途入手するQwenの12ファイル](qwen2vl.sha256) |

各一覧には、手法ごとに必要な共通ファイルも含めた。両手法で共通の32本は `reference/` に1部ずつ置いた。移植する手法の一覧に沿って復元する。移植に必要な依頼文、参考ソース、テスト、照合用の一覧はこのディレクトリだけで渡せる。移植元の実験出力は不要である。両手法とも依存ライブラリとMetaDriveのアセットは別に用意する。CurricuVLMでは、これに加えてQwenの重みと設定など12ファイルを推論前に用意し、SHA-256を照合する。

## LPPOの単独学習と合同学習を移植する

[15本の学習と評価の手順書](lppo_joint_luna_prompt.md)と[44本の一覧](lppo_joint.sha256)、一覧にある参考ソースとテストを使う。既存の実験コードや学習済みモデルがなくても始められる。単独学習の38本に、[シーンの切替](reference/experiments/scs_transfer/lppo_joint_env.py.txt)、[合同学習の入口](reference/experiments/scs_transfer/run_lppo_joint.py.txt)、[3シーンの評価とGIFの記録](reference/experiments/scs_transfer/lppo_joint_evaluate.py.txt)と対応するテストを加えた。復元後に実行するテストは計46件である。

学習シードは各条件で0・1・2を使う。各学習はCPUの1スレッド、1環境で実行する。

1. 01・02・07をそれぞれ単独学習する。1本100万ステップで9本を並列実行し、学習したシーンで評価する。
2. 対照条件Aでは、今回の01単独学習の全保存モデルを `import-a` で取り込み、追加学習せず01・02・07で評価する。
3. BとCはどちらも01・02・07を合同学習し、3シーンで評価する。1シードあたりの総学習量はBが100万、Cが300万ステップである。各3本、計6本を並列実行する。

2万ステップごとの評価を、単独450走行とA～Cの2,250走行の別表にまとめる。Aの01は単独学習の01の150走行と重複する。A～Cでは、同じモデルが3シーンすべてに合格したかを、途中741モデルと最終9モデルに分けて調べる。

**移植先のA・B・Cは、元の実験記録のA・C・Dにそれぞれ対応する。** 元のB（01・07の合同学習）は移植対象から外した。条件名と学習量の取り違えを避けるため、合同学習と評価にはこの配布資料の `reference/` から復元したコマンドを使い、元の実験用コマンドと混用しない。

## LPPOの単独学習の参考ソース

移植元では9本を独立に学習した。最終評価で合格したのは、停止車1台の01で学習シード2、歩行者1人の02で学習シード0・1・2の計4本だった。停止車2台の07では合格しなかった。これらは移植後に条件と結果を比較するための実測値である。LPPOの移植には学習済みの重みや走行映像を必要としない。

[単独学習の手順書](lppo_luna_prompt.md)と[38本の一覧](lppo.sha256)は単独学習の参考資料である。15本の学習手順にはこの9本も含むため、重ねて実行する必要はない。`reference/` 以下では元の階層を保ち、Pythonやpytestが自動で読み込まないように末尾に `.txt` を付けた。依存ライブラリ、MetaDriveのアセット、学習済みの重みは含まない。

| 役割 | 最初に読むファイルと確認点 |
|---|---|
| 学習器 | [lppo.py](reference/experiments/scs_transfer/lppo.py.txt) の2系統の報酬、方策更新、観測の正規化、保存・復元 |
| 専用環境 | [lppo_env.py](reference/experiments/scs_transfer/lppo_env.py.txt) の296次元の観測、報酬式、終了条件 |
| 学習と評価の入口 | [run_lppo.py](reference/experiments/scs_transfer/run_lppo.py.txt) の新規初期化、評価の別プロセス、保存物の照合 |
| 地図と参加者 | [sr_crpo_env.py](reference/experiments/scs_transfer/sr_crpo_env.py.txt) の `_StaticSafeEnv`、[lead_vehicle_env.py](reference/lead_vehicle_env.py.txt) の停止車、[static_pedestrian.py](reference/experiments/scs_transfer/static_pedestrian.py.txt) の歩行者 |
| シーンと乱数 | [run_sr_crpo.py](reference/experiments/scs_transfer/run_sr_crpo.py.txt) の `SCENES` と `EVALUATION_SEED`。LPPOはこの2定数を参照する。 |
| 計測と判定 | [environment.py](reference/experiments/scs_transfer/environment.py.txt) の `_ExperimentEnv`、[geometry.py](reference/experiments/scs_transfer/geometry.py.txt) の経路、[policy_a_evaluate.py](reference/experiments/scs_transfer/policy_a_evaluate.py.txt) の通過・接触・到着判定 |
| 記録 | [policy_a_visuals.py](reference/experiments/scs_transfer/policy_a_visuals.py.txt) の描画、[evaluate.py](reference/experiments/scs_transfer/evaluate.py.txt) の `EpisodeFrames`、[visuals.pyの抜粋](reference/input_attribution/visuals.py.txt) のGIF生成、[evaluation_results.py](reference/evaluation_results.py.txt) のJSON保存 |
| 検査 | [学習器](reference/tests/test_lppo.py.txt)、[配置・報酬・通過](reference/tests/test_lppo_env.py.txt)、[開始時の状態・保存・評価](reference/tests/test_run_lppo.py.txt) |

共通モジュールを読み込むため、設定、経路計算、計測、描画に必要な補助コードも同梱した。単独学習の入口は `experiments.scs_transfer.run_lppo` である。`train.py` や `evaluate.py` の別の学習・評価コマンドは使わない。共通モジュールにある他の学習器、任意の経路計画、追加の報酬を使うためのファイルは揃えていない。

### 単独学習用の38本の収録範囲と版の確認

移植元は `188ada650f0afe68a5f16db11e2dbbc765055c45`。37本はこの版のファイル全体とバイト単位で一致する。残る1本の `input_attribution/visuals.py.txt` は同じ版の1〜413行をそのまま収録した。LPPOのGIF生成では `render_rollout_gif` を追加の文字描画なしで使う。別のグラフや追加の文字描画に使う後半は省いた。

学習時の `effective_config.json` に記録された11本のSHA-256を、3シーンと学習シード0・1・2の全9通りで照合した。学習時にハッシュを記録していない共通コードとテストは上記の版と照合した。同梱した38本を別ディレクトリに復元し、学習・評価・GIF生成のモジュールを読み込めることを確認した。復元した構成でテスト19件が全て合格した。移植先でのテストと走行は依頼文の手順で確認する。

単独学習と合同学習の配布ファイルは、このディレクトリで `sha256sum -c lppo_joint.sha256` を実行して照合する。一覧のハッシュは配布したバイト列から計算した。改行の変換でも値は変わるため、差があれば復元前に内容を調べる。

## CurricuVLMの参考ソース

学習中に失敗した走行の画像を、別プロセスの視覚言語モデル（VLM）が分析する。静止参加者の配置を次の走行で変えるときに、この分析を使う。評価では参加者の配置を固定し、VLMを呼び出さない。

移植元の実験記録では、最終9本のうち02の学習シード1だけが合格した。歩行者との最小間隔は約0.360 mで、目標の0.50 mに届かなかった。途中36件の合格はなかった。02の学習シード1の初回分析では歩行者を車両と説明したため、VLMの説明と実際の参加者の種類を分けて確認する。

| 役割 | 最初に読むファイルと確認点 |
|---|---|
| 学習と評価の入口 | [run_static_td3.py](reference/experiments/scs_transfer/run_static_td3.py.txt) のTD3の設定、初期状態、学習の継続、別プロセスでの固定評価 |
| 学習環境 | [static_td3.py](reference/experiments/scs_transfer/static_td3.py.txt) の座標系と実際の配置、探索ノイズ、走行記録、更新回数 |
| 画像と配置の生成 | [curricuvlm.py](reference/experiments/scs_transfer/curricuvlm.py.txt) の対象走行の選別、分析時期、候補の抽選と採点 |
| 推論 | [curricuvlm_server.py](reference/experiments/scs_transfer/curricuvlm_server.py.txt) の質問文、Qwenの読込、8方向の判定、要求と応答の照合 |
| 固定評価 | [sr_crpo_env.py](reference/experiments/scs_transfer/sr_crpo_env.py.txt) の環境と [policy_a_evaluate.py](reference/experiments/scs_transfer/policy_a_evaluate.py.txt) の計測・合否判定 |
| 検査 | [test_curricuvlm.py](reference/tests/test_curricuvlm.py.txt) と [test_static_td3.py](reference/tests/test_static_td3.py.txt)。共通の学習入口が手法ごとに正しい引数を渡すか調べるテストで [scene_streamer.py](reference/experiments/scs_transfer/scene_streamer.py.txt) も読み込む。この検査にSceneStreamerの重みは不要。 |

### CurricuVLMの収録範囲と版の確認

移植元は `47819dfe57855da418f8f04630efab8cc773ef00`。38本はこの版のファイル全体と一致し、残る1本はLPPOと共通の `input_attribution/visuals.py` の1〜413行である。3シーンと学習シード0・1・2の全9通りで、実行時設定に記録した12本のSHA-256を照合した。

このディレクトリで `sha256sum -c curricuvlm.sha256` を実行すると、配布した39本を照合できる。この39本だけを別ディレクトリに復元し、学習・推論の両コマンドの引数とテスト53件の合格を確認した。テストではVLMの応答を模擬する。実際のモデルの読込と推論は[依頼文の手順](curricuvlm_luna_prompt.md)で別に検査する。

Qwenの重みや設定は含めていない。[照合用の一覧](qwen2vl.sha256)には、移植元のオフライン推論に使った12ファイルのSHA-256を収録した。使用した版と入手手順は依頼文に示す。
