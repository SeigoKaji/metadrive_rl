# 直線2車線で静止車と歩行者を避ける実験

**3手法で独立に学習した27本のうち、最終評価で合格したのは5本だった。** 停止車1台の01でLPPOが1本、歩行者1人の02でLPPOが3本、CurricuVLM＋TD3が1本合格した。停止車2台の07は合格がなかった。LPPOのシード0は2台を無接触で通過した後、道路外に出た。

02で合格した4本のうち、歩行者との最小間隔を目標の0.50 m以上に保ったのはLPPOの3本だった。CurricuVLM＋TD3のシード1は約0.360 mだった。

| 手法 | 1本の学習量 | 01 最終合格 | 02 最終合格 | 07 最終合格 | 最終合格の合計 | 途中合格 |
|---|---:|---:|---:|---:|---:|---:|
| [LPPO](#lppo) | 100万ステップ | 1/3 | 3/3 | 0/3 | 4/9 | 154/441 |
| [CurricuVLM＋TD3](#curricuvlm) | 10万ステップ | 0/3 | 1/3 | 0/3 | 1/9 | 0/36 |
| [SceneStreamer＋TD3](#scenestreamer) | 20万ステップ | 0/3 | 0/3 | 0/3 | 0/9 | 0/81 |
| 合計 | | 1/9 | 4/9 | 0/9 | **5/27** | **154/558** |

最終評価では各シーンの学習シード0・1・2を1本ずつ数えた。途中評価は同じ学習過程を2万ステップごとに測った延べ件数である。途中で合格した154件は全てLPPOの4本に属し、この4本は最終評価でも合格した。途中だけで合格したモデルは0本だった。最終と途中を合わせた585件のうち、合格した159件は全て1,000走行ステップ以内に到着した。

[実験ダッシュボード](experiment_dashboard.html#run=lppo/01/2/1000000/f)は、今回の最終27件とLPPOの初回合格4件を含む表示用GIF全98本をHTML単体で再生できる。表示用GIFは縮小・減色し、元の全フレームと表示間隔を保った。相対リンクから元のGIF、評価JSON、学習済みモデルを開くには、`docs/` と同じ階層に元の実験出力 `outputs/` が必要になる。

[移植依頼文と参考ソース](static_transfer/README.md)は最終合格があった2手法を対象とし、`static_transfer/` だけで渡せる。依存ライブラリ、MetaDriveのアセット、CurricuVLMの推論に使うQwenの重みと設定は別に用意する。

## 評価条件と合格の判定

地図は直線 `S`、同方向2車線で車線幅は3.5 m。地図シードと評価シードを0に固定し、自車は車線0から初速0 km/hで発進する。一般交通は発生させない。

| シーン | 評価時の参加者の固定配置 |
|---|---|
| 01 | 自車線の30 m先に停止車1台 |
| 02 | 30 m先で、自車線の中央から路肩側へ1.4 mずらした位置に静止歩行者1人 |
| 07 | 自車線の30 m先と隣車線の80 m先に停止車が各1台 |

自車の後端が道路に沿って相手の前端に達した時点を通過とする。合格には、全員を通過し、接触も道路外への逸脱もなくゴールに到着することと、環境の成功判定が必要である。到着車線は問わない。02で歩行者との最小間隔を0.50 m以上に保つことは、合否とは別の目標とした。

学習開始からの累計操作回数を**学習ステップ**、評価走行の開始から数えた操作回数を**走行ステップ**と呼ぶ。1走行ステップは0.1秒である。最小間隔は、開始時と0.02秒ごとの物理計算後に測った、自車と各参加者の外形間の平面距離の最小値である。

## 走行の終了理由と接触

終了理由は1走行につき1件とし、走行中の接触の有無は別に数えた。今回のゴール到着は全て合格条件を満たした。

| 手法 | 評価 | 件数 | ゴール到着 | 時間切れ | 道路外への逸脱 | 接触で終了 | 走行中に接触あり |
|---|---|---:|---:|---:|---:|---:|---:|
| LPPO | 最終 | 9 | 4 | 4 | 1 | 0 | 0 |
| CurricuVLM＋TD3 | 最終 | 9 | 1 | 6 | 2 | 0 | 0 |
| SceneStreamer＋TD3 | 最終 | 9 | 0 | 8 | 1 | 0 | 0 |
| **3手法の合計** | **最終** | **27** | **5** | **18** | **4** | **0** | **0** |
| LPPO | 途中 | 441 | 154 | 156 | 21 | 110 | 110 |
| CurricuVLM＋TD3 | 途中 | 36 | 0 | 33 | 3 | 0 | 0 |
| SceneStreamer＋TD3 | 途中 | 81 | 0 | 77 | 4 | 0 | 3 |
| **3手法の合計** | **途中** | **558** | **154** | **266** | **28** | **110** | **113** |

LPPOが接触で終了した110件の内訳は停止車106件、歩行者4件だった。TD3の両手法では車両に接触しても走行を続ける。SceneStreamerで接触した3件は、終了理由では時間切れ1件、逸脱2件に含まれる。

## 学習量を決めた理由と比較の範囲

1本の運転方策を1シーンに限定して学習した。LPPOは前回のSR-CRPOの長期条件に合わせて100万ステップを上限とし、2,000ステップ分の経験を500回収集した。[原著のLPPO](https://iiia.csic.es/media/filer_public/b0/e5/b0e53ef5-91b2-4822-8589-8fa48a836886/modem_2025_paper_10.pdf#page=4)の4,500万ステップに対して1/45である。

TD3の両手法は、原著ではWaymo Open Motion Dataset（WOMD）の多数のシーンを使う。[CurricuVLM](https://arxiv.org/html/2502.15119v1#S5.T2)は400シーンで100万ステップ、[SceneStreamer](https://openreview.net/pdf?id=IWt4ERrdYp#page=9)は500シーンで200万ステップだった。今回は各1シーンに絞った初回比較のため、原著同士の学習量の比率を1対2に保ち、各予算を原著の1/10に当たる10万・20万ステップとした。いずれも今回の比較のために設定した予算であり、最適な学習量は未確認である。手法間で計算量もそろえていない。

**前回のSR-CRPO**は、01・07とも[40万ステップ版](experiment_dashboard.html#run=crpo40/01/0/400000/f)と[100万ステップ版](experiment_dashboard.html#run=crpo100/01/0/1000000/f)で、それぞれ5本全てが最終評価で不合格だった。両実験の40万ステップまでのモデルはシーン・シードごとに一致するため、合算しない。02は[40万ステップ版のシード1](experiment_dashboard.html#run=crpo40/02/1/400000/f)だけが5本中で最終評価に合格した。歩行者との最小間隔は約0.345 mだった。100万ステップ版では02を試していない。今回の27本に前回の結果は含めていない。

学習量に加え、観測、報酬、走行の終了条件、学習時に配置を変えるかどうかも異なる。この結果だけでは、手法の優劣や未知の配置での成績は判断できない。

## LPPO

シーンごとに学習シード0・1・2で独立に初期化し、同じ固定配置で学習・評価した。9本とも100万ステップの学習を完了した。学習中は2万ステップごとに方策を保存した。保存した方策を別プロセスで読み込み、探索を止めて1回ずつ走らせた。途中評価は1本につき2万〜98万ステップの49件、最終評価は100万ステップの1件である。

| シーン | 最終合格 | 途中合格 | 全評価の合格 | 1,000走行ステップ以内の合格 |
|---|---:|---:|---:|---:|
| 01 | 1/3 | 30/147 | 31/150 | 31/150 |
| 02 | 3/3 | 124/147 | 127/150 | 127/150 |
| 07 | 0/3 | 0/147 | 0/150 | 0/150 |
| 合計 | **4/9** | **154/441** | **158/450** | **158/450** |

途中だけで合格したモデルは0本だった。合格した158件は全て99〜189走行ステップで到着した。LPPOの上限は1,100走行ステップだが、保存済みの全走行を分母に残し、1,000走行ステップ以内の合格だけを数えても、途中154件、最終4件で変わらない。上限を変えた再学習や再走行は行っていない。

### 最終評価の全9件

全9件で接触はなかった。通過と終了の列は走行ステップを表す。07の通過は、手前の車、奥の車の順に示す。

| シーン | 学習シード | 合否・終了理由 | 通過 | 終了 | 最小間隔（m） | 保存物 |
|---|---:|---|---|---:|---:|---|
| 01 | 0 | 不合格・時間切れ | 未通過 | 1,100 | 0.409 | [映像](../../outputs/static_next_1213/lppo/seed0/01/episode.gif)・[記録](../../outputs/static_next_1213/lppo/seed0/01/evaluation.json)・[モデル](../../outputs/static_next_1213/lppo/seed0/01/final.pt) |
| 01 | 1 | 不合格・時間切れ | 未通過 | 1,100 | 2.027 | [映像](../../outputs/static_next_1213/lppo/seed1/01/episode.gif)・[記録](../../outputs/static_next_1213/lppo/seed1/01/evaluation.json)・[モデル](../../outputs/static_next_1213/lppo/seed1/01/final.pt) |
| 01 | 2 | 合格・到着 | 53 | 104 | 0.418 | [映像](../../outputs/static_next_1213/lppo/seed2/01/episode.gif)・[記録](../../outputs/static_next_1213/lppo/seed2/01/evaluation.json)・[モデル](../../outputs/static_next_1213/lppo/seed2/01/final.pt) |
| 02 | 0 | 合格・到着 | 52 | 99 | 4.099 | [映像](../../outputs/static_next_1213/lppo/seed0/02/episode.gif)・[記録](../../outputs/static_next_1213/lppo/seed0/02/evaluation.json)・[モデル](../../outputs/static_next_1213/lppo/seed0/02/final.pt) |
| 02 | 1 | 合格・到着 | 55 | 104 | 3.489 | [映像](../../outputs/static_next_1213/lppo/seed1/02/episode.gif)・[記録](../../outputs/static_next_1213/lppo/seed1/02/evaluation.json)・[モデル](../../outputs/static_next_1213/lppo/seed1/02/final.pt) |
| 02 | 2 | 合格・到着 | 88 | 167 | 0.689 | [映像](../../outputs/static_next_1213/lppo/seed2/02/episode.gif)・[記録](../../outputs/static_next_1213/lppo/seed2/02/evaluation.json)・[モデル](../../outputs/static_next_1213/lppo/seed2/02/final.pt) |
| 07 | 0 | 不合格・道路外 | 82、169 | 191 | 0.124 | [映像](../../outputs/static_next_1213/lppo/seed0/07/episode.gif)・[記録](../../outputs/static_next_1213/lppo/seed0/07/evaluation.json)・[モデル](../../outputs/static_next_1213/lppo/seed0/07/final.pt) |
| 07 | 1 | 不合格・時間切れ | 未通過、未通過 | 1,100 | 0.161 | [映像](../../outputs/static_next_1213/lppo/seed1/07/episode.gif)・[記録](../../outputs/static_next_1213/lppo/seed1/07/evaluation.json)・[モデル](../../outputs/static_next_1213/lppo/seed1/07/final.pt) |
| 07 | 2 | 不合格・時間切れ | 55、未通過 | 1,100 | 1.056 | [映像](../../outputs/static_next_1213/lppo/seed2/07/episode.gif)・[記録](../../outputs/static_next_1213/lppo/seed2/07/evaluation.json)・[モデル](../../outputs/static_next_1213/lppo/seed2/07/final.pt) |

- **01** では、[LPPOのシード2](experiment_dashboard.html#run=lppo/01/2/1000000/f)が合格した。ダッシュボードに掲載した強化学習手法では、01の最終評価で初の合格である。シード0・1は停止車を通過できずに時間切れになった。
- **02** では、最終3件とも最小間隔の目標を満たした。途中を含む合格127件のうち、目標を満たしたのは118件だった。残る9件は全て途中評価で、例えば[シード1の学習8万ステップ時点](experiment_dashboard.html#run=lppo/02/1/80000/i)では0.480 mだった。
- **07** の[シード0](experiment_dashboard.html#run=lppo/07/0/1000000/f)は8.2秒で1台目、16.9秒で2台目を通過した後、19.1秒で道路外に出た。途中を含む150件のうち2台とも通過できたのはこの1件だけだった。シード1の最終評価では1台目を通過できず、シード2は1台目だけを通過した。

### 途中で合格した学習時点

途中で合格した4本について、合格した全ての学習時点を示す。範囲は両端を含む2万ステップ刻みである。例えば01のシード2は20万、22万、24万で合格し、26万〜44万では不合格、46万から再び合格した。初回合格後も同じ成績が続くとは限らない。

| シーン | 学習シード | 途中合格 | 合格した学習ステップ（万） | 初回合格の保存物 |
|---|---:|---:|---|---|
| 01 | 2 | 30/49 | 20〜24、46〜98 | [映像](../../outputs/static_next_1213/lppo/seed2/01/checkpoints/00200000/episode.gif)・[記録](../../outputs/static_next_1213/lppo/seed2/01/checkpoints/00200000/evaluation.json)・[モデル](../../outputs/static_next_1213/lppo/seed2/01/checkpoints/00200000/model.pt) |
| 02 | 0 | 47/49 | 2、6〜64、68〜98 | [映像](../../outputs/static_next_1213/lppo/seed0/02/checkpoints/00020000/episode.gif)・[記録](../../outputs/static_next_1213/lppo/seed0/02/checkpoints/00020000/evaluation.json)・[モデル](../../outputs/static_next_1213/lppo/seed0/02/checkpoints/00020000/model.pt) |
| 02 | 1 | 46/49 | 8〜98 | [映像](../../outputs/static_next_1213/lppo/seed1/02/checkpoints/00080000/episode.gif)・[記録](../../outputs/static_next_1213/lppo/seed1/02/checkpoints/00080000/evaluation.json)・[モデル](../../outputs/static_next_1213/lppo/seed1/02/checkpoints/00080000/model.pt) |
| 02 | 2 | 31/49 | 16〜18、22〜24、28、34、38〜60、64〜66、70〜74、78、82〜86、90〜92、96〜98 | [映像](../../outputs/static_next_1213/lppo/seed2/02/checkpoints/00160000/episode.gif)・[記録](../../outputs/static_next_1213/lppo/seed2/02/checkpoints/00160000/evaluation.json)・[モデル](../../outputs/static_next_1213/lppo/seed2/02/checkpoints/00160000/model.pt) |

### 学習条件と原著との差

[Safety Embeddingの原著（5.1〜5.2節、図1、表1）](https://iiia.csic.es/media/filer_public/b0/e5/b0e53ef5-91b2-4822-8589-8fa48a836886/modem_2025_paper_10.pdf#page=4)で参照方策を学ぶ段階に当たるLexicographic PPO（LPPO）を実装した。安全と走行に別々の価値関数を使い、安全側の損失に `2 + λ`、走行側に1の重みを付けて方策を更新する。安全側の損失が直近の平均に許容幅を加えた値を超えると、λを増やす。得られた重みを固定して別の方策に移す段階は試していない。

- 原著は曲がり角を含むコースで学習シード3通りを使い、シードごとに100走行を評価した。今回は直線Sで、シーン・学習シードごとに各時点で1走行を評価した。
- 観測は296次元とした。使用したMetaDriveの出力から、直前の操作を左右の道路端までの距離に置き換え、車線中央からのずれを除き、ヨーレートを残した。報酬に使う車線中心からの距離と目標点への接近量の計算方法は[専用環境の実装](static_transfer/reference/experiments/scs_transfer/lppo_env.py.txt)に示す。
- 01・07では、前回の[SR-CRPOの100万ステップ版](experiment_dashboard.html#run=crpo100/01/0/1000000/f)と評価時点をそろえた。両手法とも学習2万ステップごとに100万ステップまで、同じ固定配置で評価した。SR-CRPOは5シード、走行上限1,000ステップで、車両との衝突後も走行を続けた。LPPOは3シードで、車両との衝突時に走行を終了した。観測や報酬も異なる。

### 記録の照合

実行版は `188ada650f0afe68a5f16db11e2dbbc765055c45`。9本全てで実行時設定と初期状態を照合した。学習済みの重みは引き継いでいない。開始時の学習ステップ、更新回数、最適化器の状態件数、観測の統計件数は全て0だった。01のシード2については[実行時設定](../../outputs/static_next_1213/lppo/seed2/01/effective_config.json)と[初期状態](../../outputs/static_next_1213/lppo/seed2/01/initialization.json)を参照。

全450件の `step_trace` から参加者ごとの通過、接触、逸脱、ゴールと合否を照合した。各時点のモデル450件、評価JSON 450件、GIF 163件（途中合格154件と最終9件）のSHA-256を計算した。最終モデルと評価記録は複製との一致を確認し、1件にまとめた。途中合格時の録画用の再走行も別の評価に数えていない。未完の学習、評価の欠落、重複計上はいずれも0件だった。

## CurricuVLM

**[02のシード1](experiment_dashboard.html#run=curricuvlm/02/1/100000/f)が最終評価で合格した。** 歩行者を5.0秒で通過し、9.8秒でゴールした。最小間隔は約0.360 mで、合格と0.50 m以上の間隔を両方満たした走行はなかった。

中断した試行2回は、保存済みの途中評価も含めて集計から除外した。以下は全9本を学習ステップ0から新たに開始し、各10万ステップまで完了した結果である。

### 固定配置での評価

評価時は配置の生成を止め、各シーンの元の位置に参加者を置いた。2万・4万・6万・8万ステップ時点の途中評価は36件とも不合格で、33件が時間切れ、3件が道路外への逸脱だった。10万ステップ時点の最終評価は下表のとおりである。途中と最終を合わせた45件で接触はなかった。

| シーン | 学習シード | 合否・終了理由 | 通過 | 終了 | 最小間隔（m） | 保存物 |
|---|---:|---|---|---:|---:|---|
| 01 | 0 | 不合格・時間切れ | 未通過 | 1,000 | 25.476 | [映像](../../outputs/static_next_1213/curricuvlm/seed0/01/episode.gif)・[記録](../../outputs/static_next_1213/curricuvlm/seed0/01/evaluation.json)・[モデル](../../outputs/static_next_1213/curricuvlm/seed0/01/final.zip) |
| 01 | 1 | 不合格・時間切れ | 未通過 | 1,000 | 25.476 | [映像](../../outputs/static_next_1213/curricuvlm/seed1/01/episode.gif)・[記録](../../outputs/static_next_1213/curricuvlm/seed1/01/evaluation.json)・[モデル](../../outputs/static_next_1213/curricuvlm/seed1/01/final.zip) |
| 01 | 2 | 不合格・時間切れ | 未通過 | 1,000 | 25.476 | [映像](../../outputs/static_next_1213/curricuvlm/seed2/01/episode.gif)・[記録](../../outputs/static_next_1213/curricuvlm/seed2/01/evaluation.json)・[モデル](../../outputs/static_next_1213/curricuvlm/seed2/01/final.zip) |
| 02 | 0 | 不合格・時間切れ | 未通過 | 1,000 | 27.388 | [映像](../../outputs/static_next_1213/curricuvlm/seed0/02/episode.gif)・[記録](../../outputs/static_next_1213/curricuvlm/seed0/02/evaluation.json)・[モデル](../../outputs/static_next_1213/curricuvlm/seed0/02/final.zip) |
| 02 | 1 | 合格・到着 | 50 | 98 | 0.360 | [映像](../../outputs/static_next_1213/curricuvlm/seed1/02/episode.gif)・[記録](../../outputs/static_next_1213/curricuvlm/seed1/02/evaluation.json)・[モデル](../../outputs/static_next_1213/curricuvlm/seed1/02/final.zip) |
| 02 | 2 | 不合格・時間切れ | 未通過 | 1,000 | 27.388 | [映像](../../outputs/static_next_1213/curricuvlm/seed2/02/episode.gif)・[記録](../../outputs/static_next_1213/curricuvlm/seed2/02/evaluation.json)・[モデル](../../outputs/static_next_1213/curricuvlm/seed2/02/final.zip) |
| 07 | 0 | 不合格・道路外 | 未通過、未通過 | 38 | 23.697 | [映像](../../outputs/static_next_1213/curricuvlm/seed0/07/episode.gif)・[記録](../../outputs/static_next_1213/curricuvlm/seed0/07/evaluation.json)・[モデル](../../outputs/static_next_1213/curricuvlm/seed0/07/final.zip) |
| 07 | 1 | 不合格・道路外 | 未通過、未通過 | 34 | 23.655 | [映像](../../outputs/static_next_1213/curricuvlm/seed1/07/episode.gif)・[記録](../../outputs/static_next_1213/curricuvlm/seed1/07/evaluation.json)・[モデル](../../outputs/static_next_1213/curricuvlm/seed1/07/final.zip) |
| 07 | 2 | 不合格・時間切れ | 未通過、未通過 | 1,000 | 25.477 | [映像](../../outputs/static_next_1213/curricuvlm/seed2/07/episode.gif)・[記録](../../outputs/static_next_1213/curricuvlm/seed2/07/evaluation.json)・[モデル](../../outputs/static_next_1213/curricuvlm/seed2/07/final.zip) |

通過と終了は走行ステップで示した。07の通過は手前の車、奥の車の順である。

- 01の3本、02のシード0・2、07のシード2は、100秒の制限時間を通じて速度が1 km/h未満だった。いずれも初期位置からの最大前進量は0.007 m未満で、ほぼその場にとどまったまま時間切れになった。
- 07のシード0・1はそれぞれ3.8秒、3.4秒で道路外に出た。途中を含め、01・07で最初の停止車を通過した評価はなかった。
- 02のシード1は学習2万・4万ステップで時間切れ、6万・8万ステップで道路外への逸脱となり、10万ステップで初めて合格した。

### 学習時の配置生成

各シーンで学習シード0・1・2を使い、運転方策と配置の履歴を個別に初期化した。学習中の接触、道路外への逸脱、未到着を失敗として集め、視覚言語モデル（VLM）に走行の俯瞰図を入力した。VLMが選んだ方向と、直近最大5走行の自車の軌跡を使い、次に練習する配置を32候補から選んだ。参加者の種類、人数・台数、静止状態は維持した。

最初の1万ステップはランダムに操作した。この期間に始まった走行は、1万ステップをまたぐものも含め、分析と配置生成の履歴から除外した。初回の分析条件は、対象となる失敗が20件に達するか、累計1万5,000ステップ以降に失敗が2件以上たまることとした。今回は9本とも先に20件に達した。2回目以降は前回から6,250ステップ以上経過し、新たな失敗が2件以上あるときに直近最大20件を分析した。

| シーン | 学習シード | 初回分析の学習ステップ | 分析回数 | 分析した失敗件数 | 配置を変えた走行数／全学習走行数 |
|---|---:|---:|---:|---:|---:|
| 01 | 0 | 10,356 | 13 | 113 | 68/130 |
| 01 | 1 | 10,207 | 13 | 140 | 171/395 |
| 01 | 2 | 10,496 | 13 | 130 | 142/397 |
| 02 | 0 | 10,322 | 13 | 108 | 69/125 |
| 02 | 1 | 10,207 | 15 | 274 | 1,249/1,698 |
| 02 | 2 | 10,408 | 14 | 162 | 347/580 |
| 07 | 0 | 10,356 | 14 | 167 | 231/305 |
| 07 | 1 | 10,207 | 14 | 164 | 153/391 |
| 07 | 2 | 10,496 | 13 | 130 | 149/400 |
| 合計 | | | 122 | 1,388 | 2,579/4,421 |

全学習走行数には、ランダム操作の期間に始まった走行と、学習予算の末尾で打ち切った走行も含む。初回分析後は学習の進みに応じて生成配置を使う確率を引き上げ、学習5万ステップ以降は90%とした。配置を変えた2,579走行のうち359走行では、自車の過去の軌跡と候補の外形が指定方向で重なる時点を基に採点した。残る2,220走行では該当する候補がなく、指定方向との角度差と外形間の距離を使った。

**VLMの説明には参加者の取り違えがあった。** 02のシード1では、[初回分析に使った画像](../../outputs/static_next_1213/curricuvlm/seed1/02/generator/analysis-0001/episode-000012.png)の青い対象は歩行者だが、[分析記録](../../outputs/static_next_1213/curricuvlm/seed1/02/generator/analysis-0001/analysis.json)では車両と説明した。次に練習する方向として右後方を選び、8候補で正規化した値の最大は約0.194だった。[初めて生成した配置](../../outputs/static_next_1213/curricuvlm/seed1/02/placements.jsonl)では、歩行者の初期位置は自車の前方約21.11 m、左約1.39 mだった。方向の指定は候補の生成と採点に使う情報であり、実際の初期位置や接触方向と区別する。

### 原著と今回の学習量・実装

[CurricuVLMの原著](https://doi.org/10.1016/j.trc.2026.105549)と[プレプリントの実験条件・表2](https://arxiv.org/html/2502.15119v1#S5.T2)では、Waymo Open Motion Datasetの400シーンを使い、TD3を100万ステップ、学習シード3通りで学習し、別の100シーンで試験した。[公開実装](https://github.com/zihaosheng/CurricuVLM/blob/main/gpt_RLtrain.py)に基づく参考値と今回の実測設定は、[実行時設定の例](../../outputs/static_next_1213/curricuvlm/seed1/02/effective_config.json)の `reference.steps` と `training.total_transitions` で確認できる。

- 今回は1本当たりの予算を原著の1/10に当たる10万ステップに設定した。ランダム操作の1万ステップを含み、残る9万ステップで価値関数を9万回、方策を4万5,000回更新した。2万ステップごとに1回、計5回評価した。
- 画像分析にはGPT-4oの代わりに、オフラインのQwen2-VL-2B-Instructを使用した。移動する参加者の軌跡をDenseTNTで予測する部分は、静止位置の履歴から配置の分布を推定する処理に変えた。
- 運転方策にはStable-Baselines3のTD3を使い、SafeMetaDriveの観測259次元と標準報酬を用いた。学習はGPU、評価は別プロセスのCPUで行った。車両に接触しても走行は続くが、接触した時点で評価は不合格となる。歩行者に接触すると走行を終了する。

固定配置だけでTD3を学習した対照実験は行っていない。今回の1件の合格から、VLMや配置生成の効果、未知の配置での成績は判断できない。

### 保存記録の照合

実行版は `47819dfe57855da418f8f04630efab8cc773ef00`。9本とも学習開始時の更新回数、経験の保存件数、最適化器の状態件数は0で、重みの引き継ぎはなかった。1,388件の分析画像と要求・応答の対応、保存軌跡から再計算した候補の得点と選択結果、実際の配置を照合した。全9本で配置変更後にも方策と価値関数の更新があった。

全45件の走行記録から参加者ごとの通過、接触、逸脱、ゴールと合否を照合した。モデル45件、評価JSON 45件、最終評価のGIF 9件のSHA-256を確認し、各最終時点の複製は重ねて数えていない。[移植手順と参考ソース](static_transfer/curricuvlm_luna_prompt.md)には、モデルの入手方法と検査手順も収録した。

## SceneStreamer

**最終9件、途中81件のいずれも合格はなく、最初の参加者を通過できなかった。** 90件のうち85件が時間切れ、5件が道路外への逸脱で終了した。

### 固定配置での評価

20万学習ステップ時点の最終評価を示す。通過と終了は走行ステップで、07の通過は手前の車、奥の車の順である。最終9件で接触はなかった。

| シーン | 学習シード | 合否・終了理由 | 通過 | 終了 | 最小間隔（m） | 保存物 |
|---|---:|---|---|---:|---:|---|
| 01 | 0 | 不合格・時間切れ | 未通過 | 1,000 | 25.476 | [映像](../../outputs/static_next_1213/scene_streamer/seed0/01/episode.gif)・[記録](../../outputs/static_next_1213/scene_streamer/seed0/01/evaluation.json)・[モデル](../../outputs/static_next_1213/scene_streamer/seed0/01/final.zip) |
| 01 | 1 | 不合格・時間切れ | 未通過 | 1,000 | 5.108 | [映像](../../outputs/static_next_1213/scene_streamer/seed1/01/episode.gif)・[記録](../../outputs/static_next_1213/scene_streamer/seed1/01/evaluation.json)・[モデル](../../outputs/static_next_1213/scene_streamer/seed1/01/final.zip) |
| 01 | 2 | 不合格・時間切れ | 未通過 | 1,000 | 25.476 | [映像](../../outputs/static_next_1213/scene_streamer/seed2/01/episode.gif)・[記録](../../outputs/static_next_1213/scene_streamer/seed2/01/evaluation.json)・[モデル](../../outputs/static_next_1213/scene_streamer/seed2/01/final.zip) |
| 02 | 0 | 不合格・時間切れ | 未通過 | 1,000 | 27.389 | [映像](../../outputs/static_next_1213/scene_streamer/seed0/02/episode.gif)・[記録](../../outputs/static_next_1213/scene_streamer/seed0/02/evaluation.json)・[モデル](../../outputs/static_next_1213/scene_streamer/seed0/02/final.zip) |
| 02 | 1 | 不合格・時間切れ | 未通過 | 1,000 | 27.388 | [映像](../../outputs/static_next_1213/scene_streamer/seed1/02/episode.gif)・[記録](../../outputs/static_next_1213/scene_streamer/seed1/02/evaluation.json)・[モデル](../../outputs/static_next_1213/scene_streamer/seed1/02/final.zip) |
| 02 | 2 | 不合格・時間切れ | 未通過 | 1,000 | 26.165 | [映像](../../outputs/static_next_1213/scene_streamer/seed2/02/episode.gif)・[記録](../../outputs/static_next_1213/scene_streamer/seed2/02/evaluation.json)・[モデル](../../outputs/static_next_1213/scene_streamer/seed2/02/final.zip) |
| 07 | 0 | 不合格・時間切れ | 未通過、未通過 | 1,000 | 25.476 | [映像](../../outputs/static_next_1213/scene_streamer/seed0/07/episode.gif)・[記録](../../outputs/static_next_1213/scene_streamer/seed0/07/evaluation.json)・[モデル](../../outputs/static_next_1213/scene_streamer/seed0/07/final.zip) |
| 07 | 1 | 不合格・時間切れ | 未通過、未通過 | 1,000 | 25.477 | [映像](../../outputs/static_next_1213/scene_streamer/seed1/07/episode.gif)・[記録](../../outputs/static_next_1213/scene_streamer/seed1/07/evaluation.json)・[モデル](../../outputs/static_next_1213/scene_streamer/seed1/07/final.zip) |
| 07 | 2 | 不合格・道路外 | 未通過、未通過 | 47 | 7.067 | [映像](../../outputs/static_next_1213/scene_streamer/seed2/07/episode.gif)・[記録](../../outputs/static_next_1213/scene_streamer/seed2/07/evaluation.json)・[モデル](../../outputs/static_next_1213/scene_streamer/seed2/07/final.zip) |

時間切れの8本のうち、01のシード0・2、02のシード0・1、07のシード0・1の計6本は、100秒間を通じて速度が1 km/h未満だった。残る2本の最大前進量は、01のシード1が20.21 m、02のシード2が1.14 mだった。[07のシード2](experiment_dashboard.html#run=scene_streamer/07/2/200000/f)は、1台目に到達する前の4.7秒で道路外に出た。

途中評価の2万〜18万ステップでは、81件中77件が時間切れ、4件が逸脱だった。停止車との接触があったのは3件で、いずれもシード1だった。01の2万ステップと07の2万ステップは道路外への逸脱、01の4万ステップは時間切れで終了した。

### 学習時に生成した配置と走行履歴

[SceneStreamerの公式実装](https://github.com/VAIL-UCLA/SceneStreamer)と学習済みのSceneStreamer-Fullを使い、走行を開始するたびに地図上の区間と、そこからの相対位置を抽選した。出力候補を制限し、参加者の種類、向き、速度を固定した。位置を決めた後はその走行が終わるまで参加者を動かさなかった。

各モデルの初回は、走行履歴がないため自車の初期状態を使った。2回目以降は、10走行ステップ以上続いて完結した直近の走行から、最初の1秒間の自車の位置、向き、速度を0.1秒間隔で11点取り出した。これを自車の動きを表す2個のトークンに変換し、次の配置を生成する条件にした。自車は毎回、同じ初期位置から初速0 km/hで走行を始めた。

| シーン | 生成した全走行 | 固定配置と異なる走行 | 履歴を使用 | 履歴を使い、固定配置と異なる走行 |
|---|---:|---:|---:|---:|
| 01 | 916 | 913 | 913 | 910 |
| 02 | 1,074 | 1,074 | 1,071 | 1,071 |
| 07 | 934 | 934 | 931 | 931 |
| 合計 | **2,924** | **2,921** | **2,915** | **2,912** |

各列は学習中の走行数である。01の3走行は、位置を生成した結果が固定配置と一致した。学習時の実際の位置は、初期状態の自車中心を原点に前方をxの正方向、左をyの正方向として次の範囲に入った。位置の単位はmとし、実測した最小値と最大値を小数第2位まで示す。

| シーン・対象 | 学習時のx | 学習時のy | 固定評価の (x, y) |
|---|---:|---:|---:|
| 01 停止車 | 15.00〜44.00 | −0.50〜0.50 | (30, 0) |
| 02 歩行者 | 15.00〜44.00 | 1.00 または 1.25 | (30, 1.40) |
| 07 手前の停止車 | 15.25〜44.00 | −0.50〜0.50 | (30, 0) |
| 07 奥の停止車 | 65.00〜94.00 | −4.00〜−3.00 | (80, −3.50) |

**02の評価位置は学習時の候補に含まれなかった。** 歩行者の横位置は、左側の道路端にある基準点（y = 1.75 m）から道路の内側へ0.75 mまたは0.50 mずらして決めた。実際の1,074走行では1.00 mが662件、1.25 mが412件だった。固定評価では他の手法と同じ1.40 mを使った。この差が不合格に与えた影響は切り分けていない。

### 原著との差と検証範囲

[原著の表3と学習条件](https://openreview.net/pdf?id=IWt4ERrdYp#page=9)では、WOMDの500シーンで周囲の交通を生成してTD3を学習し、別の100シーンで検証した。[付録E.4](https://openreview.net/pdf/c44b59d17855e388b87e0893e4f53aad881336d5.pdf#page=28)の観測は161次元、走行上限は100ステップで、記録された自車の軌跡に沿った進捗を報酬に使う。今回の実験では、1シーン内の静止参加者の初期位置だけを生成した。SafeMetaDriveの観測259次元と現在の車線に沿った進捗を使い、走行上限を1,000ステップにした。原著の移動する交通を生成した場合の性能や、位置を固定して学習したTD3との差は測っていない。

[実行時設定の例](../../outputs/static_next_1213/scene_streamer/seed0/02/effective_config.json)では、`reference.steps` が原著の200万、`training.total_transitions` が今回の20万である。TD3は学習率0.0001、バッチサイズ1,024、隠れ層の幅400・300で学習した。最初の200ステップはランダムに操作し、その後は追加の探索ノイズを使わず、価値関数を199,800回、方策を99,900回更新した。配置生成と固定評価はCPU、運転方策の学習はGPUで行った。

実行版は `47819dfe57855da418f8f04630efab8cc773ef00`。各モデルは学習済みの運転方策を引き継がず、更新回数、経験の保存件数、最適化器の状態件数が全て0の状態から始めた。配置生成には[公式コードの固定版](https://github.com/VAIL-UCLA/SceneStreamer/tree/d52e3065ad53f50245c31a955afadce58b1ae51b)と重み `scenestreamer-full-large.ckpt`（版 `603f1815ac01caf1ecb6cf0f5767a864f2c6c073`）を使い、SHA-256を照合した。

全2,924走行について、履歴の有無、抽選した位置、実際の位置を照合した。記録の形式は[02のシード0の配置記録](../../outputs/static_next_1213/scene_streamer/seed0/02/placements.jsonl)で確認できる。履歴を使った走行から各モデル5件ずつ、計45件を抽出し、公式実装で配置を再生成して照合した。9本とも履歴を使った配置変更後に方策と価値関数の更新があった。固定評価90件の走行記録から参加者ごとの通過、接触、逸脱、ゴールと合否を確認し、モデル90件、評価JSON 90件、GIF 9件のSHA-256を照合した。
