# 方針Bの調査ノート　MetaDriveの標準ルートと障害物回避軌道

2026年12月11日追記。地図 `S` の静止3シーンで回避経路を生成し、古典制御で全件を完走した。以下は実装前の調査記録である。[手法の図解と走行結果](../../docs/other_participants/zhang_planning.md#古典制御による走行結果)

方針Bの初回検証には、Zhangら（IEEE IV 2020）の経路生成を使う案を推す。配置が既知の静止参加者を対象とし、MetaDriveの標準ルートに沿って回避軌道をリセット時に一度作る。古典的な制御器でこの軌道を追従する。方針Bでの走行と学習は未検証である。

2026年12月10日に共有されたChatGPTの調査資料「MetaDrive 方針B 調査引き継ぎ」をもとに、標準ナビゲーションの役割、先行研究での再計画、既存実験とそろえる条件をまとめた。調査の問いは「標準機能で何をまかなえるか」「どの条件で回避軌道を作り直す必要があるか」の2点である。[既存の方針B設計と比較条件](../../docs/other_participants/README.md)

## 衝突時の報酬を−20点にした追試後の論文選定

方針Aでは、3シーンで学習中に完了した計3,763走行のうち、最初の参加者を抜いた走行は0件だった。一方、手製の経路では01・07を最小外形間隔1.630 mで完走した。02の間隔は、直進で0.124 m、内側に寄せた走行で0.672 mだった。次に確かめたいのは、3シーンに同じ計画器を使い、参加者の位置と外形からこうした経路を生成できるかである。[−20点の実験結果](../../docs/other_participants/policy_a_records/static_collision20_010207/README.md)・[手製経路の実測値](../../docs/other_participants/policy_a_records/static_d_010207/scripted_controls.csv)

Opus 5.5 Highは当初Werlingらの低速向け多項式を、Neon HighはZhangらの経路最適化を推した。相互レビューで決め手になったのは07である。Zhangらは道路と障害物の外形から通行に使える車線と障害物を抜ける側を決め、道路に沿って通れる範囲を求める。その範囲内で滑らかな経路を求めるため、1台目をよけてから2台目の手前で元の車線に戻るまでを一続きに扱える。原著の出力は経路の形なので、MetaDriveでは曲率と加減速上限に応じた目標速度を別に与える。PDM-Closedからは、追従器で走らせた車体の位置で候補を評価する考え方を採る。[Zhangら・§V–VI](https://arxiv.org/pdf/2112.02132#page=4)・[Daunerら・§3.3](https://arxiv.org/html/2306.07962#S3.SS3)

初回は計画と実走行の最小外形間隔を照合する。01は無接触で抜いてゴールしたかと、到達車線による正式判定を併記する。02の実験目標案は、車体全体を自車線内に保ち、歩行者から0.50 m以上離れて通過して完走すること。07は1台目を完全に抜いてから2台目の手前で車体全体が元の車線に戻ったかを記録する。3シーンで確かめた後、同じ軌道を与えたPPOを各シーン独立に学習・評価し、古典的な追従器と比較する。最初の比較では現在車線に基づく進捗報酬と横ずれ係数を維持する。

## MetaDriveの標準ナビゲーションとIDM

- 標準の単一エージェント環境 `MetaDriveEnv` では、自動生成地図（PGMap）の道路グラフから、目的地までの最短経路を `env.reset()` 中に求める。`NodeNetworkNavigation` は道路の接続点を `checkpoints` に保存する。[車両のリセット](https://github.com/metadriverse/metadrive/blob/fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1/metadrive/component/vehicle/base_vehicle.py#L738)・[ナビゲーションの初期化と経路生成](https://github.com/metadriverse/metadrive/blob/fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1/metadrive/component/navigation_module/node_network_navigation.py#L43-L116)
- 各ステップでは、現在車線、ルート上の進捗、現在と次の参照車線を更新する。確認した上流コードには、停止車やルートからの逸脱を受けて最短経路を引き直す分岐はない。[車両のステップ後処理](https://github.com/metadriverse/metadrive/blob/fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1/metadrive/component/vehicle/base_vehicle.py#L233)・[現在地と進捗の更新](https://github.com/metadriverse/metadrive/blob/fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1/metadrive/component/navigation_module/node_network_navigation.py#L142-L240)
- 組み込みの運転方策 `IDMPolicy` は、ライダーの情報を使って前車に追従し、条件に応じて車線を変更する。出力は各ステップの操舵と加減速の操作量 `[steering, acc]` である。方針Bの追従器に渡せる回避軌道は、別の局所計画器で作る。[公式のIDM説明](https://metadrive-simulator.readthedocs.io/en/latest/action.html#idmpolicy)・[IDMPolicy.act](https://github.com/metadriverse/metadrive/blob/fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1/metadrive/policy/idm_policy.py#L235)

## 先行研究で確かめた回避と時間設定

| 文献 | 実験・シミュレーションで確認した動き | 時間の意味 |
| --- | --- | --- |
| Kimら（IEEE Access、2023） | 韓国の公道で、駐車車両を車線内でよけた。別の試験では隣の移動車を先に通してから車線境界を越え、さらに別の試験では車線変更で追い越して復帰した（§V-A〜C、図12〜21）。 | 2秒は自車の参照状態を作る先の長さ、0.1秒は参照点の間隔（§IV-A）。実際の計画呼び出し周期と公開実装は未確認。[DOI](https://doi.org/10.1109/ACCESS.2023.3236816)・[原著本文](https://www.researchgate.net/publication/367119082_Trajectory_Planning_and_Control_of_Autonomous_Vehicles_for_Static_Vehicle_Avoidance_in_Dynamic_Traffic_Environments) |
| Tariqら（IEEE IV、2025） | CARLAと1/10スケールの実機で、駐車車両と移動する対向車がいる場面を通過した。走行可能な範囲を求め、経路を最適化してから速度を計画する（§II-B、§IV-C・E）。 | 10 Hzは、§IV-C・図7ではCARLAと計画・制御ノードをつなぐ通信の更新周波数、§IV-Eでは実機の計画の更新周波数。平均42.4 msは別の計算時間測定（§IV-D）。[原著 §IV](https://arxiv.org/html/2505.03695v1#S4) |
| Werlingら（ICRA、2010） | 道路に沿う距離と基準線からの横ずれを表すFrenet座標で候補軌道を生成し、衝突しない候補を追従側へ渡す（§VII）。高速道路のシミュレーションで低速車を追い越した（§VIII・図7）。 | 最大3秒はシミュレーションでの障害物の移動予測時間（図7）。100 msは、障害物を置かずに実車JUNIORで試験したときの計画周期（§VIII）。[原著PDF](https://d17h27t6h515a5.cloudfront.net/topher/2017/July/595fd482_werling-optimal-trajectory-generation-for-dynamic-street-scenarios-in-a-frenet-frame/werling-optimal-trajectory-generation-for-dynamic-street-scenarios-in-a-frenet-frame.pdf#page=7) |
| McNaughtonら（ICRA、2011） | 道路に沿って位置・速度・時刻の候補を探索した。実車で20 km/hの先行車を追い越して復帰した。シミュレーションでは隣車線に空きができるまで待つ動きも示した（§V・図6、7）。 | 10 Hzは計画の更新周波数。GPUの45 msとCPUの650 msは、計画1回の計算時間（§V・表II）。[原著PDF](https://publications.ri.cmu.edu/storage/publications/pub_files/2011/5/20100914_icra2011-mcnaughton.pdf#page=6) |
| van der Ploegら（IEEE T-ITS、2024） | 死角にいる参加者の危険度も計画に反映した。シミュレーションで交差点に進入する車に譲り、駐車車両の間から0.84 m/sで横断する歩行者には停止して待った（§VI-B・C、図6〜9）。 | 0.84 m/sは横断歩行者の速度。ここでの駐車車両は歩行者を隠す役割を持つ。[原著PDF](https://research.tue.nl/files/340159014/Overcoming_Fear_of_the_Unknown_Occlusion-Aware_Model-Predictive_Planning_for_Automated_Vehicles_Using_Risk_Fields.pdf#page=12) |

この5本のうち、停止・駐車車両を回避した研究は2本、移動車が登場した研究は5本、その移動車を追い越した研究は2本、横断歩行者に対応した研究は1本である。複数の分類に当てはまる研究がある。

### 公開コードの再計画例

- **Tariqらのデモ**では、静止障害物3つと移動障害物1つを置く。1秒刻みの各反復で走行可能な範囲と移動物体の等速予測を更新する。前回の経路を1点ずらして最適化の初期値に使う。自車を1 m/sで走らせる教材例である。[著者のノートブック「Replanning with Perception Noise」](https://github.com/honda-research-institute/frenet_corridor_planner/blob/d7644d4e32ded83fbbe6bc046b2b0d723368d7aa/fcp_tutorial.ipynb)
- **CommonRoad Reactive Planner**は、Werlingらの手法に基づく公開実装である。同梱例 `ZAM_Over-1_1` では種別 `unknown` の静止障害物を1つ置く。1ステップは0.1秒、計画区間は20ステップ（2秒）である。初回と以後3ステップごと（0.3秒おき）に再計画し、間の2ステップは直前の計画を使う。[プランナの説明](https://commonroad.in.tum.de/tools/commonroad-reactive-planner)・[シーン定義](https://github.com/CommonRoad/commonroad-reactive-planner/blob/6f2f0d91d4b9370f8e716349833308271365e7d1/example_scenarios/ZAM_Over-1_1.xml#L3234-L3257)・[設定](https://github.com/CommonRoad/commonroad-reactive-planner/blob/6f2f0d91d4b9370f8e716349833308271365e7d1/configurations/ZAM_Over-1_1.yaml#L1-L4)・[再計画ループ](https://github.com/CommonRoad/commonroad-reactive-planner/blob/6f2f0d91d4b9370f8e716349833308271365e7d1/run_planner.py#L54-L96)
- **Autoware Universe**には、車両などの静止障害物をよける経路生成モジュールがある。[静止障害物回避の公式説明](https://autowarefoundation.github.io/autoware_universe/latest/planning/behavior_path_planner/autoware_behavior_path_static_obstacle_avoidance_module/)

## 既存の3シーンを使う初回検証案

最初に一度だけ計画するのは、既知の静止配置で「この軌道を車両がたどれるか」を確かめるためである。CommonRoadの例のように、静止物のある場面でも周期的に計画する実装がある。MetaDriveで再計画を試すときは、計画器を呼ぶ間隔、そのたびに何秒先まで計画するか、軌道の点を何秒刻みで表すかを別々に記録する。

方針Aの保存済み評価と同じ、2車線の直線地図 `SSS`（地図seed 0、初速0 km/h）で比較する。01は自車線の30 m先に停止車1台を置く。回避課題では隣車線でのゴールも許し、環境の成功判定（開始車線への復帰を要求）と到達車線を別々に記録する。02は30 m先の車線外側端に静止歩行者1人を置き、車線内側へ寄って通る。07は自車線の30 m先と隣車線の80 m先に停止車を置き、1台目を抜いてから元の車線へ戻る。既存の方針Aの最終評価では、3シーンとも最初の参加者に衝突した。[方針Aの条件と保存済み結果](../../docs/other_participants/policy_a.md)・[07の配置設定](../../configs/scene_catalog/overtake_alternating.toml#L35)

1. **配置が既知の条件で始める。** リセット中に全参加者の位置・外形が確定したら、標準ルートを参照して回避軌道を1回生成する。車線内での寄せ、車線変更と復帰、減速と停止の候補を配置から作る。計画器は各候補を車両モデルで走らせ、外形の干渉、道路境界、進捗、乗り心地を評価する。07では、1台目の回避から2台目の手前での復帰までを初回の計画に含める。進捗とゴールは固定の道路基準線で測る。
2. **時刻付き軌道を毎ステップ追従する。** 軌道は時刻ごとの位置・向き・速度を持つ。異なる時刻に同じ位置と速度0 km/hを置けば、待機を表せる。既存の診断用制御は、前方の目標点へ向かうPure Pursuitと、目標速度との差に比例するP制御を使う。速度偏差の比例・積分・微分を使うPID制御は、方針Bの追従器としての提案である。[既存の操舵と速度制御](../../experiments/scs_transfer/from_rest_control_probe.py#L62-L78)
3. **計画と実走行で外形間隔を測る。** 自車と参加者の外形間の最小距離（m）を、計画上の軌道と実走行の記録からそれぞれ算出する。衝突、道路外への逸脱、通過、ゴール到達と到達車線、07で元の車線へ戻った位置を記録する。既存の計測では、02の歩行者に半径0.35 mの衝突形状を使う。古典的な制御器で走行可能性を確かめた後、同じ参照と初期状態で強化学習手法のPPOによる追従を比較する。[既存の外形間隔の計測](../../docs/other_participants/policy_a.md)
4. **検知に応じた再計画は次の比較にする。** 07の2台目は出発地点から80 m先にあり、距離50 mのライダーの範囲外にある。全配置の真値を使う条件と、検知した参加者だけで計画し、見つけ次第更新する条件を比べる。移動車や横断中の歩行者を加える段階では、各時刻に参加者が占める外形を予測し、観測に応じて局所軌道を更新する。計画の更新間隔と制御ステップの間隔は個別に設定する。次の更新までは、直前の有効な軌道を毎ステップ追従する。[既存の設計案](../../docs/other_participants/README.md)

未検証なのは、30 mで回避できる進入速度と横加速度の上限、02で必要な横の余裕、07で2台目を検知した後の復帰または停止に使える距離、計画と実走行の間隔差、再計画の周期と計算負荷である。
