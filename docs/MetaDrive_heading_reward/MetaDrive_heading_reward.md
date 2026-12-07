# MetaDrive：参照経路の接線方向を用いた向き報酬

## 1. 目的

車線維持と交差点の右左折において、自車の向きが目標経路の進行方向と一致するように学習させる。

Roachの向き報酬を参考とする。ただしRoachが離散的なWaypoint列の2点から経路方向を算出するのに対し、MetaDriveでは直線・円弧レーンからなる固定参照経路を利用できる。そこで、**自車位置を固定参照経路に投影し、その投影位置での接線方向を参照方向とする**。

新たな入力次元や将来位置予測、Waypointのサンプリング間隔は必要としない。現状の入力と既存の報酬を変更せず、向き報酬を独立した追加項として実装する。

## 2. 接線方向を参照する方法

![自車位置の投影と接線方向](figures/01_projection_and_tangent.png)

図1：自車中心を固定参照経路へ投影し、投影点での接線方向と自車の向きを比較する。緑の破線は接線方向を自車中心に平行移動したものであり、新たな目標経路ではない。

### 2.1 自車を目標経路に投影する

自車中心の位置を $\boldsymbol p$、固定参照経路の中心線を $\boldsymbol P(s)$ とする。$s$ は経路の始点からの累積距離（m）、$L$ は経路の全長（m）である。

$$
s_{\mathrm{proj}}=\underset{0\le s\le L}{\arg\min}\;\|\boldsymbol p-\boldsymbol P(s)\|_2
$$

投影点は次のとおり。

$$
\boldsymbol q=\boldsymbol P(s_{\mathrm{proj}})
$$

現状の目標経路ベースの進捗報酬で使用している投影処理を再利用する。各ステップで自車位置が変化すれば、投影位置も更新される。

### 2.2 投影点での接線方向を求める

経路の進行方向を表す接線ベクトルを次のように定義する。

$$
\boldsymbol t(s)=\frac{d\boldsymbol P(s)}{ds}
$$

参照方向（Yaw角）は次のとおり。

$$
\psi_{\mathrm{ref}}=\operatorname{atan2}\left(t_y(s_{\mathrm{proj}}),\;t_x(s_{\mathrm{proj}})\right)
$$

MetaDriveではレーンの `heading_theta_at()`、現在のプロジェクトでは `ReferencePath.heading_at(s)` によって経路方向を直接取得できる。したがって、数値微分や2点の差分を自前で計算する必要はない。

- 直線：進行方向はレーン上のどこでも同じ。
- 円弧：投影位置に応じて接線方向が連続的に変化する。
- レーン接続部：固定参照経路の既存の境界規則に従う（確認した `heading_at()` は内部の共有端点では後続レーン、経路終点では最後のレーンを参照する）。

### 2.3 自車の向きとの差を求める

自車のYaw角を $\psi_{\mathrm{ego}}$ とする。操舵角や速度ベクトルの向きではなく、車体の向きを使用する。

$$
\Delta\psi=\operatorname{wrap}_{[-\pi,\pi)}(\psi_{\mathrm{ego}}-\psi_{\mathrm{ref}})
$$

角度差を $[-\pi,\pi)$ に収めることで、角度の境界をまたいだときも最短の角度差が得られる。例えば自車179°、参照方向−179°の場合、符号付き誤差は−2°、絶対誤差は2°となる。

## 3. 向き報酬の定義

$$
\boxed{r_{\mathrm{heading}}=-w_{\mathrm{heading}}|\Delta\psi|}
$$

| 記号 | 意味 |
|---|---|
| $r_{\mathrm{heading}}$ | 向き報酬（0以下） |
| $w_{\mathrm{heading}}$ | 非負の報酬重み係数 |
| $\Delta\psi$ | 自車と固定参照経路の方向との最短の符号付き角度差（rad） |

**報酬の重み係数の数値は本資料で指定しない。** 実装先の既存報酬のスケール、計算周期、停止・旋回時の報酬内訳を考慮して、実装先で検討する。式は1ステップ当たりの線形ペナルティであり、追加の正規化・二乗・速度による重み付け・時間刻みの乗算はこの設計では導入しない。

![同じ横ずれでも向きが異なる場合の評価](figures/02_same_position_different_heading.png)

図2：いずれも自車中心はレーン中心線上にあるが、Bは向きがずれているため減点される。横ずれが発生する前から向きの誤差を直接評価できる。

| 向きの誤差 | 向き報酬（重み係数は未定） |
|---:|---:|
| 0° | 0 |
| 5° | $-0.0873\,w_{\mathrm{heading}}$ |
| 10° | $-0.1745\,w_{\mathrm{heading}}$ |
| 30° | $-0.5236\,w_{\mathrm{heading}}$ |
| 90° | $-1.5708\,w_{\mathrm{heading}}$ |
| 180° | $-3.1416\,w_{\mathrm{heading}}$ |

速度には依存しない。停止中であっても向きが異なればペナルティを与える。ただし、向きが一致して停止している場合はこの項だけでは停止を抑制できない。

## 4. 固定参照経路を使う理由

![交差点で固定参照経路を使う理由](figures/03_fixed_route_at_intersection.png)

図3：右折すべき車両が直進している例。自車の実走行レーンの方向を基準にすると、直進の向きが正しいと評価される場合がある。固定参照経路への投影位置での接線方向を参照すれば、目標右折経路と自車の向きの不一致を評価できる。

- 使用するもの：目標経路ベースの進捗報酬と同一の固定参照経路。
- 使用しないもの：`vehicle.lane` を基準とする現在の実走行レーン、現在速度から決めた前方注視点への方位、別途生成した経路。

自車が経路から大きく外れた場合や投影先が曖昧な場合、向き報酬だけで誤進路を確実に防げるわけではない。既存の進捗・横ずれ評価や終了条件も維持する。

## 5. 現在のMetaDrive実装への適用

対象として確認したブランチ：[experiment/scs-ppo-transfer](https://github.com/SeigoKaji/metadrive_rl/tree/experiment/scs-ppo-transfer)。Round 10・11の目標経路ベースの進捗報酬を使用する構成を想定する。実際の移植先のコード・設定が異なる場合は、その実装を優先する。

| 既存機能 | 再利用方法 |
|---|---|
| `_MeasuredHost.project_for_progress(position)` | 目標経路上の累積距離 `route_s_m` を取得する。既存の進捗報酬で算出済みの投影を再利用できる。 |
| `self.progress_geometry.path` | reset時に確定した固定参照経路を取得する。 |
| `ReferencePath.heading_at(s)` | 累積距離を対応するレーン内距離へ変換し、`heading_theta_at()` を通じて参照方向を取得する。 |
| `angle_difference(a_rad, b_rad)` | ラジアンの符号付き角度差を $[-\pi,\pi)$ に収める。 |
| `vehicle.heading_theta` | 自車のYaw角を取得する。 |

### 5.1 計算のイメージ

次は通常ステップにおける概念コードであり、移植用の完成コードではない。設定の読み込み、終端の扱い、ログ、互換性などは実装先で統合する。

```python
from lookahead_learning.geometry import angle_difference

# 既存の進捗報酬と同じ固定参照経路への投影を再利用
projection = self.project_for_progress(vehicle.position)
s_proj = projection.route_s_m

# 投影点での目標経路の接線方向 [rad]
heading_ref = self.progress_geometry.path.heading_at(s_proj)

# 自車Yaw角との最短角度差 [rad]
heading_error = angle_difference(vehicle.heading_theta, heading_ref)

# 向き報酬（重みは実装先で検討・設定）
r_heading = -heading_weight * abs(heading_error)
```

### 5.2 既存報酬との関係

追加項として実装する場合、通常ステップでの報酬は次の形になる。

$$
r_t=r_{\mathrm{progress}}+r_{\mathrm{speed}}+r_{\mathrm{lateral}}+r_{\mathrm{prediction}}+r_{\mathrm{terminal}}+r_{\mathrm{heading}}
$$

実際の終端ステップでは既存の終端報酬の置き換え規則を維持する。実験条件で先読み誤差を無効化する場合は $r_{\mathrm{prediction}}=0$ とする。

本追加項を独立して有効・無効にできるようにし、既存設定のままでは従来と同じ挙動にする。実装先の合計報酬の内訳検証・ログ・評価出力も対応させる。対象ブランチには5項の合計が実報酬と一致することを検証する処理があるため、有効化時に新しい項を含める必要がある。

reset時・終端／時間切れステップでは、既存の通常報酬の扱いに揃えて適用を判断する（初版の推奨は追加項を適用しない）。投影が利用できない場合は実装先の既存の異常処理に従い、理由を記録する。別レーンへの暗黙のフォールバックはしない。低速を理由としたスキップは設けない。

## 6. 比較実験の考え方（実験実行の指示ではない）

向き報酬を追加するだけでなく、既存の先読み誤差ペナルティの代替となるかを確認できるようにする。

| 報酬項目 | 現状 | 向き報酬版 | 併用版 |
|---|:---:|:---:|:---:|
| 進捗報酬 | ○ | ○ | ○ |
| 速度報酬 | ○ | ○ | ○ |
| 横加速度ペナルティ | ○ | ○ | ○ |
| 先読み誤差ペナルティ | ○ | — | ○ |
| 向き報酬（今回追加） | — | ○ | ○ |
| 終端報酬 | ○ | ○ | ○ |

入力、マップ、初速、既存係数、PPOの条件は比較対象間で揃える。新しい向き報酬の重みの決定は実装先に委ねる。比較実験の実施は別途判断する。

期待する効果は、経路方向との不一致を直接評価し、不要な向きの変化を抑えること。ただし、この報酬自体は操舵変化量や将来の道路形状を評価せず、適切な事前操舵や減速を保証しない。重みが過大な場合には、旋回・復帰動作を阻害する可能性もあるため、ゴール到達、交差点通過、停止率、進捗、横ずれ、向き誤差、各報酬項の内訳を確認する。

## 7. 参照ソース

- [Roachの報酬関数：valeo_action.py](https://github.com/zhejz/carla-roach/blob/main/carla_gym/core/task_actor/ego_vehicle/reward/valeo_action.py)（`r_rotation`）
- [Roachの参照方向算出：task_vehicle.py 217–227行](https://github.com/zhejz/carla-roach/blob/main/carla_gym/core/task_actor/common/task_vehicle.py#L217-L227)（2点による方向算出）
- [MetaDrive実験環境：environment.py 134–146行](https://github.com/SeigoKaji/metadrive_rl/blob/experiment/scs-ppo-transfer/experiments/scs_transfer/environment.py#L134-L146)（`project_for_progress`）
- [MetaDrive実験環境：environment.py](https://github.com/SeigoKaji/metadrive_rl/blob/experiment/scs-ppo-transfer/experiments/scs_transfer/environment.py)（既存の報酬内訳、合計の検証、終端処理）
- [参照経路の方向：lookahead_learning/geometry.py 276–282行](https://github.com/SeigoKaji/metadrive_rl/blob/experiment/scs-ppo-transfer/lookahead_learning/geometry.py#L276-L282)（`ReferencePath.heading_at`）
- [角度差：lookahead_learning/geometry.py 811–824行](https://github.com/SeigoKaji/metadrive_rl/blob/experiment/scs-ppo-transfer/lookahead_learning/geometry.py#L811-L824)（`angle_difference`）

本資料は設計仕様であり、実装・学習による効果の検証は未実施。図は計算の考え方を示す模式図であり、実際のマップの縮尺・車線数を再現したものではない。
