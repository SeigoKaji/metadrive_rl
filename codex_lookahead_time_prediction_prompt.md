# Codex実装依頼：時間指定の注視点＋等速予測位置報酬

対象：`https://github.com/SeigoKaji/metadrive_rl`
参照済みmain：`4e3fa0bca35fdd009f2d2eb467411e7820697c7a`

既存の `lookahead_learning/` を拡張し、以下の機能1・2を実装・軽量検証してください。設計の再提案だけで終わらず、コード、テスト、設定例、別PCのGitHub Copilot向け移植資料まで作成してください。

## 1. 範囲と保護

機能1＝距離指定を残し、時間T秒と現在速度で注視点を算出する。
機能2＝現在の速さ・旋回曲率を一定とするT秒先の予測自車位置と、同じT秒先の参照点とのユークリッド距離を追加報酬にする。
比較条件は「従来の距離指定」「機能1のみ」「機能1＋2」。加速度推定・加速度付き予測は今回実装しない。軌跡全体、向き、速度目標、操舵平滑化の報酬、行動補正、連続行動化、追加観測も対象外。

単一エージェントで作業し、サブエージェントに委譲しない。branch・HEAD・git statusを確認し、既存差分を保護する。参照SHAへ強制的に戻さず、実環境との差は関連箇所だけ確認する。未コミット変更、モデル、既存設定を保持し、破壊的Git操作、無断commit/push、依存更新、長時間学習をしない。

読む順序は `lookahead_learning/{adapter.py,env.py,geometry.py,checkpoint.py}` の関連関数・テスト→必要なconfig/factory/train/evaluateの接続箇所。全repo・全資料・Excel・画像・実験出力の通読は不要。

## 2. 設定

既存[lookahead]を次で拡張する。既存キー・既定動作は維持する。

```toml
[lookahead]
lookahead_time_s = 1.0
prediction_reward_enabled = false
prediction_reward_weight = 0.1
prediction_error_scale_m = 1.0
```

- time省略は従来のlookahead_m。指定時は時間優先でlookahead_mを使わない。優先順位を設定例・ログへ明記する。
- time/scaleは正の有限値、weightは0以上の有限値、enabledは厳密なbool。boolの数値混入、NaN/Inf、未知キーを拒否する。
- enabled省略はfalse。実効On＝enabledかつweight>0。実効Onには時間指定を必須とする。
- Off/weight=0は新項を計算・加算せず、新項のためだけの追加host APIを要求しない。
- T=1秒、weight=0.1、scale=1mは検証用初期値であり、最適値ではない。

## 3. 機能1：参照点

P(S)は既存の目標車線中心線、S_projは自車基準点の投影位置、vは平面速度の大きさ[m/s]。

```text
L = v * T
q = P(S_proj + L)
```

基準点は既存previewと同じ車体中心。後輪中心へ変更しない。hostソースで速度の意味・単位を確認し、km/hや正規化観測値を直接使わない。速度の大きさと後退判定用の符号付き前進速度を区別する。

既存の固定参照経路・開始車線・投影・後退/前方/境界判定を再利用する。幾何計算へ可変Lを渡し、経路探索を作り直さない。Lの最小/最大距離を勝手に設けず、終端clamp・経路外挿・別車線への置換をしない。停止時L=0等で前方判定を満たさなければ既存invalid表現とする。

raw観測D＋既存注視点3次元を維持する。正規化・クリップ・invalid表現は変更しない。時間指定で座標が正規化範囲を超える場合は飽和率を記録し、T/L/正規化式を自動変更しない。報酬には未クリップ座標を使う。

## 4. 機能2：この式・時刻で実装する

### 共通起点

行動後post=s_(k+1)を予測起点とする。pre=s_kは曲率推定だけに使う。

```text
dt = physics_world_step_size * decision_repeat
予測対象時刻 = postの時刻 + T
```

参照点q、開始位置p、向きpsi、未来の一定速度vはすべてpostから取る。qは機能1で算出したpostの注視点を再利用する。preの注視点とpost起点の予測を比較しない。既存PP/横加速度報酬の時刻契約は変更しない。

未来の実測値を待たず、このstepで報酬を返す。仮想的な追加env.step、将来のPPO行動予測、rolloutの書換えはしない。

### 曲率推定

前の設計の「向きの変化量÷移動距離」を次で具体化する。

```text
dpsi = wrap_to_pi(psi_post - psi_pre)
ds_hist = 0.5 * (v_pre + v_post) * dt
kappa_hat = dpsi / ds_hist
```

ds_histは直近移動距離の台形近似。2時点の速度は過去区間の距離推定だけに使い、加速度は計算しない。未来はv_postとkappa_hatを一定とする。経路曲率、PP目標曲率、操舵からの自転車モデルへ置換しない。平滑化フィルタや曲率クリップも追加しない。

### 予測位置・報酬

```text
p = p_post
psi = psi_post
D = v_post * T
alpha = kappa_hat * D

x_local = D * sinc(alpha)
y_local = D * cosc(alpha)
sinc(a) = sin(a) / a
cosc(a) = (1 - cos(a)) / a
p_hat = p + R(psi) @ [x_local, y_local]

e_pos_m = norm(p_hat - q_post)
r_prediction = -prediction_reward_weight * dt * e_pos_m / prediction_error_scale_m
r_total = 既存wrapperが返していた報酬 + r_prediction
```

Rは2次元回転行列。x前方、y左向き、正の曲率は左旋回。a≈0では級数等でsinc(0)=1、cosc(0)=0を安定に評価する。NumPyのsincはπを含む別定義なのでそのまま代用しない。

横滑りを無視して車体の向きを進行方向とみなす近似である。ユークリッド距離を二乗/Huber/横方向誤差のみ/改善量へ変えず、報酬clampや正のボーナスを加えない。掛けるのはTではなくdt。正規化・クリップ済み観測から距離を計算しない。

新項は速度維持・事前減速・ふらつき抑制・最適方策不変性を保証しない。既存の進捗、車線維持、終了ペナルティは残す。停止や低速化で新項を避ける挙動は評価対象とし、今回別の対策報酬を追加しない。

## 5. 無効条件・動作互換

- resetでは報酬なし。episodeを跨いで履歴を使わない。最初のstepでもpre/postが有効なら計算できる。
- preview無効、履歴不足、後退、v_post<=0.1m/s、ds_hist<=1e-4mでは新項0＋理由を記録する。閾値は名前付き内部定数とし、参照距離の下限に転用しない。推定不能を曲率0と偽装しない。
- 予測のみ無効でも、有効な注視点観測のbフラグを0にしない。
- terminated/truncatedのstepは新項0。terminal状態と自動reset後の状態を混ぜない。
- 必須API/単位の未確認、非有限値などの契約違反は明示的エラーとし、通常の低速・幾何無効と区別する。例外を広く握りつぶさない。
- hostのstep/resetは既存wrapperチェーンを通じて各1回。MetaDrive本体、SB3、Action、raw観測、host報酬/終了条件を変更しない。
- 既存LookaheadEnvへ統合し、二重wrapper、D+6、二重加算を禁止する。Dは実環境から取得し、259/262/265を固定しない。
- 新項Off/weight=0は同一action列で機能1のみと同じ観測・報酬・終了・乱数消費。時間省略＋新項Offは従来の距離指定と同じ動作。

## 6. コード・ログ・モデル互換

数式は原則 `lookahead_learning/prediction.py` 一つへまとめ、MetaDrive/SB3/移植元rootに依存させない。既存adapter/env/geometry/checkpointへ小さく接続する。新runner、独自学習ループ、汎用フレームワークは作らない。

既存lookahead_configの受け渡しとmetadata helperを使う。hostの許可キー/辞書再構築で新キーを落とさない。既存接続で動けばroot変更なし。必要時だけconfig・保存・ログ接続を最小変更し、移植必須箇所として記録する。r_totalをinfoだけでなく、実際の返却rewardとMonitor集計へ反映する。

checkpoint schemaを更新する。旧schemaを「距離指定・新項Off」と解釈して互換を維持し、次元が同じでも時間/距離、T、実効報酬設定の不一致を拒否する。時間指定中の未使用lookahead_m等は実効設定と区別する。未知schemaを拒否し、旧ZIPを書き換えず、sidecar管理は増やさない。

既存info/stepログへT、実効L、起点時刻、q_post、p_hat、dpsi、ds_hist、kappa_hat、未正規化誤差、r_prediction、有効性/理由を追加する。episodeでは新項合計・評価/無効時間・観測飽和率を記録する。既存qがpreを意味する場合は上書きせず、prediction_goal_xy等で区別する。ログから報酬を再計算できるようにする。

既存評価出力・GIF等を維持し、新しい大型レポート/動画基盤は作らない。速度・進捗・成功率・横ずれ・操舵変化量・予測有効率も確認できる形にし、定義の異なるr_totalだけで条件を比較しない。

## 7. 設定例と検証

移植フォルダ内に通常train/evaluateで使える「時間指定のみ」「時間指定＋予測報酬」の設定例を置く。既存official_start_lane_return_lookahead.tomlを基準に同一T・学習/環境条件とし、PPはweight=0、既存横加速度報酬はOff。元設定を上書きせず、既存CLIで受理される設定形式・実行コマンドを確認する。独自の設定継承は作らない。

既存テスト方式で、少なくとも次を確認する。

1. 旧距離指定の回帰、v=10/T=1でL=10m、停止/後退/終端超過、観測飽和と未クリップ報酬の分離。
2. 直線中心で誤差0、平行に1mずれた直進で誤差1m。w=0.1/dt=0.1/scale=1なら報酬-0.01。
3. 一定曲率円弧、左右対称、曲率0近傍、headingの±π跨ぎ、車体中心基準。
4. pre/postの注視点が異なる例でpostを使用。履歴リセット、低速、無効参照、terminal/truncated、非有限値。
5. Off/weight=0同値、単一加算、Monitor合計、D+3、予測無効でも有効preview維持。
6. 旧モデル互換、同一次元の異なる時間/距離設定を拒否、新キーが通常train/evaluate/factory/workerまで保持されること。
7. 移植対象だけを一時コピーし、元rootとMetaDrive/SB3なしで設定・純粋関数テストが成立すること。fake hostテストは必要なGymnasium/NumPyを使用可。

関連テスト、CLI/設定読込、可能なら少数stepの実環境smoke testまで実行する。依存/描画不足は未検証と明記し、長時間学習・無断assets downloadはしない。

## 8. 別PCのCopilotへの移植を最小化する

移植単位は既存の `lookahead_learning/` 一つを基本とする。rootのtrain/evaluate/start_lane_env等を丸ごとコピーせず、移植先固有の観測・報酬・開始車線参照を保つ。既存lookaheadがあれば差分更新、なければ必要な初回接続だけ行えるようにする。

`PORTABLE_FILES.txt` に実行依存、必要テスト、設定例、最小文書を相対パスで列挙し、このファイル群を同じ構造で渡せば移植可能にする。モデル・動画・Excel・画像・無関係なレポートを含めない。パッケージ内importを含む依存閉包を検証する。

文書は既存移植資料を再利用・更新し、説明を複製しない。

- 短い日本語仕様書：式、時刻、単位、仮定、マスク、設定、限界。
- 既存docs/copilot_porting_prompt.md：最初に読む1本。変更ファイル/関数、host接続点、必要時だけ読む仕様節、最小検証を記載する。数式の再設計や全コード通読はさせない。
- 既存README：コピー対象・実行例、導入/更新用と今回差分の撤去/復元用の貼付プロンプト。単に「別ファイルを読め」ではなく、保護範囲・実行内容・検証・復元範囲も短く記載する。

移植用コードは `incoming/lookahead_learning/` 等へ一時配置してから比較する運用にする。Copilotの比較・バックアップ前に稼働中フォルダを上書きさせない。既存資料の直接上書きを促す記述も整合させる。

Copilot向けには以下を明記する。

- 実接続から未導入/既存版/独自改変/適用済みを判定し、不足差分だけ適用する。フォルダの存在だけで判定しない。
- 変更予定ファイルと未コミット差分をバックアップし、host adapterを丸ごと上書きしない。認証・共有設定・無関係なファイルを変えない。
- 同梱コードを再実装せず、二重wrapper/観測/報酬追加を防ぐ。host固有変更は小さな接続箇所へ限定する。
- 元GitHub/元チャット/移植元root全体を読まなくてよい。指定文書→関連シンボル/差分の順に必要箇所だけ読む。
- 適用済みなら検証のみ。契約不明なら推測せず、その接続だけ保留して根拠を報告する。
- 撤去は今回の差分だけ。元からあるlookaheadや利用者の後続変更を削除せず、競合時にバックアップを無条件復元しない。

完了時は変更ファイル、3条件の実行方法、テスト結果/未検証事項、移植対象・移植先で最初に貼る文面、バックアップと戻し方を簡潔に報告する。未確認の学習改善や別PC移植を検証済みと書かない。
