# MetaDrive 交差点実験の覚え書き

## 交差点の右左折で試した8つの変更

### ① 操舵・加減速を離散値から連続値に変更

操舵と加減速を各3段階から選ぶ方式を改め、それぞれを−1〜＋1の範囲で細かく指定できるようにした。

### ② 予測位置のずれに対する減点の重みを調整

1秒先の自車の予測位置と経路上の目標点との距離に掛ける係数を、0.1から1.0、次に0.6に変更した。

### ③ PPOのハイパーパラメータを調整

並列環境数、収集ステップ数、バッチサイズ、エポック数、学習率を変えて、交差点での走行を比較した。

### ④ 走行コースをSXSからXに変更

交差点の前後にある直線区間を外し、出発地点から旋回入口までの距離を123.6 mから45 mに短縮した。

### ⑤ 前方の経路点を入力に追加し、5点から15点に拡張

前方100 mまでの経路上の座標を入力し、自車に近い区間ほど細かく道路の形状を捉えられるように点を増やした。

### ⑥ 速度報酬を目標速度との差に基づく方式に変更

前方のカーブの曲率から目標速度を決め、実際の速度が目標を上回っても下回っても、差が大きいほど報酬を下げた。

### ⑦ 目標速度を超えたときの減点を強化

目標速度との差が同じでも、超過時の減点を不足時の1.5倍または2倍に設定した。

### ⑧ 車体と経路の向きの差に応じた報酬を追加

自車の現在位置を予定経路に投影し、投影点の接線方向と車体の向きの差に対して1ラジアンあたり0.05点を引いた。

---

## 実験条件と記録の対応

本文の8項目を、各変更を最初に試した順に並べた。

| 項目 | 補足 | 実験記録 |
| --- | --- | --- |
| ② 予測位置のずれ | 第1〜3回は1秒先の位置を使い、減点の重みを変更した。 | X01・X02 |
| ① 連続操作 | 変更前の操作は操舵3段階と加減速3段階の組み合わせで9通り。 | X03 |
| ③ PPOの学習条件 | 試験A〜Dに加え、総学習ステップ数の指定を60万と120万で比較した。 | X05・X09・X12b |
| ⑤ 経路点 | 第7回に5点を追加。第12回に15点の条件を設け、5点の条件と比較した。 | X06・X17 |
| ④ コース | SXSは直線・交差点・直線、Xは交差点のみ。 | X07 |
| ⑥ 目標速度 | Roachを参考に、経路の曲率と減速に必要な距離から目標速度を設定。目標と実速度が一致するときに速度報酬が最大になる。 | X11 |
| ⑧ 向き報酬 | 現在の車体の向きと、経路上の投影点での接線方向を比較した。 | X17 |
| ⑦ 速度超過 | 追加係数0.5で超過側の減点を不足側の1.5倍に、1.0で2倍にした。 | X19・X20・X25 |

**⑤ 経路点を5点から15点に増やした（10点追加）。** 前方100 mまでの範囲は共通。

- 当初の5点は、経路に沿って自車から5・25・50・75・100 m先に配置した。
- 変更後の15点は、5〜50 m先を5 m刻みで10点、60〜100 m先を10 m刻みで5点とした。

距離で決める経路点と、1秒先や5秒先といった時刻で予測する自車位置は別に扱う。

## 主な結果と関連する実験

- **予測位置の先読み時間と重み（X13b・X14・X14b・X22）**　1秒先、5秒先、1〜5秒先を比較。重みを0.60に固定して先読みを延ばすと停止が多発した。先読みを変えるときに重みも調整した経緯を残す。
- **現在の向き報酬（X17）**　車体が経路と同じ方向を向いていれば減点は0。左右どちらにずれても、角度差の絶対値（rad）に0.05を掛けた分を引いた。経路5点・1秒先・試験Dでは、左右別に学習した最終モデルがどちらも指定車線を維持して通過した。到着は右折のみ。比較元と初期重みも異なるため、向きの減点だけの効果は未確定。
- **目標速度の入力（X16）**　目標速度を報酬計算に使う⑥に加え、モデルに目標速度を直接与える条件も試した。最終の入口到達は3/12から6/12に増えたが、指定車線を維持した通過は両条件とも0/12だった。
- **将来の向きも採点する実験（X27）**　現在の向きを採点したX17と区別する。1〜5秒先の位置と向きの採点、横加速度への減点、上限1,000ステップを組み合わせた。右左折とも発進できず、旋回性能は評価できなかった。

ほかに、新規学習と転移・継続学習、初速、PPOとSAC、ネットワーク幅、横加速度、進捗・到着報酬、車線中央からのずれ、著者版LPPOの合同学習がある。下表で該当する条件を選べる。

## 実験一覧との照合

2026年12月25日作成　｜　[交差点実験.md](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md) に掲載された12月22日までの30件と、上記の8項目を照合。

「入口への進入」「出口の通過」「指定車線を維持した通過」「ゴール到達」を区別する。

番号のリンクからGitHubの該当行を開ける。学習途中の保存モデルを含む件数は、独立に学習したモデル数とは区別する。X21〜X23の結果は一覧の記載に基づき、手元の端末にだけある元データは未照合。実行環境ごとの実施範囲はGitHubの記録だけでは確定できない。

### 学習条件を変えた実験

| 記録 | 比較した内容 | 条件と観測結果 |
| --- | --- | --- |
| [X01](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L14) | 新規学習とカーブからの転移 | SCSで事前学習したモデルとSXSでの新規学習を、初速0・30 km/hで比較。最終の進入は新規0/4、転移3/4。通過は計0/8。学習量も異なる。 |
| [X02](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L15) | 予測位置の誤差に対する重み | 1秒先の予測誤差の重みを0.1 → 1.0 → 0.6と変更。1.0と0.6では、いずれも最終8/8走行が停止して時間切れ。 |
| [X03](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L16) | 連続操作 | 重み0.6で操舵と加減速を連続化。停止状態から発進できたが、最終8/8走行が交差点の手前で道路外へ逸脱。 |
| [X04](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L17) | PPOとSAC | SXSで同じ4条件を比較。最終のSACは全て停止して時間切れ、PPOは全て道路外へ逸脱。 |
| [X05](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L18) | PPOの設定A〜D | 並列環境数、収集ステップ数、バッチサイズ、エポック数、学習率を変更。進入は最終0/16、途中0/288。 |
| [X06](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L19) | ネットワークと経路点 | SXSの右折で隠れ層の幅64・256と経路5点の追加を比較。新規3モデルで途中を含む進入は0/57。 |
| [X07](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L20) | SXSからXへの変更 | 旋回入口までの距離を123.6 mから45 mに短縮。初速30 km/hで幅と経路点の有無を比較。途中を含む進入は0/190。 |
| [X09](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L22) | 継続・新規と学習量 | 初速0 km/hから同じ589,824遷移で継続と新規を比較。別に指定60万・120万ステップも比較。学習量を増やしても通過できず。 |
| [X10](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L23) | 横ずれなどの入力追加（報告対象外） | GitHubの記載に疑義があるため、今回の資料では実施内容や結果の根拠に使わない。 |
| [X11](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L24) | 曲率と横加速度 | Roach型の速度報酬を導入し、横加速度への減点の有無も比較。280次元で右折進入は従来0/19、Roach型は減点あり・なしとも6/19。 |
| [X12](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L25) | 進捗報酬の基準 | 走行中の車線から指定経路に基準を変更し、車線端で加点をゼロに設定。左折で車線維持進入は6/19 → 8/19。左右合計で停止したままの時間切れは5/38 → 28/38。 |
| [X12b](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L26) | PPOの設定と学習量 | 試験A・Dと指定60万・120万ステップを組み合わせた。右折D・120万では途中を含む出口通過2/37、車線維持通過0/37。 |
| [X13b](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L28) | 位置予測の先読み時間 | 従来の到着報酬で重みを0.60に固定。1秒先を5秒先または1〜5秒先に延ばすと、延長した両条件で各76/76走行が停止したまま時間切れ。 |
| [X14](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L29) | 到着報酬0点の条件 | GPUで先読み時間と重みを比較。1〜5秒先で重みを0.60 → 0.05にすると車線維持進入は0/76 → 22/76。全5条件で車線維持通過は0/380。 |
| [X14b](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L30) | 到着報酬＋10点の条件 | CPUで到着車線を問わず＋10点として再学習。全5条件で車線維持通過は0/380。GPU版とは到着報酬も異なる。 |
| [X16](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L32) | 目標速度の入力 | 現在位置の目標速度を観測に追加。最終の入口到達は3/12 → 6/12。途中を含めた車線維持通過は両条件0/228。 |
| [X17](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L33) | 経路点数と現在の向きの減点 | 固定5点・15点と向きの減点の有無を比較。5点・減点あり・1秒先・試験Dの最終モデルは左右とも指定車線を維持して通過。右折はゴール到達、左折は通過後に道路外へ逸脱。 |
| [X19](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L35) | 超過時の減点を2倍に変更 | 経路15点・向きの減点あり。車線維持通過は最終0/12 → 1/12。初期重みも異なり、追加減点だけの効果は未確定。 |
| [X20](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L36) | 別PCの基本設定 | 経路15点・向きの減点あり。左右別に学習し、左右とも到着した設定は3組。超過側と不足側を同じにした1組と超過側を1.5倍にした2組。全行程の車線維持は未確認。 |
| [X21](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L37) | 固定経路と速度報酬の重み | 経路15点、横加速度減点なし、上限500ステップ。基本設定・試験Dと重み0.1・0.3を比較。到着は試験D・0.1の左折1/8で途中逸脱あり。 |
| [X22](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L38) | 予測位置の減点を無効化 | 右折で重み0.05と0を比較。0にすると進入したが目標10.18 km/hに対し実速45.33 km/h。両条件で道路外へ逸脱。 |
| [X23](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L39) | 車線中央からのずれの減点 | 予測位置の減点を外し、右折で係数0・0.25を各3シードで比較。進入は3/3と2/3。出口通過はどちらも0/3。 |
| [X24](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L40) | 走行中の車線に基づく進捗報酬 | 基本設定で1〜5秒先・重み0.05と5秒先・重み0.02を比較。後者は左折で一度逸脱後に指定車線で到着。右折は道路外へ逸脱。 |
| [X25](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L41) | 超過係数とPPO設定 | 走行中の車線を基準に5秒先を予測。追加係数0.5・1.0と基本設定・試験A・Dを比較。試験Dはどちらの係数でも左右とも隣車線で到着。 |
| [X26](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L42) | 著者版LPPOの合同学習 | 右左折2シーンと全8シーンの合同学習を別々に実施。2シーン群では途中を含む合格が右折0/1,650、左折33/1,650。どちらの群も左右同時合格なし。 |
| [X27](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L43) | 将来の位置と向きの減点（E007） | 1〜5秒先の位置と向きを採点。経路15点、横加速度減点あり、上限1,000ステップ。左右各1走行で発進できず、進入0/2。複数の条件を同時に変更。 |

### 操舵と速度を切り分けた診断

これらは、評価時に操作方法を変えて挙動を調べた記録。制御を補助して通過した走行は、PPO単独の通過件数には含めない。

| 記録 | 比較した内容 | 条件と観測結果 |
| --- | --- | --- |
| [X08](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L21) | 発進と操作の診断 | 初速0 km/hで方策から確率的に操作を選ぶと64走行全て時間切れ。経路追従と15 km/hの速度制御を併用すると左右とも車線を維持して到着。 |
| [X13](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L27) | 横ずれ後の復帰診断 | 同じ66地点から制御方法を変更。到着はPPOだけで0/66、速度制御で2/66、経路追従も併用すると66/66。 |
| [X15](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L31) | 進入前の操舵と速度の診断 | 進入した25走行を入口30 m手前から再評価。車線維持通過はPPOのみ0件、速度のみ補助9件、操舵のみ補助5件、両方の補助22件。 |
| [X18](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/%E4%BA%A4%E5%B7%AE%E7%82%B9%E5%AE%9F%E9%A8%93.md#L34) | ペダル支援の診断 | X17の5点・減点あり・1秒先の最終4モデルに対し、入口30 m手前から速度を制御。PPOの操舵のまま車線維持通過は2/4 → 4/4。 |

## 照合に使った主な資料

[SeigoKaji/metadrive_rl](https://github.com/SeigoKaji/metadrive_rl/tree/13cf530fa6b7afbf56a691fa159972a501a284b9) の `experiment/scs-ppo-transfer` ブランチ、コミット `13cf530` を参照。

- [初期4回の実験履歴](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/metadrive_ppo_experiment_history.md) ／ [実験フォルダの記録](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/experiments/scs_transfer/README.md) ／ [第6回のPPO設定](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/round6_handoff.md)
- [第1〜11回の施策と履歴](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/MetaDrive_4%E6%89%8B%E6%B3%95%E6%AF%94%E8%BC%83_%E6%94%B9%E5%96%84%E6%96%BD%E7%AD%96%E3%81%A8%E5%AE%9F%E9%A8%93%E5%B1%A5%E6%AD%B4.md) ／ [目標速度を観測に追加した比較](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/cpu_metadrive_artifacts/round11_followup2_cpu_metadrive/report.md)
- [向き報酬の定義と投影の図](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/MetaDrive_heading_reward/MetaDrive_heading_reward.md) ／ [角度差と減点の計算](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/experiments/scs_transfer/environment.py#L144-L161)
- [経路点の実装](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/experiments/scs_transfer/run_round12_fixed_points.py) ／ [速度報酬の実装](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/experiments/scs_transfer/roach_speed.py) ／ [第12回総括](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/round12_report.html)
- [別PCでの右左折学習](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/X%E5%AD%97%E4%BA%A4%E5%B7%AE%E7%82%B9%E3%81%AE%E5%8F%B3%E5%B7%A6%E6%8A%98%E5%AD%A6%E7%BF%92.md) ／ [走行中の車線を基準にした実験](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/other_participants/policy_a.md) ／ [著者版LPPO](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/other_participants/lppo_eight/results/README.md) ／ [E007の試行記録](https://github.com/SeigoKaji/metadrive_rl/blob/13cf530fa6b7afbf56a691fa159972a501a284b9/docs/experiment-index.md)
