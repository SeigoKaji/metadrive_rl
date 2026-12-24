# MetaDrive 停止車と静止歩行者の回避実験の覚え書き

## 回避走行の学習で試した4つの変更

### ① 学習手法をPPOからSACに変更

試験Dの入力と報酬を引き継ぎ、過去の走行データを繰り返し学習に使えるSACで、前方の停止車や歩行者を回避できるか試した。

### ② SACに安全上の制約を追加（SAC-Lag・段階1）

接触や道路外への逸脱を走行報酬とは別にコストとして数え、平均コストを上限以下に抑えるようにラグランジュ乗数を調整した。

### ③ SAC-Lagの入力・報酬をMetaDrive標準に変更（段階2）

先読みや経路点を含む独自の入力を標準の入力に切り替え、論文を参考に衝突後も走行を続けてコストを累積し、PID制御でラグランジュ乗数を更新した。

### ④ 著者版LPPOで安全性を優先する学習に変更

安全性と走行効率を別々の報酬で評価し、安全性を優先しながら1つのモデルで3種類の配置をまとめて学習させた。

---

## 実験条件と記録の対応

| 配置 | 前方の状況 |
| --- | --- |
| 01　停止車1台 | 自車線の30 m先に1台 |
| 02　静止歩行者1人 | 自車線の30 m先、路肩寄りに1人 |
| 07　停止車2台 | 自車線の30 m先と隣車線の80 m先に各1台 |

いずれも直線2車線の地図Sで、初速は0 km/h。①〜③では各配置を別々のモデルで学習した。④では3配置を含む複数のシーンを1つのモデルで学習した。各手法とも学習に使った固定配置で評価した。

| 項目 | 入力・報酬と学習条件 | 実験記録 |
| --- | --- | --- |
| ① SAC | 先読みと経路点を含む310次元。ラグランジュ乗数を0に固定し、試験Dの報酬で学習。 | [T06](https://github.com/SeigoKaji/metadrive_rl/blob/b4a6014e346b4321171d597824f70467f52f2984/docs/%E4%BA%A4%E9%80%9A%E5%8F%82%E5%8A%A0%E8%80%85%E3%81%AE%E8%BF%BD%E5%8A%A0%E5%AE%9F%E9%A8%93.md#L19) |
| ② SAC-Lag・段階1 | ①と同じ310次元の入力と報酬を使用。直近50走行の平均コストと上限0.1の差に応じて乗数を更新。 | [T06](https://github.com/SeigoKaji/metadrive_rl/blob/b4a6014e346b4321171d597824f70467f52f2984/docs/%E4%BA%A4%E9%80%9A%E5%8F%82%E5%8A%A0%E8%80%85%E3%81%AE%E8%BF%BD%E5%8A%A0%E5%AE%9F%E9%A8%93.md#L19) |
| ③ SAC-Lag・段階2 | 標準の259次元と標準報酬に変更。直近5走行の平均コストと上限1の差を使い、走行が終わるたびにPID制御で乗数を更新。 | [T07](https://github.com/SeigoKaji/metadrive_rl/blob/b4a6014e346b4321171d597824f70467f52f2984/docs/%E4%BA%A4%E9%80%9A%E5%8F%82%E5%8A%A0%E8%80%85%E3%81%AE%E8%BF%BD%E5%8A%A0%E5%AE%9F%E9%A8%93.md#L20) |
| ④ 著者版LPPO | 周囲240、道路端40、自車6、経路10の計296次元。安全報酬と走行報酬の初期係数を4と1に設定。 | [T11〜T13](https://github.com/SeigoKaji/metadrive_rl/blob/b4a6014e346b4321171d597824f70467f52f2984/docs/%E4%BA%A4%E9%80%9A%E5%8F%82%E5%8A%A0%E8%80%85%E3%81%AE%E8%BF%BD%E5%8A%A0%E5%AE%9F%E9%A8%93.md#L24-L26) |

### SAC-Lagの2段階で変えた条件

| 比較項目 | ② 段階1 | ③ 段階2 |
| --- | --- | --- |
| 入力 | 独自の先読み・経路点を含む | MetaDrive標準 |
| 報酬 | 進捗、目標速度との差、向き、予測位置のずれなどを評価 | 標準の進捗・速度・到着報酬などを使用 |
| 衝突時 | 走行を終了 | 走行を継続し、接触したステップごとにコストを加算 |
| 道路外に出た場合 | 走行を終了 | 走行を終了 |
| 乗数の更新 | 2,048遷移ごとに勾配上昇法で更新 | 走行ごとに比例・積分・微分（PID）制御で更新 |
| 1走行の上限 | 500ステップ | 1,500ステップ |
| 1配置の学習量 | 622,592遷移 | 500,000遷移 |

**論文に合わせた範囲**　段階2では、衝突後の走行継続、コスト上限1、PID制御による乗数更新などを[MetaDrive論文の第V-D節](https://arxiv.org/pdf/2109.12674#page=10)に合わせた。経験の保存・抽出方法には違いがある。[論文の表II](https://arxiv.org/pdf/2109.12674#page=9)では100万件のバッファから優先度付きで抽出する。今回の[段階2の設定](https://github.com/SeigoKaji/metadrive_rl/blob/b4a6014e346b4321171d597824f70467f52f2984/docs/other_participants/sac_lag_stage_differences.md#L28-L45)では50万件のバッファから一様に抽出した。

## 主な結果

**著者版LPPOで静止3配置を合同学習した条件では、総学習量1,000万ステップの最終3モデルが、いずれも3配置すべてに合格した。** 9走行すべてで接触や道路外への逸脱がなく、91〜94ステップでゴールした。指定車線での到着は0/9走行だった。

| 手法と学習条件 | 01　車1台 | 02　歩行者 | 07　車2台 | 最終評価の合格走行数 |
| --- | ---: | ---: | ---: | ---: |
| ① SAC | 0/1 | 0/1 | 0/1 | 0/3 |
| ② SAC-Lag・段階1 | 0/1 | 1/1 | 0/1 | 1/3 |
| ③ SAC-Lag・段階2 | 0/1 | 1/1 | 0/1 | 1/3 |
| ④ 著者版LPPO・静止3配置・100万ステップ | 0/3 | 2/3 | 0/3 | 2/9 |
| ④ 著者版LPPO・静止3配置・1,000万ステップ | 3/3 | 3/3 | 3/3 | 9/9 |
| ④ 著者版LPPO・全8シーン・1,000万ステップのうち静止3配置 | 2/3 | 2/3 | 2/3 | 6/9 |

- **合格条件**　配置した車両・歩行者をすべて通過し、接触も道路外への逸脱もなく制限ステップ内に到着すること。指定車線での到着と歩行者との最小間隔は別に評価した。
- **①〜③の比較**　①と②では停止車の手前で停止。③では停止車に接触後、時間切れになった。歩行者との最小間隔は②が0.493 m、③が1.241 mで、目標の0.50 m以上を満たしたのは③だった。
- **④の学習量**　学習シード0・1・2で各条件を初めから学習させた。3配置の合計が100万ステップの条件では、途中で3配置に同時合格したモデルがあったが、最終時点での同時合格は0/3モデルだった。1,000万ステップの条件では3/3モデルだった。
- **④の学習対象**　全8シーンには静止3配置に加えてカーブ3種と交差点の右左折を含む。総量が1,000万ステップでも、1シーンあたりの学習量は3配置の場合に約333万、8シーンの場合に約125万となる。8シーンすべてに同時合格した最終モデルは0/3だった。

①〜③は配置ごとに1モデルを1回ずつ、④は3モデルを各配置で1回ずつ評価した。入力、報酬、学習量、評価数が異なるため、合格件数の差を学習手法だけの効果とは判断できない。07で2台目の手前に元の車線に戻ったかどうかも、到着車線だけでは分からない。

## 照合に使った主な資料

2026年12月25日作成。GitHubの実験記録から上記4項目を抜粋した。実行端末ごとの設定や結果は未照合。

- [交通参加者の追加実験.md](https://github.com/SeigoKaji/metadrive_rl/blob/b4a6014e346b4321171d597824f70467f52f2984/docs/%E4%BA%A4%E9%80%9A%E5%8F%82%E5%8A%A0%E8%80%85%E3%81%AE%E8%BF%BD%E5%8A%A0%E5%AE%9F%E9%A8%93.md) ／ [SAC-Lagの段階別設定](https://github.com/SeigoKaji/metadrive_rl/blob/b4a6014e346b4321171d597824f70467f52f2984/docs/other_participants/sac_lag_stage_differences.md) ／ [制約付きSACの設計](https://github.com/SeigoKaji/metadrive_rl/blob/b4a6014e346b4321171d597824f70467f52f2984/docs/other_participants/sac_lag_design.md)
- [SACとSAC-Lagの学習条件](https://github.com/SeigoKaji/metadrive_rl/blob/b4a6014e346b4321171d597824f70467f52f2984/experiments/scs_transfer/train_sac_lag.py) ／ [ラグランジュ乗数の更新処理](https://github.com/SeigoKaji/metadrive_rl/blob/b4a6014e346b4321171d597824f70467f52f2984/experiments/scs_transfer/sac_lag.py)
- [著者版LPPOの学習結果](https://github.com/SeigoKaji/metadrive_rl/blob/b4a6014e346b4321171d597824f70467f52f2984/docs/other_participants/lppo_eight/results/README.md) ／ [最終走行の記録](https://github.com/SeigoKaji/metadrive_rl/blob/b4a6014e346b4321171d597824f70467f52f2984/docs/other_participants/lppo_eight/results/finals.csv) ／ [学習条件とシード別の集計](https://github.com/SeigoKaji/metadrive_rl/blob/b4a6014e346b4321171d597824f70467f52f2984/docs/other_participants/lppo_eight/results/runs.csv)
- [著者版LPPOの読み込みと設定](https://github.com/SeigoKaji/metadrive_rl/blob/b4a6014e346b4321171d597824f70467f52f2984/experiments/scs_transfer/lppo_author.py) ／ [観測・報酬とシーン切り替え](https://github.com/SeigoKaji/metadrive_rl/blob/b4a6014e346b4321171d597824f70467f52f2984/experiments/scs_transfer/lppo_scenes.py) ／ [走行の合格判定](https://github.com/SeigoKaji/metadrive_rl/blob/b4a6014e346b4321171d597824f70467f52f2984/experiments/scs_transfer/lppo_metrics.py)
