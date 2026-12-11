# 静止参加者01・02・07の走行GIF

左列は直線1本の地図 `S` で、手で決めた操作を使って評価画面と参加者の配置を確認した走行である。3件とも参加者を抜き、元の車線でゴールした。右列は直線3本の地図 `SSS` で各シーンを独立に学習したPPOモデルの最終評価である。衝突の終端報酬は−20点で、3件とも最初の参加者に衝突した。右列のPPOは道路外−200点・別車線到着−200点で学習した参考記録である。

各GIFは評価と同じ走行を実時間の1倍速で再生する。画像を選ぶと原寸で開く。

| シーン | 地図 `S`・固定操作での表示確認 | 地図 `SSS`・学習済みモデルの評価 |
|---|---|---|
| 01・自車線の30 m先に停止車1台 | [![01の固定操作による走行](s-scripted/01/episode.gif)](s-scripted/01/episode.gif?raw=1) [評価記録](s-scripted/01/evaluation.json) | [![01のPPO評価](sss-ppo/01/episode.gif)](sss-ppo/01/episode.gif?raw=1) [評価記録](sss-ppo/01/evaluation.json) |
| 02・30 m先の車線外側に静止歩行者1人 | [![02の固定操作による走行](s-scripted/02/episode.gif)](s-scripted/02/episode.gif?raw=1) [評価記録](s-scripted/02/evaluation.json) | [![02のPPO評価](sss-ppo/02/episode.gif)](sss-ppo/02/episode.gif?raw=1) [評価記録](sss-ppo/02/evaluation.json) |
| 07・自車線の30 m先と隣車線の80 m先に停止車各1台 | [![07の固定操作による走行](s-scripted/07/episode.gif)](s-scripted/07/episode.gif?raw=1) [評価記録](s-scripted/07/evaluation.json) | [![07のPPO評価](sss-ppo/07/episode.gif)](sss-ppo/07/episode.gif?raw=1) [評価記録](sss-ppo/07/evaluation.json) |
