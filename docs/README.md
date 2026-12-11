# 共有資料

`docs/` には、プロジェクトの経緯を知らない人にもそのまま渡せる資料を置く。報酬関数なら式・単位・適用条件、実験報告なら測定条件・結果・限界、再現手順なら実行方法と期待する結果を示す。実験の不成功も、条件と結果が確かなら報告に含める。

文献調査、設計案、議論で採用・却下した理由は[作業ノート](../notes/README.md)に残す。ノートの内容を検証したら、共有に必要な部分を該当する仕様書や報告書に反映する。

## 最初に読む資料

- [指定経路に沿った進捗報酬の定義と計算例](route_progress_reward/reward_explanation.md)
- [静止した道路参加者の配置と実験結果](other_participants/README.md)
- [Zhangらの回避経路生成と方針BのPPO学習](other_participants/zhang_planning.md)
- [交差点の走行実験ダッシュボード](experiment_dashboard.html)
- [X字交差点の右左折学習](X字交差点の右左折学習.md)（Round 13まで）
- [Round 12 総括](round12_report.html)

## 新しい共有資料に添えるもの

- 報告書と解説（`.md`、`.html`）
- 集計表（`.csv`）と、学習の再現に要る設定・要約（`effective_config.json`、`training_summary.json`、`initialization.json` など）
- 小さな図（`.png`）
- 報告書から参照する代表的な走行の動画（`.mp4`）。GIFから同じ解像度のMP4に変換する例を下に示す。

## 実験を行ったPCに保存するもの

- 走行GIF（`docs/**/*.gif`）と、GIFを並べただけのギャラリーページ
- ステップごとの走行記録（`*.jsonl.gz`）
- 学習済みモデルや結果一式のZIP（`docs/*_artifacts/**/*.zip`）
- 評価ごとの `result.json` と、保存時点ごとのJSON

2026年12月9日の整理では、一部の生データを会社PCの `archive/docs/` に移し、報告書の該当箇所に「Git管理外」と記した。過去の配布資料には、[方針Aの走行GIF一覧](other_participants/policy_a_gifs/README.md)のようにGitで管理している例もある。新規のGIF・走行記録・ZIPを除外するパターンは[.gitignore](../.gitignore)で確認できる。

## 新しい実験の結果を置くとき

1. 結論と数値を報告書にまとめる。
2. 報告書で見せる走行だけを選び、MP4に変換して置く。変換例は次のとおり。

   ```bash
   ffmpeg -i episode.gif -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" \
     -c:v libx264 -pix_fmt yuv420p -crf 26 -preset slow -movflags +faststart -an episode.mp4
   ```

3. HTMLでは `<video src="episode.mp4" autoplay loop muted playsinline></video>` で埋め込む。
4. GIFの一覧、走行記録、モデルは `outputs/`（Git管理外）に置いたままにする。
