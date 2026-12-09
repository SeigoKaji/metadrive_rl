# docs の置き方

docs には、実験をまとめた資料だけを置く。走行GIFの一覧や走行記録などの生データは、Gitで管理しない。

## 最初に読む資料

- [他の道路参加者の導入：現状と次の作業](other_participants/README.md)（2026年12月9日）
- [X字交差点の右左折学習](X字交差点の右左折学習.md)（Round 13まで）
- [Round 12 総括](round12_report.html)

## Gitで管理するもの

- 報告書と解説（`.md`、`.html`）
- 集計表（`.csv`）と、学習の再現に要る設定・要約（`effective_config.json`、`training_summary.json`、`initialization.json` など）
- 小さな図（`.png`）
- 報告書から参照する代表的な走行の動画（`.mp4`）。GIFは同じ解像度のMP4に変換して置く。容量はGIFの約50分の1になる。

## Gitで管理しないもの

`.gitignore` で除外している。

- 走行GIF（`docs/**/*.gif`）と、GIFを並べただけのギャラリーページ
- ステップごとの走行記録（`*.jsonl.gz`）
- 学習済みモデルや結果一式のZIP（`docs/*_artifacts/**/*.zip`）
- 評価ごとの `result.json` と、保存時点ごとのJSON

2026年12月9日の整理で、これらを `archive/docs/` に移した。`archive/` は、整理をしたPC（会社PC）にだけ残っている。報告書の中で、外したファイルへのリンクは「（Git管理外）」と書いた文字に置き換えた。

## 新しい実験の結果を置くとき

1. 結論と数値を報告書にまとめる。
2. 報告書で見せる走行だけを選び、MP4に変換して置く。変換例は次のとおり。

   ```bash
   ffmpeg -i episode.gif -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" \
     -c:v libx264 -pix_fmt yuv420p -crf 26 -preset slow -movflags +faststart -an episode.mp4
   ```

3. HTMLでは `<video src="episode.mp4" autoplay loop muted playsinline></video>` で埋め込む。
4. GIFの一覧、走行記録、モデルは `outputs/`（Git管理外）に置いたままにする。
