---
name: experiment-report
description: "実験ごとにログ、結果表、GIF、報酬関数の仕様と実装を照合し、条件・結果・考察・図を Excel 報告書にまとめる。本文の推敲、分析の再開、整形済み JSON からの生成にも使う。"
---

# 実験報告書を作る

実験を評価する人が、条件、結果、判断の根拠を追える下書きを返す。依頼範囲の資料と該当する版のコード・設定を読み、抽出・集計と同梱スクリプトだけを実行する。実験や学習を再実行しない。既存のフォルダー構成を守り、資料、コード、様式、既存の成果物を移動・上書きしない。

## 入力に応じて選ぶ

- **実験資料から作る、または再開する**　[実験ごとの記録と比較](references/stages.md) に従う。対象を絞り、一実験ずつ調べて記録する。全資料を会話に読み込まず、ログや CSV の抽出・集計と明細の書き出しはプログラムで行う。対象や資料が変われば、全体の比較と結論も見直す。
- **整った report.json から Excel を生成する**　分析や再作文を省き、そのまま [Excel を作って確認する](#excel-を作って確認する)。入力を作るときやエラーを直すときは [入力形式](references/input.md)、図を加えるときは [実験別の説明と図](references/input.md#実験別の説明と図) を参照する。

## 日本語の本文を書く

本文を執筆・推敲するときは、先に同梱の `writing-technical-japanese`（このファイルから見て `../writing-technical-japanese/SKILL.md`）を読み、その指示に従う。実験ごとの結果・考察、図の説明、報告書全体の要約・結論も対象とする。

数値、単位、条件、判定は資料と照合し、推敲で変えない。根拠をたどれるように出典を残す。観測事実と解釈を分け、未確認の原因を断定しない。

## Excel を作って確認する

リポジトリのルートで実行し、入力は実際のパス、出力は未使用の名前に替える。中間記録と確認画像は `.report-work/` に置く。

**図に元の GIF を付ける場合**は `--bundle` が必須。次は組み立てた入力から新規フォルダー `成果物` を作る例。フォルダーは事前に作らない。

```sh
python .github/skills/experiment-report/scripts/build_report.py .report-work/v1/report.json 成果物/報告書.xlsx --bundle
python .github/skills/experiment-report/scripts/render_workbook.py 成果物/報告書.xlsx .report-work/preview
```

**GIF を付けない場合**は Excel 単体で渡せる。GIF から切り出した PNG だけを載せる場合もこちらを使う。

```sh
python .github/skills/experiment-report/scripts/build_report.py report.json report.xlsx
python .github/skills/experiment-report/scripts/render_workbook.py report.xlsx .report-work/preview
```

ブックを開き直し、採用した実験、件数、単位、判定、出典と「未記入」の欄を照合する。印刷画像 `page-*.png` を全て開き、文字切れ、段落、表の幅、改ページ、続きの見出しと最終行、数式と図の対応を確認する。実測値と指定精度を保って修正し、再生成後は変更箇所と影響するページを再検査する。

GIF 付きはサムネイルと見出しのリンク先を確認する。Excel と `assets/` 内の掲載用 GIF だけを、配置を保ってフォルダーごと渡す。ログや分析記録は入れない。

報告書と、主要な結果・根拠箇所・未確認事項の短い説明を返す。ログや JSON 全文を繰り返さない。根拠のない欄は保留し、他の欄を仕上げる。画像だけ確認できなければ「表示未確認」と明記する。生成や不具合の解消ができないときは、完成扱いにせず原因と確認済みの内容を返す。

再現用ファイル一式の納品を依頼された場合は別の `experiment-delivery` を使う。通常、`.report-work/` は納品に含めない。
