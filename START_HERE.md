# 会社のプロジェクトに実験管理用のスキルを導入する

**会社のプロジェクトに ZIP を直接展開しない。** `copilot-experiment-kit.zip` はプロジェクトの外にある空のフォルダーに展開する。

- **コピー元**は、このファイルと `.github/`、`docs/` がある `copilot-experiment-kit/`。
- **導入先**は、会社で使っているプロジェクトのルート。社内の規約と既存の配置を優先する。

## GitHub Copilot に頼む場合

導入先を開き、`<コピー元>` を実際のパスに替えて依頼する。社内で Copilot が使えない場合やコピー元を参照できない場合は、下の手順を手動で行う。

```text
<コピー元>/START_HERE.md に従い、開いている会社のプロジェクトに4つのスキルと文書を導入してください。
既存の規約と記録を守り、不足分だけ追加してください。競合する箇所は変更せず、差分案を示してください。
学習・評価や実験登録はせず、追加したパス、保留した箇所、確認結果を教えてください。
```

## 導入手順（手動でも同じ）

初回も再導入時も、先にコピー元と導入先を比較する。既存のファイルやフォルダーは置き換えず、不足分だけを追加する。学習・評価、報告書の作成、外部への送信は行わない。

1. **スキル**　導入先の `.github/skills/` に、下表の未導入のフォルダーを中身ごとコピーする。別の場所も含め、同名のフォルダーや同じ `name` のスキルがあればコピーせず、必要な差分を提案する。
2. **文書**　導入先の `docs/` に[プロジェクト構成](docs/project-structure.md)、[実験ガイド](docs/experiment-guide.md)、[空の索引テンプレート](docs/experiment-index.template.md)の不足分をコピーする。
3. **実験索引**　別名・別形式でも既存の索引を使う。導入時に索引を重複して作ったり、既存の表を作り直したり、新しい表を足したりしない。**索引がない場合だけ**、空のテンプレートを `docs/experiment-index.md` としてコピーする。自宅の実験索引は ZIP に含まれない。ガイドの例も登録しない。
4. **共通指示**　[Copilot の共通指示](.github/copilot-instructions.md)を同じ相対パスに置く。既にある場合は社内の指示と矛盾しない不足分だけを追記し、再導入時に同じ指示を重ねない。索引や出力先が異なる場合は資料を動かさず、導入する指示・スキル・文書の参照先を実際の配置に合わせる。
5. **Git の除外設定**　報告の作業先 `.report-work/<番号>/` と保存先 `reports/<番号>_<題名>/` を下記のコマンドで確認する。ローカル専用の場合に限り、規約に従ってルートの `.gitignore` に `/.report-work/` と `/reports/` の不足分を1行ずつ追記する。追跡中のファイルや共有の保存先は変更せず、別の保存先を選ぶ。

後日、試行を登録するときに既存の索引に必要な欄がなければ、社内規約で許される範囲で不足分を補足する。別表が必要で追加が許されている場合は、テンプレートの「追加実験・試行」の見出しと空の表を一度だけ追加する。

| スキル名 | 用途 |
| --- | --- |
| [experiment-management](.github/skills/experiment-management/SKILL.md) | 実験の計画と試行の記録 |
| [experiment-report](.github/skills/experiment-report/SKILL.md) | 資料の照合と Excel 報告書の作成 |
| [writing-technical-japanese](.github/skills/writing-technical-japanese/SKILL.md) | 日本語の執筆と推敲 |
| [experiment-delivery](.github/skills/experiment-delivery/SKILL.md) | 再現に必要なファイルの選定とコピー |

## 導入先で確認する（サインイン不要）

- **導入先**で4件の `SKILL.md` を開き、冒頭の `name` と表の名前を照合する。標準の場所は `.github/skills/<スキル名>/`。既存スキルが別の場所にある場合はそのパスを使う。参照する文書、スクリプト、報告書用の `assets/template.xlsx` もコピー元と見比べる。
- 共通指示から実験ガイドと構成の説明を開き、索引のパスをたどる。新しい索引は「追加実験・試行」が空で、既存の索引は過去の行が残っていることを確認する。
- Git を使う場合は導入先のルートで次を実行する。標準の配置なら、1行目の出力はなく、2行目には指定した2つのパスが表示される。確認用のファイルは作られない。

```sh
git ls-files -- .report-work/ reports/
git check-ignore .report-work/check reports/check
```

Copilot を使える環境では、新しいセッションで上の4件を認識するか別途確認する。VS Code ではチャットの `/`、Copilot CLI では導入先で `copilot skill list` を実行したときの `Project skills` を見る。

## Excel 報告書を作るとき

Python 3.10 以上、openpyxl 3.1 以上、Pillow を用意する。数式を図にする場合は Matplotlib と NumPy、印刷イメージを確認する場合は LibreOffice と Poppler を使う。
