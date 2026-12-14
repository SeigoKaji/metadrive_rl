# 納品リストの作り方

リポジトリ直下を起点に、UTF-8 の `.report-work/delivery.json` を用意する。既存の記録を残す場合は別名を選ぶ。`files` はファイルごとの相対パスをキー、確認したファイルの SHA-256 を値とするオブジェクト。1 件以上を指定する。

## 版の照合と記録

実行記録にあるコミット、未コミットの変更、実効設定、データやモデルの識別子と照らす。Git の管理外の入力や、実体の代わりにポインターが置かれたモデルにも注意する。今あるファイルのハッシュだけでは実験時の版を証明できない。ファイルを選んだ理由と不足は分析記録や返答に残し、納品フォルダーに確認用の一覧やログを加えない。

次は確認したファイルからリストを作る例。対象は実物に置き換える。パスは大文字・小文字まで原本に合わせる。リポジトリ内の通常ファイルと作業フォルダーであることを先に確かめる。

```python
import hashlib
import json
from pathlib import Path

paths = ["src/evaluate.py", "src/env.py", "configs/eval.yaml", "requirements.lock"]
files = {}
for name in paths:
    digest = hashlib.sha256()
    with Path(name).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    files[name] = digest.hexdigest()

work = Path(".report-work")
work.mkdir(exist_ok=True)
with (work / "delivery.json").open("x", encoding="utf-8") as output:
    json.dump({"files": files}, output, ensure_ascii=False, indent=2)
```

## 検査の範囲

- パスは `/` 区切り。絶対パス、`..`、ワイルドカード、フォルダー単位の指定、リンクやジャンクションは使えない。ファイル名が大文字・小文字や Unicode の正規化だけで異なるときも一緒にコピーできない。
- `.report-work`、`.git`、`.env`、秘密鍵、ログなどの代表的な名前はスクリプトでも除外する。任意の名前で保存した秘密情報、設定内の認証情報、配布権、依存の不足はこの検査で判別できない。選定時に内容と参照関係を確認する。
- 出力先には、既存のローカルフォルダーの下にある未使用の名前を指定する。リポジトリ内の出力や既存フォルダーへの追加はできない。コピー中は元ファイルや作業場所を変更しない。
- 一覧表示は元ファイルの SHA-256 を照合する。`--copy` はコピーした各ファイルの内容と相対パスを一覧と照合し、検査後に指定のフォルダー名にする。変更や欠落を検出したら、該当する版とリストの根拠を確認する。
