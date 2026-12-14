"""Check per-experiment records and assemble a new report package without running experiments."""

import argparse
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


SECTIONS = ("目的", "方法", "結果", "考察", "根拠")
TABLES = {"実験条件": 5, "実験結果": 6}


def unique_keys(items):
    data = {}
    for key, value in items:
        if key in data:
            raise ValueError(f"キーの重複: {key}")
        data[key] = value
    return data


def invalid_number(value):
    raise ValueError(f"JSONの数値ではありません: {value}")


def read_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"), parse_float=Decimal,
                          parse_constant=invalid_number, object_pairs_hook=unique_keys)
    except (ValueError, InvalidOperation) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path} にはJSONオブジェクトを指定")
    return data


def encode(value):
    """Emit decimals as JSON numbers. Excel precision is checked by build_report.py."""
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, list):
        return "[" + ", ".join(map(encode, value)) + "]"
    if isinstance(value, dict):
        return "{\n" + ",\n".join(encode(k) + ": " + encode(v) for k, v in value.items()) + "\n}"
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def fields(data, required, label, optional=()):
    if not isinstance(data, dict):
        raise ValueError(f"{label} にはオブジェクトを指定")
    missing = set(required) - data.keys()
    extra = data.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(f"{label} の不足項目 {sorted(missing)}、未対応項目 {sorted(extra)}")


def text(value, label):
    if not isinstance(value, str) or not value.strip() or any(c in value for c in "\r\n\t"):
        raise ValueError(f"{label} には改行のない文字列を指定")
    return value


def relative(root, name):
    name = text(name, "パス").replace("\\", "/")
    child = Path(name)
    if ":" in name or child.anchor or ".." in child.parts:
        raise ValueError(f"配下の相対パスを指定: {name}")
    result = (root / child).resolve()
    if not result.is_relative_to(root):
        raise ValueError(f"範囲外のファイル: {name}")
    return result


def fingerprint(sources, cache):
    root = Path.cwd().resolve()
    if not isinstance(sources, list) or not sources:
        raise ValueError("資料には1件以上のファイルを指定")
    paths = [relative(root, source) for source in sources]
    if len(set(paths)) != len(paths):
        raise ValueError("同じ実験に資料の重複があります")
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda p: p.as_posix()):
        if path not in cache:
            if not path.is_file():
                raise ValueError(f"資料ファイルが見つかりません: {path}")
            checksum = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    checksum.update(chunk)
            cache[path] = checksum.digest()
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0" + cache[path])
    return digest.hexdigest()


@contextmanager
def checked_image(path, info):
    with path.open("rb") as source:
        opened = os.fstat(source.fileno())
        if not os.path.samestat(info, opened) or opened.st_nlink != 1:
            raise ValueError("画像を開く前にファイルが変わりました")
        yield source


def png(work, name, target=None):
    from figures import png_path
    from PIL import Image
    try:
        path, info = png_path(work, name)
        if target is None:
            return
        with checked_image(path, info) as source, target.open("xb") as destination:
            shutil.copyfileobj(source, destination)
        with Image.open(target, formats=["PNG"]) as image:
            if image.n_frames != 1:
                raise ValueError("静止画を指定")
            image.verify()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"画像 {name} を確認できません: {exc}") from exc


def stage_gifs(gifs, folder=None):
    """Validate selected frames against the fingerprinted bytes. Copy each source once."""
    if not gifs:
        return
    from figures import gif_frame
    for index, (path, (info, expected, references)) in enumerate(gifs.items(), 1):
        try:
            with checked_image(path, info) as source:
                data = source.read()
            if hashlib.sha256(data).digest() != expected:
                raise ValueError("資料指紋の計算後にGIFが変わりました")
            for frame in sorted({item["フレーム"] for item in references}):
                gif_frame(data, frame).close()
        except (OSError, ValueError) as exc:
            raise ValueError(f"GIF {path}: {exc}") from exc
        if folder is not None:
            target = folder / "media" / f"{index:04}.gif"
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(data)
            for item in references:
                item["GIF"] = target.relative_to(folder).as_posix()


def validate(record, entry, work, cache, gifs):
    number = entry["番号"]
    fields(record, ("番号", "資料指紋", "表題", *SECTIONS, *TABLES), number, ("図",))
    text(record["表題"], "表題")
    for key in SECTIONS:
        if record[key] is not None:
            text(record[key], key)
    for key, count in TABLES.items():
        if not isinstance(record[key], list):
            raise ValueError(f"{key} には行の配列を指定")
        for i, row in enumerate(record[key], 1):
            if not isinstance(row, list) or len(row) != count or row[0] != number:
                raise ValueError(f"{key} の{i}行目は番号 {number} から始まる{count}列を指定")
            for j, value in enumerate(row):
                if value is None or (j == 2 and type(value) in (int, Decimal)):
                    continue
                if j == 2 and key == "実験結果":
                    raise ValueError(f"{key} の{i}行目の測定値は数値か null を指定")
                text(value, f"{key} の{i}行目")
    if not isinstance(record.get("図", []), list):
        raise ValueError("図には配列を指定")
    for figure in record.get("図", []):
        if isinstance(figure, dict) and "GIF" in figure:
            from figures import gif_path
            fields(figure, ("GIF", "フレーム", "説明"), "GIF")
            text(figure["説明"], "図の説明")
            name = text(figure["GIF"], "GIF")
            frame = figure["フレーム"]
            if type(frame) is not int or frame < 0:
                raise ValueError("GIFのフレームは0始まりの整数で指定")
            if name not in entry["資料"]:
                raise ValueError(f"GIFがこの実験の資料にありません: {name}")
            try:
                path, info = gif_path(Path.cwd(), name)
            except (OSError, ValueError) as exc:
                raise ValueError(f"GIF {name} を確認できません: {exc}") from exc
            _, _, references = gifs.setdefault(path, (info, cache.get(path), []))
            references.append(figure)
            continue
        kind = "画像" if isinstance(figure, dict) and "画像" in figure else "数式"
        fields(figure, (kind, "説明"), "図")
        text(figure["説明"], "図の説明")
        value = text(figure[kind], kind)
        if kind == "画像":
            png(work, value)


def inspect_plan(plan_path, keep_records):
    plan = read_json(plan_path)
    fields(plan, ("共通", "実験"), "計画")
    if not isinstance(plan["実験"], list) or not plan["実験"]:
        raise ValueError("実験には1件以上の対象を指定")
    work = plan_path.parent
    common = relative(work, plan["共通"])
    records = {common, plan_path}
    seen = set()
    cache = {}
    items = []
    gifs = {}
    for entry in plan["実験"]:
        fields(entry, ("番号", "記録", "資料"), "実験")
        number = text(entry["番号"], "番号")
        path = relative(work, entry["記録"])
        if number.strip() != number or number in seen or path in records:
            raise ValueError(f"実験番号の前後の空白、番号または記録の重複: {number} {path}")
        seen.add(number)
        records.add(path)
        try:
            stamp = fingerprint(entry["資料"], cache)
            record = None
            state = "未分析"
            if path.exists():
                record = read_json(path)
                if record.get("番号") != number:
                    raise ValueError(f"記録の番号が異なります: {path}")
                state = "変更"
                if record.get("資料指紋") == stamp:
                    validate(record, entry, work, cache, gifs)
                    state = "再利用"
        except (OSError, ValueError) as exc:
            raise ValueError(f"{number}: {exc}") from exc
        items.append((entry, state, stamp, record if keep_records else None))
    return common, items, gifs


def write_analysis(folder, index, work, entry, record):
    paragraphs = [f"# {record['番号']} {record['表題']}"]
    for key in SECTIONS:
        paragraphs.append(f"## {key}\n\n{record[key] or '未確認'}")
    for key in TABLES:
        paragraphs.append(f"## {key}（{len(record[key])}件）\n\n"
                          f"[report.json](../report.json) の「{key}」で、先頭列が「{record['番号']}」の行を参照。")
    for n, figure in enumerate(record.get("図", []), 1):
        if "GIF" in figure:
            content = f"[GIFを開く](../{figure['GIF']})　フレーム {figure['フレーム']}（0始まり）"
        elif "画像" in figure:
            target = folder / "figures" / f"{index:04}-{n:02}.png"
            target.parent.mkdir(exist_ok=True)
            png(work, figure["画像"], target)
            figure["画像"] = target.relative_to(folder).as_posix()
            content = f"![](../{figure['画像']})"
        else:
            content = f"```math\n{figure['数式']}\n```"
        paragraphs.append(f"## 図 {n}\n\n{content}\n\n{figure['説明']}")
    paragraphs.append("## 資料\n\n" + "\n".join("    " + p for p in entry["資料"]))
    paragraphs.append("資料指紋 " + record["資料指紋"])
    path = folder / "analysis" / f"{index:04}.md"
    path.write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")


def assemble(work, common, items, gifs, output):
    if output.exists() or output.is_symlink():
        raise ValueError(f"出力先には未使用のフォルダー名を指定: {output}")
    pending = [f"{e['番号']} {s}" for e, s, _, _ in items if s != "再利用"]
    if pending:
        raise ValueError("資料を確認して記録と資料指紋を更新: " + "、".join(pending))
    report = read_json(common)
    text(report.get("報告書名"), "共通の報告書名")
    if report.keys() & {*TABLES, "実験別"}:
        raise ValueError("実験条件・実験結果・実験別は共通から除き、個別の記録に指定")
    report.update({key: [] for key in (*TABLES, "実験別")})
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp) / "staged"
        (folder / "analysis").mkdir(parents=True)
        stage_gifs(gifs, folder)
        for index, (entry, _, _, record) in enumerate(items, 1):
            try:
                write_analysis(folder, index, work, entry, record)
            except ValueError as exc:
                raise ValueError(f"{entry['番号']}: {exc}") from exc
            for key in TABLES:
                report[key].extend(record.pop(key))
            del record["資料指紋"]
            report["実験別"].append(record)
        (folder / "report.json").write_text(encode(report) + "\n", encoding="utf-8")
        folder.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("status", "assemble"):
        command = commands.add_parser(name)
        command.add_argument("plan", type=Path)
        if name == "assemble":
            command.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        plan = args.plan.resolve()
        common, items, gifs = inspect_plan(plan, keep_records=args.action == "assemble")
        if args.action == "status":
            stage_gifs(gifs)
            for entry, state, stamp, _ in items:
                print(entry["番号"], state, stamp, entry["記録"], sep="\t")
        else:
            assemble(plan.parent, common, items, gifs, args.output)
            print(args.output / "report.json")
    except (OSError, ValueError, OverflowError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"処理できませんでした。{exc}\n")


if __name__ == "__main__":
    main()
