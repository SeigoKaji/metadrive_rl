"""Fill the bundled 11-sheet report from UTF-8 JSON. Run from any directory."""

import argparse
from copy import copy
from datetime import date
from decimal import Decimal, InvalidOperation
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from openpyxl import load_workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

import layout


TEMPLATE = Path(__file__).resolve().parents[1] / "assets/template.xlsx"
SHEETS = ("表紙", "変更履歴", "要約", "目的", "1.1 ソースコードの構成",
          "1.2 ソースコードの実行方法", "2.1 実験概要", "2.2 実験条件",
          "2.3 実験結果", "2.4 考察・結論", "付録")
SECTIONS = {"要約": 2, "目的": 3, "構成": 4, "実行方法": 5, "実験概要": 6,
            "考察・結論": 9, "付録": 10}
AREAS = ("D5:AJ12", "D15:AJ22", "D25:AJ32")
# Sheet index, first data row, last data row, column types. Only notes may wrap.
TABLES = {
    "変更履歴": (1, 3, 12, ("版", "日付", "備考", "変更箇所", "作成者")),
    "実験条件": (7, 4, 21, ("番号", "項目", "設定値", "単位", "備考")),
    "実験結果": (8, 4, 21, ("番号", "評価項目", "測定値", "単位", "判定", "備考")),
}


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"キーの重複: {key}")
        obj[key] = value
    return obj


def text(value, label):
    if (not isinstance(value, str) or not value.strip() or len(value) > 32767
            or any(c in value for c in "\r\n\t") or ILLEGAL_CHARACTERS_RE.search(value)):
        raise ValueError(f"{label} は改行のない文字列を指定")
    return value


def day(value, label):
    try:
        parsed = date.fromisoformat(value)
        if value != parsed.isoformat() or parsed.year < 1900:
            raise ValueError
        return parsed
    except (TypeError, ValueError):
        raise ValueError(f"{label} は YYYY-MM-DD で指定") from None


def put(cell, value):
    cell.value = value
    if isinstance(value, str):
        cell.data_type = "s"  # Treat leading '=' and Excel error literals as text.


def cover(ws, data):
    title = text(data.get("報告書名"), "報告書名")
    end = layout._cut(title, 40, 40)
    if not end or layout._units(title[end:]) > 40:
        raise ValueError("報告書名が表紙の2行に収まらない。全角40字以内を目安に短くする")
    put(ws["M9"], title[:end])
    if end < len(title):
        ws["M10"].font = copy(ws["M9"].font)
        ws["M10"].alignment = copy(ws["M9"].alignment)
        ws.row_dimensions[10].height = ws.row_dimensions[9].height
        put(ws["M10"], title[end:])
    version = data.get("版")
    if version is not None and layout._units(text(version, "版")) > 40:
        raise ValueError("版が表紙の幅を超えている")
    put(ws["M14"], f"ver. {version}" if version is not None else None)
    updated = data.get("更新日")
    put(ws["M16"], f"Last update: {day(updated, '更新日'):%Y/%m/%d}" if updated is not None else None)


def table_value(kind, value, label):
    if kind == "日付":
        return day(value, label)
    if kind == "番号" and type(value) is int:
        return str(value)
    if kind in ("測定値", "設定値") and type(value) in (Decimal, float, int):
        # Compare the original JSON number to Excel's 15-digit representation.
        # Nonzero input cells also have a narrower range than formula results.
        exact = Decimal(str(value))
        if (not exact.is_finite()
                or (exact and not Decimal("2.2251e-308") <= exact.copy_abs() <= Decimal("9.99999999999999e307"))
                or Decimal(format(float(exact), ".15g")) != exact):
            raise ValueError(f"{label} はExcelに保存可能な有効数字15桁以内の数値を指定")
        return value if type(value) is int else float(exact)
    if kind == "測定値":
        raise ValueError(f"{label} の測定値は数値または null を指定。単位は別の列に書く")
    return text(value, label)


def fill_table(ws, rows, first, last, kinds, missing):
    if not isinstance(rows, list):
        raise ValueError(f"{ws.title} は行の配列を指定")
    limit = last if ws.title == "変更履歴" else 1_048_576
    end = first + len(rows) - 1
    if end > limit:
        raise ValueError(f"{ws.title} は最大{limit - first + 1}行")
    # Extend only the two detail tables, before any note wraps or changes height.
    for i in range(last + 1, end + 1):
        ws.row_dimensions[i].height = layout._height(ws, last)
        for j in range(1, len(kinds) + 1):
            ws.cell(i, j)._style = copy(ws.cell(last, j)._style)
    for i, row in enumerate(rows, first):
        if not isinstance(row, list) or len(row) != len(kinds):
            raise ValueError(f"{ws.title} の{i}行目は{len(kinds)}列の配列を指定")
        for j, (kind, value) in enumerate(zip(kinds, row), 1):
            cell = ws.cell(i, j)
            label = f"{ws.title}!{cell.coordinate}"
            if cell.value is not None:
                raise ValueError(f"{label} は記入済み。同梱の空様式を使用する")
            if value is None:
                missing.append(label)
                continue
            put(cell, table_value(kind, value, label))
            if kind == "備考":
                capacity = layout._metrics(cell, layout._width(ws, j))[0]
                if layout._units(value) > capacity:
                    align = copy(cell.alignment)
                    align.wrap_text = True
                    cell.alignment = align
                    height = 21 * layout._wrapped_lines(value, capacity * 0.9) + 4
                    if height > 409:
                        raise ValueError(f"{label} が長すぎる。要点だけにし、詳細を付録に移す")
                    ws.row_dimensions[i].height = max(layout._height(ws, i), height)

    # Preserve the template's normal settings. Let tall tables flow onto further
    # A4 pages, without shrinking the type or printing pages of blank rows.
    printable = 297 * 72 / 25.4 - (ws.page_margins.top + ws.page_margins.bottom) * 72
    if end > last or sum(layout._height(ws, i) for i in range(1, last + 1)) > printable:
        ws.page_setup.fitToHeight = 0
        ws.print_title_rows = f"1:{first - 1}"
        ws.print_area = f"A1:{chr(64 + len(kinds))}{end}"


def paragraph(ws, area, value, label, paragraphs, missing):
    if value is None:
        missing.append(label)
        return
    try:
        layout.write_grid(ws, area, text(value, "本文"))
    except ValueError as exc:
        raise ValueError(f"{label} ({ws.title}!{area}): {exc}") from exc
    paragraphs.append((ws.title, area, value))


def add_experiments(book, experiments, source_dir, paragraphs, missing, gif_assets):
    if not isinstance(experiments, list):
        raise ValueError("実験別 は実験ごとの配列を指定")
    fields = ("目的", "方法", "結果", "考察", "根拠")
    required = {"番号", "表題", *fields}
    seen = set()
    # Copy the empty overview before filling the shared narrative.
    overview = book["2.1 実験概要"]
    for i, item in enumerate(experiments, 1):
        label = f"実験別の{i}件目"
        if not isinstance(item, dict):
            raise ValueError(f"{label} はオブジェクトを指定")
        unknown = item.keys() - required - {"図"}
        if unknown:
            raise ValueError(f"{label} の未対応のキー: {', '.join(sorted(unknown))}")
        absent = required - item.keys()
        if absent:
            raise ValueError(f"{label} の項目が不足: {', '.join(sorted(absent))}")
        number = text(item["番号"], f"{label} の番号")
        if number != number.strip() or layout._units(number) > 11:
            raise ValueError(f"{label} の番号は前後に空白のない半角換算11字以内を指定")
        if number in seen:
            raise ValueError(f"{label} の番号が重複: {number}")
        seen.add(number)
        title = text(item["表題"], f"{label} の表題")
        prefix = f"3.{i}"
        ws = book.copy_worksheet(overview)
        ws.title = f"{prefix} 実験別"
        ws.print_area = "A1:AL33"
        ws.sheet_view.showGridLines = False
        ws["B2"].value = None
        ws["B3"]._style = copy(overview["B2"]._style)
        ws.row_dimensions[3].height = overview.row_dimensions[2].height
        paragraph(ws, "B2:AL3", f"{prefix}　{number}　{title}", f"{number} の表題", paragraphs, missing)
        if not ws["B3"].value:
            ws.row_dimensions[3].height = overview.row_dimensions[3].height
        for row in (14, 24):
            ws[f"C{row}"].value = None
            ws[f"C{row}"]._style = copy(overview["C5"]._style)
            ws.row_dimensions[row].height = overview.row_dimensions[5].height
        # Measure each paragraph in the same five blank grid rows. Reserve up
        # to four gaps between headings, giving the full text priority.
        blocks = []
        for field in fields:
            if item[field] is None:
                missing.append(f"{number} の{field}")
                blocks.append([])
                continue
            try:
                layout.write_grid(ws, "D5:AJ9", text(item[field], "本文"))
            except ValueError as exc:
                raise ValueError(f"{number} の{field}（最大5行）: {exc}") from exc
            cells = [c for (c,) in ws["D5:D9"] if c.value is not None]
            blocks.append([c.value for c in cells])
            for c in cells:
                c.value = None
        gaps = 25 - sum(map(len, blocks))
        row = 4
        for n, (field, lines) in enumerate(zip(fields, blocks), 1):
            heading = ws[f"C{row}"]
            heading._style = copy(overview["C4"]._style)
            ws.row_dimensions[row].height = overview.row_dimensions[4].height
            put(heading, f"{prefix}.{n}　{field}")
            for j, line in enumerate(lines, row + 1):
                put(ws[f"D{j}"], line)
            if lines:
                paragraphs.append((ws.title, f"D{row + 1}:AJ{row + len(lines)}", item[field]))
            row += 1 + len(lines) + (n <= gaps)
        figures = item.get("図", [])
        if not isinstance(figures, list):
            raise ValueError(f"{number} の図は配列を指定")
        if figures:
            if source_dir is None:
                raise ValueError(f"{number} の図に必要な入力JSONのフォルダーが未指定")
            try:
                from figures import add_figures
                add_figures(book, prefix, number, figures, source_dir, gif_assets)
            except ImportError as exc:
                raise ValueError(f"{number} の図に必要なモジュールがない: {exc}") from exc
            except ValueError as exc:
                raise ValueError(f"{number} の図: {exc}") from exc
    if experiments:
        book.move_sheet("付録", offset=len(book.sheetnames) - len(SHEETS))


def build(data, source_dir=None, gif_assets=None):
    if not isinstance(data, dict):
        raise ValueError("入力はJSONオブジェクトを指定")
    keys = ["報告書名", "版", "更新日", *SECTIONS, *TABLES]
    unknown = data.keys() - set(keys) - {"実験別"}
    if unknown:
        raise ValueError(f"未対応のキー: {', '.join(sorted(unknown))}")
    original = load_workbook(TEMPLATE, rich_text=True)
    book = load_workbook(TEMPLATE, rich_text=True)
    if tuple(book.sheetnames) != SHEETS or book["表紙"]["M9"].value != "［報告書名］":
        raise ValueError("同梱の11シートの空様式を使用する")
    cover(book["表紙"], data)
    missing = [key for key in keys if data.get(key) is None]
    paragraphs = []
    add_experiments(book, data.get("実験別", []), source_dir, paragraphs, missing, gif_assets)
    for key, index in SECTIONS.items():
        parts = data.get(key)
        if parts is None:
            continue
        if not isinstance(parts, list) or len(parts) != len(AREAS):
            raise ValueError(f"{key} は小見出し順の3要素の配列を指定")
        sheet = SHEETS[index]
        for n, (part, area) in enumerate(zip(parts, AREAS), 1):
            paragraph(book[sheet], area, part, f"{key}の{n}欄目", paragraphs, missing)
    book.iso_dates = True  # Keep dates as dates for the saved-width check.
    for key, (index, first, last, kinds) in TABLES.items():
        if data.get(key) is not None:
            if not data[key]:
                missing.append(key)
            fill_table(book[SHEETS[index]], data[key], first, last, kinds, missing)

    # Do not publish a partial workbook on an invalid or overflowing input.
    buffer = BytesIO()
    book.save(buffer)
    content = buffer.getvalue()
    if gif_assets:
        from figures import link_gifs
        content = link_gifs(content, gif_assets)
    saved = load_workbook(BytesIO(content), rich_text=True)
    if saved.sheetnames != book.sheetnames or saved.sheetnames[-1] != "付録":
        raise ValueError("保存後のシート構成を確認できない")
    expected = sum(len(item.get("図", [])) for item in data.get("実験別", []))
    if expected and sum(len(ws._images) for ws in saved.worksheets) != expected:
        raise ValueError("保存後の図の数が入力と一致しない")
    for name, area, part in paragraphs:
        ws = saved[name]
        issues = layout.check_grid(ws, area)
        if "".join(row[0].value or "" for row in ws[area]) != part:
            issues.append("保存した本文が入力と異なる")
        if issues:
            raise ValueError(f"{name}!{area}: {'、'.join(issues)}")
    for key, (index, first, last, kinds) in TABLES.items():
        name = SHEETS[index]
        last = max(last, first + len(data.get(key) or []) - 1)
        area = f"A{first}:{chr(64 + len(kinds))}{last}"
        issues = layout.check_table(saved[name], area, original[name])
        if issues:
            raise ValueError(f"{name}: {'、'.join(issues)}")
    return content, missing


def new_folder(folder):
    if folder.exists() or folder.is_symlink() or not folder.parent.is_dir():
        raise ValueError(f"--bundle は既存のフォルダーの下に新規フォルダーを指定: {folder}")


def write_bundle(output, content, gif_assets):
    # Publish the whole directory on the destination filesystem, never a
    # workbook whose linked files are still being copied.
    folder = output.parent
    with TemporaryDirectory(dir=folder.parent) as tmp:
        staged = Path(tmp) / "report"
        staged.mkdir()
        (staged / output.name).write_bytes(content)
        if gif_assets:
            assets = staged / "assets"
            assets.mkdir()
            for name, data in gif_assets.items():
                (assets / name).write_bytes(data)
        new_folder(folder)
        staged.rename(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_file", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bundle", action="store_true", help="新規フォルダーに報告書と使用したGIFをまとめる")
    args = parser.parse_args()
    try:
        if args.output.suffix.lower() != ".xlsx" or args.output.exists():
            raise ValueError("出力には未使用の .xlsx ファイル名を指定")
        if args.bundle:
            new_folder(args.output.parent)
        data = json.loads(args.json_file.read_text(encoding="utf-8-sig"),
                          parse_float=Decimal, object_pairs_hook=unique_keys)
        gif_assets = {} if args.bundle else None
        content, missing = build(data, args.json_file.resolve().parent, gif_assets)
        if args.bundle:
            write_bundle(args.output, content, gif_assets)
        else:
            with args.output.open("xb") as stream:
                stream.write(content)
    except InvalidOperation:
        parser.exit(1, "作成できませんでした。JSONの数値の指数が範囲外です。\n")
    except (OSError, ValueError, OverflowError) as exc:
        parser.exit(1, f"作成できませんでした。{exc}\n")
    print(f"下書き: {args.output}（印刷表示は別途確認）")
    if missing:
        print("未記入: " + "、".join(missing))


if __name__ == "__main__":
    main()
