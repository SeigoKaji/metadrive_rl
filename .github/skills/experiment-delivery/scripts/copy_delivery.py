"""Copy only reviewed experiment inputs, preserving repository-relative paths."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory
import unicodedata


# Backstop for common mistakes. Inspect the contents and distribution rights separately.
EXCLUDED = {
    ".git", ".svn", ".hg", ".report-work", ".venv", "venv", "__pycache__", "node_modules",
    ".aws", ".ssh", ".envrc", ".gnupg", ".azure", ".kube", ".npmrc", ".pypirc", ".netrc",
    "logs", "log", "wandb", "mlruns", "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa",
}
PRIVATE_NAME = re.compile(
    r"(^|[._-])(secrets?|credentials?|private[_-]?key|api[_-]?key|access[_-]?token|"
    r"service[_-]?account|passwords?)([._-]|$)|\.env($|\.)|\.(key|pem|p12|pfx|log|pyc)(\.|$)"
)


def _unique(pairs):
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError(f"一覧のキーが重複しています。{key!r}")
        values[key] = value
    return values


def _valid_part(part):
    return (part and not part.endswith((" ", "."))
            and not re.search(r'[\x00-\x1f<>:"\\|?*]', part)
            and not re.fullmatch(r"con|prn|aux|nul|(?:com|lpt)[0-9¹²³]", part.split(".")[0].rstrip(),
                                 flags=re.IGNORECASE))


def _node(path, *, folder=False):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f"リンクや再解析ポイントは対象外です。{path}")
    if folder:
        if not stat.S_ISDIR(info.st_mode):
            raise NotADirectoryError(path)
    elif not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
        raise ValueError(f"個別の通常ファイルを指定してください。{path}")
    return info


def _source(root, path):
    for parent in reversed(path.relative_to(root).parents):
        if parent.parts:
            _node(root / parent, folder=True)
    info = _node(path)
    if path.resolve(strict=True) != path:
        raise ValueError(f"実体のパスを指定してください。{path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_mode


def _read_manifest(root, manifest):
    data = json.loads(manifest.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
    if not isinstance(data, dict) or data.keys() != {"files"} or not isinstance(data["files"], dict) or not data["files"]:
        raise ValueError("files に相対パスと SHA-256 の組を 1 件以上指定してください。")
    files = {}
    seen = set()
    for name, digest in data["files"].items():
        parts = name.split("/")
        if not all(_valid_part(p) for p in parts):
            raise ValueError(f"リポジトリ内の相対パスを / 区切りで指定してください。{name!r}")
        key = unicodedata.normalize("NFC", name).casefold()
        if key in seen or root / name == manifest:
            raise ValueError(f"重複したパスまたは納品リスト自身です。{name}")
        if any(p in EXCLUDED or PRIVATE_NAME.search(p) for p in key.split("/")):
            raise ValueError(f"作業用ファイル、ログまたは秘密情報を含む可能性があります。{name}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise ValueError(f"SHA-256 が不正です。{name}")
        seen.add(key)
        files[name] = digest.lower()
    return files


def _destination(root, output):
    if not _valid_part(output.name) or str(output).startswith(("\\\\", "//")):
        raise ValueError("ローカルの新規フォルダーを指定してください。")
    parent = root / output.parent
    for directory in reversed([parent, *parent.parents]):
        _node(directory, folder=True)
    target = parent.resolve(strict=True) / output.name
    if target.is_relative_to(root) or os.path.lexists(target):
        raise ValueError(f"リポジトリ外の未作成のフォルダーを指定してください。{target}")
    return target


def _check_contents(path, expected, output=None):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
            if output is not None:
                output.write(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"納品リストの SHA-256 と一致しません。{path}")


def _verify(folder, files):
    pending = set(files)
    for path in folder.rglob("*"):
        name = path.relative_to(folder).as_posix()
        if path.is_dir():
            _node(path, folder=True)
            continue
        _node(path)
        if name not in pending:
            raise ValueError(f"一覧にないファイルです。{name}")
        _check_contents(path, files[name])
        pending.remove(name)
    if pending:
        raise ValueError(f"コピーに不足があります。{sorted(pending)}")


def _publish(stage, destination):
    # Windows rename refuses existing destinations. POSIX can replace an empty
    # directory, so first reserve the name exclusively, after all checks pass.
    if os.name == "nt":
        stage.rename(destination)
    else:
        destination.mkdir()
        try:
            stage.rename(destination)
        except OSError:
            destination.rmdir()
            raise


def deliver(manifest, output, *, copy=False):
    root = Path.cwd().resolve(strict=True)
    if not (root / ".git").exists() and any((parent / ".git").exists() for parent in root.parents):
        raise ValueError("リポジトリのルートで実行してください。")
    manifest = root / manifest
    if ".." in manifest.parts:
        raise ValueError("リポジトリ内の納品リストを指定してください。")
    original = _source(root, manifest)
    files = _read_manifest(root, manifest)
    target = _destination(root, output)
    sources = {name: _source(root, root / name) for name in files}
    if not copy:
        for name, digest in files.items():
            _check_contents(root / name, digest)
            print(name)
        print(f"{len(files)} 件を確認しました。コピー先の予定は {target} です。")
        return

    with TemporaryDirectory(dir=target.parent, prefix=".delivery-") as temp:
        stage = Path(temp) / "files"
        stage.mkdir()
        for name, digest in files.items():
            dest = stage / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as stream:
                _check_contents(root / name, digest, stream)
            if os.name == "posix":
                dest.chmod(sources[name][-1] & 0o777)
        _verify(stage, files)
        for name, before in sources.items():
            if _source(root, root / name) != before:
                raise ValueError(f"コピー中に元ファイルが変わりました。{name}")
        if _source(root, manifest) != original or _destination(root, output) != target:
            raise ValueError("コピー中に納品リストまたは出力先が変わりました。")
        _publish(stage, target)
    print(f"{len(files)} 件の相対パスと SHA-256 を照合しました。保存先は {target} です。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("manifest", type=Path, help="JSON file with reviewed paths and SHA-256 digests")
    parser.add_argument("output", type=Path, help="new folder outside the repository")
    parser.add_argument("--copy", action="store_true", help="copy after validation (default: list only)")
    args = parser.parse_args()
    try:
        deliver(args.manifest, args.output, copy=args.copy)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"納品用のコピーを作成できません。{exc}\n")
