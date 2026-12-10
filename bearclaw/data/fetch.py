"""Download or import raw datasets and record them in manifest.yaml (no LLM, standard library + pyyaml).

Usage:
  python bearclaw/data/fetch.py --root ~/BearClaw/data            # fetch every http/git source
  python bearclaw/data/fetch.py --root ~/BearClaw/data --only olist
  python bearclaw/data/fetch.py --root ~/BearClaw/data --import dataco ~/Downloads/DataCoSupplyChainDataset.csv

Raw files go to <root>/raw/<dataset>/. The manifest (url, date, size, sha256, publisher check)
is written next to this script so it is versioned in git while the data is not.
"""
import argparse, datetime as dt, hashlib, shutil, subprocess, sys, urllib.request
from pathlib import Path
import yaml

HERE = Path(__file__).parent
SOURCES = yaml.safe_load((HERE / "sources.yaml").read_text())
MANIFEST = HERE / "manifest.yaml"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def record(name: str, files: list[Path], root: Path) -> None:
    manifest = yaml.safe_load(MANIFEST.read_text()) if MANIFEST.exists() else {}
    expected = SOURCES[name].get("files") or {}
    entries = []
    for p in sorted(files):
        digest = sha256(p)
        check = None
        if p.name in expected:
            check = "match" if expected[p.name] == digest else "MISMATCH"
        md5s = SOURCES[name].get("publisher_md5") or {}
        if p.name in md5s:
            check = "match (md5)" if hashlib.md5(p.read_bytes()).hexdigest() == md5s[p.name] else "MISMATCH"
        entries.append({"file": str(p.relative_to(root)), "bytes": p.stat().st_size,
                        "sha256": digest, "publisher_check": check})
    manifest[name] = {"source": SOURCES[name]["url"], "licence": SOURCES[name].get("licence"),
                      "fetched": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                      "files": entries}
    MANIFEST.write_text(yaml.safe_dump(manifest, sort_keys=True, allow_unicode=True))
    bad = [e["file"] for e in entries if e["publisher_check"] == "MISMATCH"]
    print(f"{name}: {len(entries)} files recorded" + (f"; CHECKSUM MISMATCH: {bad}" if bad else ""))
    if bad:
        sys.exit(1)


def fetch(name: str, root: Path) -> None:
    src, dest = SOURCES[name], root / "raw" / name
    dest.mkdir(parents=True, exist_ok=True)
    if src["method"] == "http":
        target = dest / (src.get("save_as") or Path(src["url"].split("name=")[-1]).name.replace("+", "_"))
        if not target.exists():
            urllib.request.urlretrieve(src["url"], target)
        if target.suffix == ".zip":
            shutil.unpack_archive(target, dest)
        record(name, [target] if target.name.endswith(".tar.gz") else [p for p in dest.rglob("*") if p.is_file()], root)
    elif src["method"] == "git":
        repo = dest / "src"
        if not repo.exists():
            subprocess.run(["git", "clone", "--depth", "1", src["url"], str(repo)], check=True)
        pick = [repo / src["file"]] if src.get("file") else list(repo.rglob("*.csv"))
        record(name, pick, root)
    elif src["method"] == "git_mirror":
        # public GitHub copies, accepted only if they match the publisher's sha256 (after restoring line endings)
        files = []
        for fname, spec in src["mirrors"].items():
            repo_url, path, *fix = spec.split()
            tmp = dest / ("_mirror_" + Path(repo_url).name)
            if not tmp.exists():
                subprocess.run(["git", "clone", "--depth", "1", repo_url, str(tmp)], check=True,
                               env={**__import__("os").environ, "GIT_LFS_SKIP_SMUDGE": "0"})
            data = (tmp / path).read_bytes()
            if "crlf" in fix and b"\r\n" not in data[:10000]:
                data = data.replace(b"\n", b"\r\n")
            (dest / fname).write_bytes(data)
            files.append(dest / fname)
        record(name, files, root)
    else:
        print(f"{name}: browser download needed -> {src['url']}; then run with --import {name} <file>")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--import", dest="imp", nargs="+", metavar=("DATASET", "FILE"))
    a = ap.parse_args()
    root = a.root.expanduser()
    if a.imp:
        name, files = a.imp[0], [Path(f).expanduser() for f in a.imp[1:]]
        dest = root / "raw" / name
        dest.mkdir(parents=True, exist_ok=True)
        moved = []
        for f in files:
            if f.suffix == ".zip":
                shutil.unpack_archive(f, dest)
                moved += [p for p in dest.rglob("*") if p.is_file()]
            else:
                target = dest / f.name
                if f.resolve() != target.resolve():
                    shutil.copy2(f, target)
                moved.append(target)
        record(name, moved, root)
        return
    for name in a.only or SOURCES:
        fetch(name, root)


if __name__ == "__main__":
    main()
