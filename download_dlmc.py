"""Install the Deep Learning Matrix Collection for the paper and Mojo runners."""

import argparse
import hashlib
import shutil
import sys
import tarfile
import tempfile
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

MIRRORS = (
    "https://codeload.github.com/Ratbuyer/dlmc/tar.gz/5b5130e62bf251be11bb7a394a8537085e5a47b3",
    "https://codeload.github.com/CX9898/dlmc-dataset/tar.gz/9e9a9d89fdbf44798f2dfac30eda9b144c4279a8",
)
# Both mirrors have identical matrices and metadata. Their README files differ.
METADATA = (
    "dlmc.csv",
    "rn50_batchsizes.txt",
    "rn50_matrices.txt",
    "transformer_matrices.txt",
)
DIGEST = "c479697a0984b1cee7e0ffae5869bc96ba16c08e5ac82fde44b68701734ddfe9"


def checksum(root):
    paths = sorted(root.rglob("*.smtx"))
    if len(paths) != 3846:
        raise ValueError(f"expected 3846 matrices, found {len(paths)}")
    digest = hashlib.sha256()
    for path in paths + [root / name for name in METADATA]:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def unpack(stream, root):
    # Strip the archive's top-level directory and copy only regular data files.
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            if member.isdir():
                continue
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts or not member.isfile():
                raise ValueError(f"unexpected archive member {path}")
            relative = Path(*path.parts[1:])
            if relative.suffix != ".smtx" and relative.as_posix() not in METADATA:
                continue
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, target.open("xb") as out:
                shutil.copyfileobj(source, out)


def install(destination, mirrors=MIRRORS):
    if destination.exists():
        if checksum(destination) != DIGEST:
            raise ValueError(
                f"{destination} differs from the pinned dataset. Choose another -d directory"
            )
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    for url in mirrors:
        print(f"Downloading {url}", file=sys.stderr)
        try:
            with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
                staging = Path(temp) / "dlmc"
                with urlopen(url, timeout=90) as stream:
                    unpack(stream, staging)
                if checksum(staging) != DIGEST:
                    raise ValueError("DLMC checksum mismatch")
                staging.rename(destination)
                return
        except (OSError, ValueError, EOFError, HTTPException, tarfile.TarError) as exc:
            print(f"{url} failed: {exc}", file=sys.stderr)
    raise RuntimeError("Could not install DLMC from the specified sources")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-d",
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="directory to contain dlmc/ (default ../)",
    )
    parser.add_argument("--archive", type=Path, help="use a local DLMC tar.gz archive")
    args = parser.parse_args()
    destination = args.dataset.resolve() / "dlmc"
    urls = (args.archive.resolve().as_uri(),) if args.archive else MIRRORS
    install(destination, urls)
    print(f"Verified all 3846 DLMC matrices in {destination}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
