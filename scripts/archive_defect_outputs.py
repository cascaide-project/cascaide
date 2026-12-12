"""Archive defect-analysis outputs with parallel reads and gzip compression."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile


PATHS_PER_GROUP = 512
MAX_READERS = 16


def raise_walk_error(error):
    raise error


def collect_paths(inputs):
    paths = []
    for path in inputs:
        paths.append(path)
        if path.is_dir() and not path.is_symlink():
            for root, directories, files in os.walk(path, onerror=raise_walk_error):
                paths.extend(Path(root, name) for name in directories + files)
    return paths


def write_group(group_path, paths):
    names = b"".join(os.fsencode(path) + b"\0" for path in paths)
    subprocess.run(
        ["tar", "--no-recursion", "-cf", group_path, "--null", "-T", "-"],
        input=names,
        check=True,
    )


def write_archive(output, groups):
    compressor = ["pigz", "-p", "2", "-c"] if shutil.which("pigz") else ["gzip", "-c"]
    with subprocess.Popen(compressor, stdin=subprocess.PIPE, stdout=output) as process:
        with tarfile.open(fileobj=process.stdin, mode="w|") as archive:
            for group in groups:
                with tarfile.open(group, mode="r|") as source:
                    for member in source:
                        if member.isfile():
                            with source.extractfile(member) as data:
                                archive.addfile(member, data)
                        else:
                            archive.addfile(member)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, compressor)


def verify_archive(path, expected):
    with gzip.open(path, "rb") as compressed:
        with tarfile.open(fileobj=compressed, mode="r|") as archive:
            actual = Counter(member.name for member in archive)
        # Read through the gzip trailer to check its checksum and size.
        while compressed.read(64 * 1024):
            pass
    if actual != expected:
        missing = sum((expected - actual).values())
        unexpected = sum((actual - expected).values())
        raise RuntimeError(
            f"Archive listing differs from inputs: {missing} missing, "
            f"{unexpected} unexpected"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Destination .tar.gz file")
    parser.add_argument(
        "inputs", type=Path, nargs="+", help="Paths relative to the working directory"
    )
    args = parser.parse_args()
    if any(path.is_absolute() or ".." in path.parts for path in args.inputs):
        parser.error("inputs must be inside the working directory")
    if os.path.lexists(args.archive):
        parser.error(f"archive already exists: {args.archive}")

    paths = collect_paths(args.inputs)
    expected = Counter(path.as_posix() for path in paths)
    chunks = [
        paths[start : start + PATHS_PER_GROUP]
        for start in range(0, len(paths), PATHS_PER_GROUP)
    ]

    print(f"Archiving {len(paths):,} paths to {args.archive}", flush=True)
    with tempfile.TemporaryDirectory(prefix="defect-archive-") as scratch:
        groups = [Path(scratch, f"group-{index}.tar") for index in range(len(chunks))]
        with ThreadPoolExecutor(max_workers=MAX_READERS) as readers:
            for _ in readers.map(write_group, groups, chunks):
                pass
        with tempfile.NamedTemporaryFile(
            dir=args.archive.parent, prefix=f".{args.archive.name}."
        ) as pending:
            write_archive(pending, groups)
            verify_archive(pending.name, expected)
            os.link(pending.name, args.archive)

    print(f"Verified and published {args.archive}")


if __name__ == "__main__":
    main()
