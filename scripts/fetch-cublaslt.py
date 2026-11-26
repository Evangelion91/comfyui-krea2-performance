"""Fetch and verify the NVIDIA Windows cuBLASLt library used by the tuned plan table."""

import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile


URL = (
    "https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/"
    "libcublas-windows-x86_64-13.8.0.4-archive.zip"
)
ARCHIVE_SHA256 = "0974318e9861a61cb9091cf7de8d4c2880e9787fe311cb4bcbd08865663c5f43"
DLL_SHA256 = "cad63434448e7141629e240ea093ad596a7ef6a0f67b468ba9bc1df6e1eeee33"


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract(archive, destination):
    if fingerprint(archive) != ARCHIVE_SHA256:
        raise ValueError("Unexpected SHA-256 for the NVIDIA cuBLAS archive")
    with ZipFile(archive) as package:
        members = [
            name for name in package.namelist()
            if PurePosixPath(name).name.lower() == "cublaslt64_13.dll"
        ]
        if len(members) != 1:
            raise ValueError("Expected exactly one cuBLASLt DLL in the verified archive")
        with package.open(members[0]) as library, destination.open("wb") as output:
            shutil.copyfileobj(library, output)
    if fingerprint(destination) != DLL_SHA256:
        raise ValueError("Unexpected SHA-256 for the cuBLASLt DLL")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination for the verified DLL")
    parser.add_argument("--archive", type=Path, help="Local copy of the official NVIDIA archive")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.is_file() and fingerprint(args.output) == DLL_SHA256:
        return
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        temp = Path(directory)
        archive = args.archive
        if archive is None:
            archive = temp / "nvidia-cublas.zip"
            print("Downloading NVIDIA cuBLAS 13.8.0.4 for Windows", flush=True)
            with urlopen(URL, timeout=90) as response, archive.open("wb") as output:
                shutil.copyfileobj(response, output, 1 << 20)
        dll = temp / "cublasLt64_13_8.dll"
        extract(archive, dll)
        dll.replace(args.output)
    print("Verified cuBLASLt 13.8.0.4")


if __name__ == "__main__":
    main()
