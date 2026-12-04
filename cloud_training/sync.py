"""Upload committed local checkpoints or restore the latest committed S3 checkpoint."""

import argparse
from pathlib import Path

from .storage import S3Store, completed_local, read_complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["upload", "download"])
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--s3-uri", required=True)
    args = parser.parse_args()
    store = S3Store(args.s3_uri)
    if args.action == "upload":
        committed = set(store.completed())
        for path in completed_local(args.directory):
            metadata = read_complete(path)
            if path.name in committed:
                if store.metadata(path.name)["signature"] != metadata["signature"]:
                    raise ValueError("Destination checkpoint belongs to another experiment")
                continue
            for relative, size in metadata["files"].items():
                file = path / relative
                if not file.is_file() or file.stat().st_size != size:
                    raise ValueError("Upload requires the full checkpoint, including every node's rank files")
            store.upload_files(path)
            store.commit(path.name, metadata)
            print(path.name)
    else:
        names = store.completed()
        if names:
            print(store.download(names[-1], args.directory))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
