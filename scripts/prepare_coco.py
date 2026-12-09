"""Prepare a local COCO path for InlierQ without writing to the source dataset."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

SPLITS = ("train2017", "val2017")
ARCHIVE = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"


def fail(message):
    raise SystemExit(message)


def report(message):
    print(message, file=sys.stderr, flush=True)


def sample_names(path):
    with path.open("rb") as handle:
        doc = json.load(handle)
    if not all(isinstance(doc.get(k), list) and doc[k] for k in ("images", "annotations", "categories")):
        raise ValueError("Expected COCO instances annotations")
    images = doc["images"]
    return [images[i]["file_name"] for i in sorted({0, len(images)//2, len(images)-1})]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home()/"InlierQ/data/coco")
    parser.add_argument("--annotations", type=Path, help="Directory with both instances JSON files")
    parser.add_argument("--cache", type=Path, default=Path.home()/".cache/inlierq-coco")
    parser.add_argument("--download-missing", action="store_true")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    cache = args.cache.expanduser().resolve()
    if cache == root or root in cache.parents:
        fail("Choose --cache outside the dataset.")
    options = []
    if args.annotations is not None:
        options.append(args.annotations.expanduser().resolve())
    else:
        options.extend([root/"annotations", root/"annotations/annotations", cache/"official2017"])
    ann, names = None, {}
    for folder in options:
        try:
            names = {s:sample_names(folder/f"instances_{s}.json") for s in SPLITS}
        except (OSError, ValueError, KeyError) as error:
            report(f"Cannot use annotations in {folder}: {error}")
        else:
            ann = folder
            break
    if ann is None:
        if not args.download_missing or args.annotations:
            fail("Pass --annotations with a readable pair or use --download-missing without --annotations.")
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            tmp = Path(tmp)
            report(f"Downloading official COCO 2017 annotations to local cache: {ARCHIVE}")
            with closing(urlopen(ARCHIVE, timeout=120)) as source, (tmp/"bundle.zip").open("wb") as out:
                shutil.copyfileobj(source,out)
            ann = cache/"official2017"
            ann.mkdir(exist_ok=True)
            with ZipFile(tmp/"bundle.zip") as z:
                for s in SPLITS:
                    filename = f"instances_{s}.json"
                    with z.open("annotations/"+filename) as src, (tmp/filename).open("wb") as dst:
                        shutil.copyfileobj(src,dst)
                    names[s] = sample_names(tmp/filename)
            for s in SPLITS:
                filename = f"instances_{s}.json"
                (tmp/filename).replace(ann/filename)
    report(f"Using annotations: {ann}")
    dirs = {}
    for s in SPLITS:
        for folder in (root/s, root/"images"/s):
            try:
                for name in names[s]:
                    with (folder/name).open("rb") as f:
                        if f.read(2) != b"\xff\xd8":
                            raise ValueError(f"Missing JPEG signature: {folder/name}")
            except (OSError, ValueError) as err:
                report(f"Cannot read image sample from {folder}: {err}")
            else:
                dirs[s] = folder
                break
        if s not in dirs:
            fail(f"Set --root to a readable COCO 2017 image root. An annotation download cannot repair an unreadable {s} mount.")
    if ann == root/"annotations" and all(dirs[s] == root/s for s in SPLITS):
        print(root)
        return
    cache.mkdir(parents=True, exist_ok=True)
    view = Path(tempfile.mkdtemp(prefix="view-",dir=cache))
    for name, folder in {"annotations":ann, **dirs}.items():
        (view/name).symlink_to(folder,target_is_directory=True)
    print(view)


if __name__ == "__main__":
    main()
