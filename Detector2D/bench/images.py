"""Load exact COCO validation JPEGs without modifying the dataset."""

import io
import random
from pathlib import Path


class ValidationImages:
    """Read COCO val2017 images in numeric image-ID order without loading labels."""

    def __init__(self, root):
        root = Path(root).expanduser().absolute()
        candidates = (
            (root,) if root.name == "val2017" else (root / "val2017", root / "images/val2017")
        )
        for directory in candidates:
            if not directory.is_dir():
                continue
            images = sorted(
                (int(p.stem), p.name)
                for p in directory.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg"}
                and p.stem.isascii()
                and p.stem.isdecimal()
                and p.is_file()
            )
            if images:
                self.directory = directory
                self.alternates = [
                    other for other in candidates if other != directory and other.is_dir()
                ]
                self._jpeg_bytes = None
                self.ids, self.filenames = zip(*images)
                if len(set(self.ids)) != len(self.ids):
                    raise ValueError(f"Duplicate validation image IDs in {directory}")
                return
        searched = ", ".join(str(path) for path in candidates)
        raise FileNotFoundError(
            f"No COCO validation JPEGs with numeric filenames in {searched}. "
            "Pass --data pointing to the COCO root or val2017 directory."
        )

    def __len__(self):
        return len(self.ids)

    def read_jpeg(self, index):
        """Try the same COCO filename in both standard validation layouts."""
        from PIL import Image

        errors = []
        for folder in (self.directory, *self.alternates):
            path = folder / self.filenames[index]
            try:
                data = path.read_bytes()
                with Image.open(io.BytesIO(data)) as image:
                    image.convert("RGB")
                return data, path
            except OSError as error:
                errors.append(f"{path}: {error}")
        raise OSError("Parent could not read/decode selected image: " + " | ".join(errors))

    def preload(self, indices, *, replacement_seed=None):
        """Keep each readable selection; draw replacements only from unselected IDs."""
        requested = list(dict.fromkeys(indices))
        reserve = []
        if replacement_seed is not None:
            selected = set(requested)
            reserve = [i for i in range(len(self)) if i not in selected]
            random.Random(replacement_seed).shuffle(reserve)
        self.resolved_indices = {}
        self.input_audit = {"replacements": [], "alternate_files": [], "unreadable": []}
        payloads = {}
        for original in requested:
            candidate = original
            while True:
                try:
                    data, path = self.read_jpeg(candidate)
                    break
                except OSError as error:
                    if replacement_seed is None:
                        raise
                    self.input_audit["unreadable"].append(
                        {"id": self.ids[candidate], "error": str(error)}
                    )
                    if not reserve:
                        raise OSError(
                            f"Cannot fill {len(requested)} unique validation images. "
                            f"Unreadable IDs: {len(self.input_audit['unreadable'])}. "
                            f"Point --data to a readable val2017 split. Last error: {error}"
                        ) from error
                    candidate = reserve.pop()
            if original != candidate:
                self.input_audit["replacements"].append(
                    {"requested_id": self.ids[original], "used_id": self.ids[candidate]}
                )
            if path.parent != self.directory:
                self.input_audit["alternate_files"].append(
                    {"id": self.ids[candidate], "path": str(path)}
                )
            payloads[candidate] = data
            self.resolved_indices[original] = candidate
        self._jpeg_bytes = payloads
        return sum(map(len, payloads.values()))

    def __getitem__(self, index):
        from PIL import Image

        source = (
            self.directory / self.filenames[index]
            if self._jpeg_bytes is None
            else io.BytesIO(self._jpeg_bytes[index])
        )
        with Image.open(source) as image:
            return image.convert("RGB"), []
