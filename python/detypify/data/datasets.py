from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise
from math import floor, isclose
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

from detypify.config import DETERMINISTIC_SPLIT_SEED
from detypify.data.paths import DEFAULT_DATA_PATHS
from detypify.data.rendering import rasterize_strokes

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    import polars as pl

    from detypify.config import DataSetName
    from detypify.data.paths import DataPaths

CACHE_FORMAT_VERSION = "numpy-mmap-splits-v1"


class RenderedSample(TypedDict):
    image: np.ndarray
    label: int


@dataclass(frozen=True, slots=True)
class SplitArrays:
    """CSR-packed stroke arrays and labels for one dataset split.

    ``points`` holds every ``(x, y)`` pair, stroke ``j`` is ``points[stroke_offsets[j]:stroke_offsets[j + 1]]``,
    and sample ``i`` owns strokes ``sample_offsets[i]:sample_offsets[i + 1]``.
    """

    points: np.ndarray
    stroke_offsets: np.ndarray
    sample_offsets: np.ndarray
    labels: np.ndarray


def load_raw_dataset(
    dataset_names: Sequence[DataSetName],
    paths: DataPaths = DEFAULT_DATA_PATHS,
) -> pl.DataFrame:
    """Load the raw Parquet dataset and filter by source."""
    import polars as pl

    if not paths.data_parquet.is_file():
        msg = f"Raw dataset not found at {paths.data_parquet}; run python/data.py prepare first"
        raise FileNotFoundError(msg)

    dataset = pl.read_parquet(paths.data_parquet)
    available = sorted(dataset.get_column("source").unique().to_list())
    missing = [name for name in dataset_names if name not in available]
    if missing:
        available_text = ", ".join(available) or "none"
        msg = (
            f"Dataset(s) missing from {paths.data_parquet}: {', '.join(missing)} "
            f"(available: {available_text}); run `python/data.py prepare` to include them"
        )
        raise ValueError(msg)

    return dataset.filter(pl.col("source").is_in(tuple(dataset_names)))


def map_raw_dataset(
    dataset_names: Sequence[DataSetName],
    *,
    paths: DataPaths = DEFAULT_DATA_PATHS,
) -> pl.DataFrame:
    """Map raw LaTeX labels to Typst characters."""
    import polars as pl

    from detypify.data.symbols import get_tex_to_char

    mapped = load_raw_dataset(dataset_names, paths).with_columns(
        pl.col("latex_label").replace_strict(get_tex_to_char(), default=None, return_dtype=pl.String).alias("label")
    )
    return mapped.filter(pl.col("label").is_not_null() & (pl.col("strokes").list.len() > 0))


def get_dataset_classes(
    dataset_names: Sequence[DataSetName],
    *,
    paths: DataPaths = DEFAULT_DATA_PATHS,
) -> list[str]:
    """Return the sorted classes in the mapped dataset."""
    mapped = map_raw_dataset(dataset_names, paths=paths)
    return mapped.get_column("label").unique().sort().to_list()


def _allocate_split_counts(sample_count: int, split_ratio: tuple[float, float, float]) -> tuple[int, int, int]:
    """Round fractional split sizes while preserving the exact sample count."""
    exact_counts = [sample_count * ratio for ratio in split_ratio]
    counts = [floor(count) for count in exact_counts]
    remainder = sample_count - sum(counts)
    order = sorted(range(len(counts)), key=lambda index: exact_counts[index] - counts[index], reverse=True)
    for index in order[:remainder]:
        counts[index] += 1
    return counts[0], counts[1], counts[2]


def _split_frame(
    dataset: pl.DataFrame,
    split_ratio: tuple[float, float, float],
) -> dict[str, pl.DataFrame]:
    """Shuffle and split each label partition independently."""
    import polars as pl

    split_frames: dict[str, list[pl.DataFrame]] = {"train": [], "test": [], "val": []}
    for partition in dataset.partition_by("label"):
        shuffled = partition.sample(fraction=1.0, shuffle=True, seed=DETERMINISTIC_SPLIT_SEED)
        train_count, test_count, val_count = _allocate_split_counts(len(shuffled), split_ratio)
        split_frames["train"].append(shuffled.head(train_count))
        split_frames["test"].append(shuffled.slice(train_count, test_count))
        split_frames["val"].append(shuffled.tail(val_count))

    empty = dataset.clear()
    return {name: pl.concat(frames) if frames else empty for name, frames in split_frames.items()}


def _validate_split_ratio(split_ratio: tuple[float, float, float]) -> None:
    if any(ratio < 0 for ratio in split_ratio) or not isclose(sum(split_ratio), 1.0):
        msg = "split_ratio must contain non-negative values that sum to 1"
        raise ValueError(msg)
    if split_ratio[1] == 0 or split_ratio[2] == 0:
        msg = "test and validation split ratios must be greater than 0"
        raise ValueError(msg)


def split_cache_key(
    mapped: pl.DataFrame,
    dataset_names: Sequence[DataSetName],
    split_ratio: tuple[float, float, float],
    min_split_class_count: int,
) -> str:
    """Fingerprint mapped content and split parameters into a cache directory name."""
    from hashlib import blake2b

    hasher = blake2b(digest_size=16)
    hasher.update(f"{CACHE_FORMAT_VERSION}|{DETERMINISTIC_SPLIT_SEED}|{min_split_class_count}|{split_ratio}|".encode())
    hasher.update(mapped.hash_rows(seed=DETERMINISTIC_SPLIT_SEED).to_numpy())
    prefix = "+".join(sorted(set(dataset_names)))
    return f"{prefix}-{hasher.hexdigest()}"


def write_split_arrays(frame: pl.DataFrame, directory: Path) -> None:
    """Materialize a split as memory-mappable CSR ``.npy`` arrays."""
    import numpy as np
    import polars as pl

    strokes = frame.get_column("strokes")
    # Empty lists vanish instead of becoming null rows, so lengths and flattened values stay consistent.
    flat_strokes = strokes.explode(empty_as_null=False)  # one row per stroke
    flat_points = flat_strokes.explode(empty_as_null=False)  # one row per point

    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "points.npy", flat_points.cast(pl.Array(pl.Float32, 2)).to_numpy())
    np.save(
        directory / "stroke_offsets.npy",
        np.cumulative_sum(flat_strokes.list.len().to_numpy(), dtype=np.int64, include_initial=True),
    )
    np.save(
        directory / "sample_offsets.npy",
        np.cumulative_sum(strokes.list.len().to_numpy(), dtype=np.int64, include_initial=True),
    )
    np.save(directory / "labels.npy", frame.get_column("label").to_numpy())


def load_split_arrays(directory: Path) -> SplitArrays:
    """Memory-map all CSR split arrays from ``directory`` read-only."""
    import numpy as np

    try:
        return SplitArrays(
            points=np.load(directory / "points.npy", mmap_mode="r"),
            stroke_offsets=np.load(directory / "stroke_offsets.npy", mmap_mode="r"),
            sample_offsets=np.load(directory / "sample_offsets.npy", mmap_mode="r"),
            labels=np.load(directory / "labels.npy", mmap_mode="r"),
        )
    except (EOFError, OSError, ValueError) as exc:
        msg = f"Unable to load split cache at {directory}; cache may be broken, remove it and rerun"
        raise RuntimeError(msg) from exc


def sample_strokes(arrays: SplitArrays, index: int) -> list[np.ndarray]:
    """Decode one sample's strokes as read-only ``(points, 2)`` float32 views."""
    first, last = arrays.sample_offsets[index], arrays.sample_offsets[index + 1]
    offsets = arrays.stroke_offsets[first : last + 1]
    return [arrays.points[start:end] for start, end in pairwise(offsets)]


class RenderedDataset:
    """Map-style dataset over memory-mapped split arrays that rasterizes samples on demand.

    Every process maps the same ``.npy`` files lazily on first access, so DataLoader workers share the OS page cache
    instead of each holding a private copy of the split.
    """

    def __init__(self, directory: Path | str, image_size: int) -> None:
        import numpy as np

        self.directory = Path(directory)
        self.image_size = image_size
        try:
            self.sample_count = len(np.load(self.directory / "labels.npy", mmap_mode="r"))
        except (EOFError, OSError, ValueError) as exc:
            msg = f"Unable to load split cache at {self.directory}; cache may be broken, remove it and rerun"
            raise RuntimeError(msg) from exc

    @cached_property
    def arrays(self) -> SplitArrays:
        return load_split_arrays(self.directory)

    def __len__(self) -> int:
        return self.sample_count

    def strokes(self, index: int) -> list[np.ndarray]:
        """Return one sample's strokes as read-only ``(points, 2)`` float32 views."""
        return sample_strokes(self.arrays, index)

    def __getitem__(self, index: int) -> RenderedSample:
        return {
            "image": rasterize_strokes(self.strokes(index), self.image_size),
            "label": int(self.arrays.labels[index]),
        }

    def __getstate__(self) -> dict[str, object]:
        """Never pickle memory maps; each worker maps the files on first access."""
        return {"directory": self.directory, "image_size": self.image_size, "sample_count": self.sample_count}


def get_rendered_dataset_splits(
    dataset_names: Sequence[DataSetName],
    image_size: int,
    paths: DataPaths,
    split_ratio: tuple[float, float, float] = (0.8, 0.1, 0.1),
    min_split_class_count: int | None = None,
) -> tuple[dict[str, RenderedDataset], list[str]]:
    """Build deterministic train/test/validation datasets from mapped Polars rows."""
    from math import ceil

    import polars as pl

    _validate_split_ratio(split_ratio)
    mapped = map_raw_dataset(dataset_names, paths=paths)
    if mapped.is_empty():
        msg = (
            f"No usable samples remain after mapping labels for {', '.join(dataset_names)}; "
            f"check {paths.typst_symbols} or rerun `python/data.py prepare`"
        )
        raise ValueError(msg)

    # Freeze the sorted character order into compact numeric targets shared by all splits.
    classes: list[str] = mapped.get_column("label").unique().sort().to_list()
    label_to_index = {label: index for index, label in enumerate(classes)}
    mapped = mapped.select(
        "strokes",
        pl.col("label").replace_strict(label_to_index, return_dtype=pl.UInt32),
    )

    _, test_ratio, val_ratio = split_ratio
    if min_split_class_count is None:
        min_split_class_count = max(2, ceil(1 / test_ratio), ceil(1 / val_ratio))
    cache_key = split_cache_key(mapped, dataset_names, split_ratio, min_split_class_count)
    cache_dir = paths.dataset_splits_dir / cache_key
    train_dir = cache_dir / "train"
    test_dir = cache_dir / "test"
    val_dir = cache_dir / "val"

    if not cache_dir.is_dir():
        # Labels too small to reliably reach both evaluation splits remain training-only.
        label_counts = mapped.group_by("label").len()
        rare_labels = label_counts.filter(pl.col("len") < min_split_class_count).get_column("label")
        if 0 < len(rare_labels) < len(label_counts):
            rare = mapped.filter(pl.col("label").is_in(rare_labels))
            mapped = mapped.filter(~pl.col("label").is_in(rare_labels))
        else:
            rare = mapped.clear()

        splits = _split_frame(mapped, split_ratio)
        if not rare.is_empty():
            splits["train"] = pl.concat([splits["train"], rare])

        write_split_arrays(splits["train"], train_dir)
        write_split_arrays(splits["test"], test_dir)
        write_split_arrays(splits["val"], val_dir)

    return {
        "train": RenderedDataset(train_dir, image_size),
        "test": RenderedDataset(test_dir, image_size),
        "val": RenderedDataset(val_dir, image_size),
    }, classes
