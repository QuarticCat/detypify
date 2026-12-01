from typing import cast, override

from lightning import LightningDataModule
from torch import float32
from torch.utils.data import DataLoader, Dataset

from detypify.config import DataSetName
from detypify.data.datasets import DatasetSplits, RenderedDataset, get_rendered_dataset_splits
from detypify.data.paths import DEFAULT_DATA_PATHS, DataPaths


class MathSymbolDataModule(LightningDataModule):
    """Build deterministic symbol splits and apply stage-specific image transforms."""

    splits: DatasetSplits

    def __init__(
        self,
        image_size: int,
        batch_size: int,
        num_workers: int,
        dataset_names: tuple[DataSetName, ...],
        paths: DataPaths = DEFAULT_DATA_PATHS,
    ):
        from torchvision.transforms import v2

        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.image_size = image_size
        self.dataset_names = dataset_names
        self.paths = paths

        # Keep cached samples as uint8 and apply augmentation on GPU after batch transfer.
        # Note: v2.RandomAffine on a 4D batch shares one random transform across the batch.
        self.train_augment = v2.RandomAffine(
            degrees=(-10, 10),
            translate=(0.1, 0.1),
            shear=10,
        )

    @override
    def setup(self, stage: str | None = None):
        if not hasattr(self, "splits"):
            self.splits = get_rendered_dataset_splits(self.dataset_names, self.image_size, paths=self.paths)

    @override
    def train_dataloader(self):
        return self._dataloader(self.splits.train, shuffle=True, persistent_workers=self.num_workers > 0)

    @override
    def val_dataloader(self):
        return self._dataloader(self.splits.val, shuffle=False, persistent_workers=self.num_workers > 0)

    @override
    def test_dataloader(self):
        return self._dataloader(self.splits.test, shuffle=False, persistent_workers=False)

    def _dataloader(self, dataset: RenderedDataset, *, shuffle: bool, persistent_workers: bool):
        """Create a loader with the worker and memory settings shared by every split."""
        return DataLoader(
            cast("Dataset", dataset),
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=persistent_workers,
        )

    @override
    def on_after_batch_transfer(self, batch, dataloader_idx):
        """Convert uint8 images to model inputs, augmenting training batches only."""
        # Lightning's ModelSummary passes model.example_input_array (a raw Tensor) through this hook.
        if not isinstance(batch, dict):
            return batch
        images = batch["image"].unsqueeze(1)
        if self.trainer and self.trainer.training:
            images = self.train_augment(images)
        batch["image"] = images.to(float32).div_(255.0)
        return batch
