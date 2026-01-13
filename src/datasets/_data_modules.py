"""DataModule for Experiments."""

import glob
import logging
import os
import pathlib
import typing

import lightning as pl
import numpy as np
import pandas as pd
import rasterio as rio
import skimage
import torch.utils.data
from torch.utils.data import DataLoader

import datasets


class WeakSupervision_DM(pl.LightningDataModule):
    """DataModule for Weak Supervision Dataset."""

    def __init__(
        self,
        s2_path: str | pathlib.Path,
        hrlc_path: str | pathlib.Path,
        wc_path: str | pathlib.Path,
        bm_path: str | pathlib.Path,
        osm_path: str | pathlib.Path,
        canopy_path: str | pathlib.Path,
        mapper_path: str | pathlib.Path,
        split_path: str | pathlib.Path,
        patch_size: int = 9,
        batch_size: int = 128,
        recreate_splits: bool = False,
        save_splits: bool = False,
        split_strategy: typing.Literal["class_rndm", "rndm"] = "class_rndm",
        split_ratio: list = [0.6, 0.2, 0.2],
        subd_strat: str = "undersample",
        max_sample_class: int = 100,
        **kwargs,
    ):
        super().__init__()
        self.dir = {
            "s2": s2_path,
            "hrlc": hrlc_path,
            "wc": wc_path,
            "bm": bm_path,
            "osm": osm_path,
            "canopy": canopy_path,
            "mapper": mapper_path,
        }
        self.patch_size = patch_size
        self.batch_size = batch_size
        self.save_splits = True
        self.splits = {
            "path": split_path,
            "recreate": recreate_splits,
            "save": save_splits,
            "strategy": split_strategy,
            "ratio": split_ratio,
            "subd_strat": subd_strat,
            "max_sample_class": max_sample_class,
        }
        self.initial_setup()

    def initial_setup(self):
        """Set attributes for the dataset:
        - Load ground truth labels from all sources (HRLC, WorldCover, BioMass, OSM, Canopy Height)
        - Load hrlc legend (mappers, class names, number of classes)
        - Create transition matrices between coarse, inter and fine classes
        """

        # Load ground truth labels from all sources
        self.get_labels_gt()

        # Load hrlc legend (mappers, class names, number of classes)
        hrlc_labels = np.unique(self.hrlc_img)
        df_legend = pd.read_csv(self.dir["mapper"], sep=";")
        df_filtered = df_legend[df_legend["CLASS_CODE"].isin(hrlc_labels)]
        new_df, hrlc_class_names, hrlc_n_classes = (
            datasets.hierarchies_mapper_generator(df_filtered)
        )
        new_df.to_csv(self.dir["mapper"][:-4] + "_mapper.csv")
        self.hrlc_class_names = hrlc_class_names
        self.hrlc_n_classes = hrlc_n_classes
        self.hrlc_df = new_df
        self.hrlc_mapper_fine = {
            fine: int(new_df[new_df["original"] == fine]["LEVEL_3"].iloc[0])
            for fine in new_df["original"]
        }
        self.hrlc_mapper_inter = {
            inter: int(new_df[new_df["original"] == inter]["LEVEL_2"].iloc[0])
            for inter in new_df["original"]
        }
        self.hrlc_mapper_coarse = {
            coarse: int(new_df[new_df["original"] == coarse]["LEVEL_1"].iloc[0])
            for coarse in new_df["original"]
        }

        # Load WorldCover legend (mappers, class names, number of classes)
        self.wc_class_names = {
            "coarse": np.array(
                [
                    "Woody vegetated areas",
                    "Herbaceous vegetated areas",
                    "Non vegetated",
                ],
                dtype=object,
            ),
            "inter": np.array(
                [
                    "Tree cover broadleaf",
                    "Shrubs",
                    "Semi-natural vegetated areas",
                    "Managed vegetated areas",
                    "Terrestrial non-vegetated",
                    "Open water",
                ],
                dtype=object,
            ),
            "fine": np.array(
                [
                    "Tree cover",
                    "Shrubland",
                    "Grassland",
                    "Herbaceous wetland",
                    "Cropland",
                    "Bare areas",
                    "Built-up",
                    "Permanent water bodies",
                ],
                dtype=object,
            ),
        }
        self.wc_n_classes = {"coarse": 3, "inter": 6, "fine": 8}
        self.wc_df = pd.DataFrame(
            {
                "original": [10, 20, 30, 90, 40, 60, 50, 80],
                "LEVEL_1": [0, 0, 1, 1, 1, 2, 2, 2],
                "LEVEL_2": [0, 1, 2, 2, 3, 4, 4, 5],
                "LEVEL_3": [0, 1, 2, 3, 4, 5, 6, 7],
            }
        )

        self.wc_mapper_fine = {
            fine: int(self.wc_df[self.wc_df["original"] == fine]["LEVEL_3"].iloc[0])
            for fine in self.wc_df["original"]
        }
        self.wc_mapper_inter = {
            inter: int(self.wc_df[self.wc_df["original"] == inter]["LEVEL_2"].iloc[0])
            for inter in self.wc_df["original"]
        }
        self.wc_mapper_coarse = {
            coarse: int(self.wc_df[self.wc_df["original"] == coarse]["LEVEL_1"].iloc[0])
            for coarse in self.wc_df["original"]
        }

        # Load MapBiomass legend (mappers, class names, number of classes)
        self.bm_class_names = {
            "coarse": np.array(
                [
                    "Woody vegetated areas",
                    "Herbaceous vegetated areas",
                    "Non vegetated",
                ],
                dtype=object,
            ),
            "inter": np.array(
                [
                    "Tree cover broadleaf",
                    "Shrubs",
                    "Semi-natural vegetated areas",
                    "Managed vegetated areas",
                    "Terrestrial non-vegetated",
                    "Open water",
                ],
                dtype=object,
            ),
            "fine": np.array(
                [
                    "Forest Formation",
                    "Savanna Formation",
                    "Wetland",
                    "Grassland",
                    "Pasture",
                    "Agriculture",
                    "Forest Plantation",
                    "Mosaic of Uses",
                    "Non vegetated area",
                    "Water",
                ],
                dtype=object,
            ),
        }
        self.bm_n_classes = {"coarse": 3, "inter": 6, "fine": 10}
        self.bm_df = pd.DataFrame(
            {
                "original": [3, 9, 4, 11, 12, 15, 18, 21, 22, 26],
                "LEVEL_1": [0, 0, 0, 1, 1, 1, 1, 1, 2, 2],
                "LEVEL_2": [0, 0, 1, 2, 2, 3, 3, 3, 4, 5],
                "LEVEL_3": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            }
        )

        self.bm_mapper_fine = {
            fine: int(self.bm_df[self.bm_df["original"] == fine]["LEVEL_3"].iloc[0])
            for fine in self.bm_df["original"]
        }
        self.bm_mapper_inter = {
            inter: int(self.bm_df[self.bm_df["original"] == inter]["LEVEL_2"].iloc[0])
            for inter in self.bm_df["original"]
        }
        self.bm_mapper_coarse = {
            coarse: int(self.bm_df[self.bm_df["original"] == coarse]["LEVEL_1"].iloc[0])
            for coarse in self.bm_df["original"]
        }

        # Create transition matrices between coarse, inter and fine classes
        (
            self.Ts_HRLC,
            self.Ts_WC,
            self.Ts_BM,
            self.A_HRLC_WC,
            self.A_HRLC_BM,
            self.A_WC_BM,
            self.A_CH,
        ) = datasets.t_mat_generator(
            self.hrlc_n_classes,
            self.wc_n_classes,
            self.bm_n_classes,
            new_df,
            non_zeros=0.05,
        )

    def setup(self, stage=None):
        if not hasattr(self, "_setup_completed"):
            if (
                not os.path.exists(os.path.join(self.splits["path"], "train.npy"))
                or self.splits["recreate"]
            ):
                train_split, val_split, test_split = self.create_splits(
                    self.splits["save"]
                )
            else:
                train_split: typing.Sequence[int] = np.load(
                    os.path.join(self.splits["path"], "train.npy")
                )
                val_split: typing.Sequence[int] = np.load(
                    os.path.join(self.splits["path"], "val.npy")
                )
                # test_split: typing.Sequence[int] = np.load(
                #     os.path.join(self.splits["path"], "test.npy")
                # )
                test_split: typing.Sequence[int] = np.setdiff1d(  # type:ignore
                    np.arange(self.hrlc_windows.shape[0] * self.hrlc_windows.shape[1]),
                    np.union1d(train_split, val_split),
                )
            self.load_s2_ts()
            self.ds = datasets.WeakSupervision_DS(
                data_windows=self.ts_windows,
                hrlc_windows=self.hrlc_windows,
                wc_windows=self.wc_windows,
                bm_windows=self.bm_windows,
                osm_windows=self.osm_windows,
                canopy_windows=self.canopy_windows,
                hrlc_mapper_coarse=self.hrlc_mapper_coarse,
                hrlc_mapper_fine=self.hrlc_mapper_fine,
                hrlc_mapper_inter=self.hrlc_mapper_inter,
                wc_mapper_coarse=self.wc_mapper_coarse,
                wc_mapper_fine=self.wc_mapper_fine,
                wc_mapper_inter=self.wc_mapper_inter,
                bm_mapper_coarse=self.bm_mapper_coarse,
                bm_mapper_fine=self.bm_mapper_fine,
                bm_mapper_inter=self.bm_mapper_inter,
            )
            self.train_ds: torch.utils.data.Subset = torch.utils.data.Subset(
                self.ds, train_split
            )
            self.val_ds: torch.utils.data.Subset = torch.utils.data.Subset(
                self.ds, val_split
            )
            self.test_ds: torch.utils.data.Subset = torch.utils.data.Subset(
                self.ds, test_split
            )
            self._setup_completed = True

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            shuffle=True,
            batch_size=self.batch_size,
            num_workers=(os.cpu_count() or 1) // 2,
            prefetch_factor=4,
            pin_memory=True,
            drop_last=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            num_workers=(os.cpu_count() or 1) // 2,
            prefetch_factor=4,
            pin_memory=True,
            drop_last=False,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_ds,
            batch_size=self.batch_size,
            num_workers=(os.cpu_count() or 1) // 2,
            prefetch_factor=4,
            pin_memory=True,
            drop_last=False,
        )

    def get_labels_gt(self) -> None:
        """Load ground truth labels from all sources: HRLC, WorldCover, BioMass, OSM, Canopy Height."""

        # OSM Ground Truth
        with rio.open(self.dir["osm"]) as ds:
            self.osm_img = ds.read(1, out_dtype="uint8")
        self.osm_windows = np.squeeze(
            skimage.util.view_as_windows(
                self.osm_img,
                (self.patch_size, self.patch_size),
                step=self.patch_size,
            )
        )
        logging.info(
            f"OSM\t [osm_img\t {self.osm_img.shape},\t osm_windows\t {self.osm_windows.shape}]"
        )

        # HRLC Ground Truth
        with rio.open(self.dir["hrlc"]) as ds:
            self.hrlc_img = ds.read(1)
            self.hrlc_img[self.hrlc_img == 20] = 10
            self.hrlc_img[self.osm_img == 1] = 130
        self.hrlc_windows = np.squeeze(
            skimage.util.view_as_windows(
                self.hrlc_img,
                (self.patch_size, self.patch_size),
                step=self.patch_size,
            )
        )
        logging.info(
            f"HRLC\t [hrlc_img\t {self.hrlc_img.shape},\t hrlc_windows\t {self.hrlc_windows.shape}]"
        )

        # WorldCover Ground Truth
        with rio.open(self.dir["wc"]) as ds:
            self.wc_img = ds.read(1, out_dtype="uint8")
            self.wc_img[self.osm_img == 1] = 50
        self.wc_windows = np.squeeze(
            skimage.util.view_as_windows(
                self.wc_img,
                (self.patch_size, self.patch_size),
                step=self.patch_size,
            )
        )
        logging.info(
            f"WorldCover\t [wc_img\t {self.wc_img.shape},\t wc_windows\t {self.wc_windows.shape}]"
        )

        # BioMass Ground Truth
        with rio.open(self.dir["bm"]) as ds:
            self.bm_img = ds.read(1)
            self.bm_img[np.isin(self.bm_img, [19, 36])] = 18
            self.bm_img[np.isin(self.bm_img, [23, 24, 30, 25])] = 22
            self.bm_img[np.isin(self.bm_img, [31, 33])] = 26
            self.bm_img[np.isin(self.bm_img, [0, 27])] = 255
            self.bm_img[self.osm_img == 1] = 22
        self.bm_windows = np.squeeze(
            skimage.util.view_as_windows(
                self.bm_img,
                (self.patch_size, self.patch_size),
                step=self.patch_size,
            )
        )
        logging.info(
            f"BioMass\t [bm_img\t {self.bm_img.shape},\t bm_windows\t {self.bm_windows.shape}]"
        )

        # Canopy Height Ground Truth
        with rio.open(self.dir["canopy"]) as ds:
            self.canopy_img = ds.read(1)
        self.canopy_windows = np.squeeze(
            skimage.util.view_as_windows(
                self.canopy_img,
                (self.patch_size, self.patch_size),
                step=self.patch_size,
            )
        )
        logging.info(
            f"Canopy\t [canopy_img\t {self.canopy_img.shape},\t canopy_windows\t {self.canopy_windows.shape}]"
        )

    def load_s2_ts(self) -> None:
        """Load Sentinel-2 time series data from the tile directory.
        - Sets self.ts: Time series data as a numpy array (H, W, T, C)
        - Sets self.ts_windows: Windowed patches extracted from time series (H, W, T, C, H_p, W_p)
        """
        time_series = []
        data_dir = os.path.join(self.dir["s2"], "*.tif")
        file_paths = sorted(glob.glob(data_dir))
        for file_path in file_paths:
            with rio.open(file_path) as ds:
                time_series.append(np.expand_dims(ds.read(list(range(1, 11))), axis=0))
        self.ts = np.concatenate(time_series)
        self.ts_windows = np.squeeze(
            skimage.util.view_as_windows(
                self.ts,
                (self.ts.shape[0], self.ts.shape[1], self.patch_size, self.patch_size),
                step=self.patch_size,
            )
        )
        logging.info(
            f"Sentinel-2 TS\t [ts\t {self.ts.shape},\t ts_windows\t {self.ts_windows.shape}]"
        )

    def create_splits(self, save=True) -> typing.Sequence[int]:
        """Returns train, val and test indices based on the split strategy."""
        logging.info(f"Creating new splits with {self.splits['strategy']} strategy.")
        match self.splits["strategy"]:
            case "rndm":  # Random split, each ds might not contain all the classes
                total_samples = self.hrlc_windows.shape[0] * self.hrlc_windows.shape[1]
                idx_sel = np.random.choice(
                    np.arange(3),
                    total_samples,
                    p=self.splits["ratio"],
                    replace=True,
                )
                train_split = np.where(idx_sel == 0)[0]
                val_split = np.where(idx_sel == 1)[0]
                test_split = np.where(idx_sel == 2)[0]
            case (
                "class_rndm"
            ):  # Random split class-wise. Each ds contains all the classes present.
                train_split, val_split, test_split = datasets.class_wise_split(
                    self.hrlc_windows,  # fine labels
                    self.splits["ratio"],
                    weight=self.splits["subd_strat"],
                    max_samples=self.splits["max_sample_class"],
                )
            case _:
                raise NotImplementedError(
                    f"Split strategy {self.splits['strategy']} not implemented."
                )
        if save:
            os.makedirs(self.splits["path"], exist_ok=True)
            np.save(os.path.join(self.splits["path"], "train.npy"), train_split)
            np.save(os.path.join(self.splits["path"], "val.npy"), val_split)
            np.save(os.path.join(self.splits["path"], "test.npy"), test_split)
        return train_split.tolist(), val_split.tolist(), test_split.tolist()
