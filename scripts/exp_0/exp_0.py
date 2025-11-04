"""Experiment 0: Consensus for exploiting label hierarchy for Land Cover Mapping."""

import logging
import os
import pathlib
import shutil
import typing

import lightning as pl
from lightning.pytorch import callbacks
from lightning.pytorch.loggers import MLFlowLogger, WandbLogger
from ray.tune.integration.pytorch_lightning import TuneReportCheckpointCallback

import datasets

# import models
# import ray_tuning
import scripting
import utils


def exp_0_train(
    override_seed: int = 0,
    **kwargs,
) -> None:
    """Experiment 0: Training function."""

    # Reproducibility
    logging.info("=" * 60)
    logging.info("REPRODUCIBILITY")
    logging.info("=" * 60)
    pl.seed_everything(seed=override_seed, workers=True)
    logging.info(f"Seed set to {override_seed}.\n")

    # DataModule definition
    logging.info("=" * 60)
    logging.info("DATA MODULE SETUP")
    logging.info("=" * 60)

    ds_kwargs = kwargs["dataset"]
    dm = datasets.WeakSupervision_DM(**ds_kwargs)
    print()
    for k, v in dm.n_classes.items():
        print(k, v)
    print()
    for m in dm.Ts_HRLC + dm.Ts_WC:
        print(m.shape)
    print()
    dm.setup()
    kwargs["tags"]["Dataset"] = dm.__class__.__name__

    logging.info("DataModule setup complete.")
    logging.info(f"DataModule: {dm.__class__.__name__}")
    logging.info(f"Dataset: {dm.ds.__class__.__name__}\n")


def exp_0_main(**kwargs) -> None:
    """Experiment 0: Main function."""

    # Set seed for reproducibility
    pl.seed_everything(kwargs["seed"][0])

    # Set tags
    tags = dict()
    tags["Source"] = utils.get_rslab_workstation()
    kwargs["tags"] = tags

    # Launch training with each seed
    for final_seed in kwargs["seed"]:
        exp_0_train(**kwargs, override_seed=final_seed)


if __name__ == "__main__":
    scripting.main_wrapper(
        "Meta-parameters tuning",
        exp_0_main,
    )
