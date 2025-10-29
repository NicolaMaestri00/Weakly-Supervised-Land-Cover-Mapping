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

# import datasets
# import models
# import ray_tuning
import scripting
# import utils


def exp_0_main(**kwargs) -> None:
    """Experiment 0: Main function."""

    for key, value in kwargs.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    scripting.logged_main(
        "Meta-parameters tuning",
        exp_0_main,
    )
