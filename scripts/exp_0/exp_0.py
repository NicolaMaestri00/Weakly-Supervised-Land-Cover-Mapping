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

import models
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
    dm.setup()
    kwargs["tags"]["Dataset"] = dm.__class__.__name__

    logging.info("DataModule setup complete.")
    logging.info(f"DataModule: {dm.__class__.__name__}")
    logging.info(f"Dataset: {dm.ds.__class__.__name__}\n")

    # Model definition
    logging.info("=" * 60)
    logging.info("MODEL SETUP")
    logging.info("=" * 60)

    if "lr" in kwargs:
        kwargs["model"]["lr"] = kwargs["lr"]
        kwargs["model"]["weight_decay"] = kwargs["weight_decay"]
        logging.info(f"Learning rate set to {kwargs['lr']}.")
        logging.info(f"Weight decay set to {kwargs['weight_decay']}.")
    else:
        logging.info("Learning rate and weight decay set to default values.")

    model_kwargs = kwargs["model"]
    model = models.Exp_0_Model(
        hrlc_num_classes=dm.hrlc_n_classes,
        train_ds_len=len(dm.train_ds),
        hrlc_trans_matrices=dm.Ts_HRLC,
        patch_size=dm.patch_size,
        batch_size=dm.batch_size,
        **model_kwargs,
    )
    kwargs["tags"]["Model"] = model.__class__.__name__

    logging.info("Model setup complete.")
    logging.info(f"Model: {model.__class__.__name__}\n")

    # Mlflow authentication and setup
    mlflow_tracking_uri = utils.mlflow_set_environ(kwargs["mlflow_config"])
    experiment_name = kwargs["experiment_name"]
    run_name = f"{kwargs['run_name']}_{override_seed}"

    target_metric = kwargs["trainer"]["target_metric"]
    callback_list = [
        callbacks.ModelCheckpoint(
            dirpath=os.path.join(os.getcwd(), "checkpoints"),
            filename=f"{kwargs['run_name']}_best",
            monitor=target_metric,
            save_top_k=1,
            mode=kwargs["trainer"]["mode"],
        ),
        callbacks.ModelCheckpoint(
            dirpath=os.path.join(os.getcwd(), "checkpoints"),
            filename=f"{kwargs['run_name']}_last",
        ),
    ]

    # Trainer setup
    logging.info("=" * 60)
    logging.info("TRAINER SETUP")
    logging.info("=" * 60)

    trainer = pl.Trainer(
        precision="16-mixed",
        max_epochs=kwargs["trainer"]["final_epochs"],
        check_val_every_n_epoch=1,
        inference_mode=True,
        log_every_n_steps=1,
        enable_progress_bar=True,
        # logger=MLFlowLogger(
        #     experiment_name=experiment_name,
        #     run_name=run_name,
        #     tracking_uri=mlflow_tracking_uri,
        #     tags=kwargs["tags"],
        # ),
        logger=WandbLogger(
            project=experiment_name,
            name=run_name,
            tags=kwargs["tags"],
        ),
        callbacks=callback_list,
    )
    logging.info("Trainer setup complete.\n")

    # Fit train and validation dataloaders
    logging.info("=" * 60)
    logging.info("TRAINING")
    logging.info("=" * 60)
    trainer.fit(model, datamodule=dm)
    logging.info("Training complete.")
    logging.info(f"Experiment name: {experiment_name}/{run_name}")
    logging.info(f"Best model path: checkpoints/{kwargs['run_name']}_best.ckpt")
    logging.info(f"Last model path: checkpoints/{kwargs['run_name']}_last.ckpt\n")

    checkpoint_path = os.path.join(
        os.getcwd(), f"checkpoints/{kwargs['run_name']}_best.ckpt"
    )

    # Final test
    logging.info("=" * 60)
    logging.info("FINAL TEST")
    logging.info("=" * 60)
    trainer.test(model, datamodule=dm, ckpt_path=checkpoint_path)
    logging.info("Final test complete.\n")

    # Optional: Explicitly finish the W&B run
    if trainer.logger:
        trainer.logger.experiment.finish()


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
