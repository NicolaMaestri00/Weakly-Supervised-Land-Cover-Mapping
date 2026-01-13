"""Experiment 1.1 Tuning: Fine-tuning with coarse and intermediate labels."""

import logging
import os

import lightning as pl
import wandb
from lightning.pytorch import callbacks
from lightning.pytorch.loggers import MLFlowLogger, WandbLogger

import datasets
import models
import scripting
import utils


def exp_1_main(**kwargs) -> None:
    """Experiment 1: Main function."""

    # Set seed for reproducibility
    pl.seed_everything(kwargs["seed"][0])

    # Set tags
    tags = dict()
    tags["Source"] = utils.get_rslab_workstation()
    kwargs["tags"] = tags

    # Load pre-trained model from checkpoint
    try:
        logging.info("=" * 60)
        logging.info("LOADING MODEL FROM CHECKPOINTS")
        logging.info("=" * 60)
        checkpoint_path = kwargs["model"]["ckpt_path"]
        model = models.Exp_1_Model.load_from_checkpoint(
            checkpoint_path, **kwargs["model"]
        )
        # Freeze transition matrices except Coarse to Intermediate
        model.model.hrlc_trans_matrices[0].requires_grad = False
        model.model.hrlc_trans_matrices[1].requires_grad = False
        model.model.hrlc_trans_matrices[2].requires_grad = False

        logging.info("Model setup complete.")
        logging.info(f"Model: {model.__class__.__name__}\n")
    except FileNotFoundError:
        logging.error(f"Checkpoint path {checkpoint_path} does not exist.")
        raise
    except Exception as e:
        logging.error(f"Failed to load model: {e}")
        raise

    # DataModule definition
    logging.info("=" * 60)
    logging.info("DATA MODULE SETUP")
    logging.info("=" * 60)
    dm = datasets.WeakSupervision_DM(**kwargs["dataset"])
    dm.setup()
    kwargs["tags"]["Dataset"] = dm.__class__.__name__
    logging.info("DataModule setup complete.")
    logging.info(f"Dataset: {dm.__class__.__name__}\n")

    # Evaluate model before fine-tuning
    logging.info("=" * 60)
    logging.info("EVALUATION BEFORE FINE-TUNING")
    logging.info("=" * 60)
    baseline_logger = WandbLogger(
        project=kwargs["experiment_name"],
        name=f"{kwargs['run_name']}_before_finetuning",
    )
    baseline_trainer = pl.Trainer(
        precision="16-mixed",
        inference_mode=True,
        logger=baseline_logger,
        enable_progress_bar=True,
    )
    results_before = baseline_trainer.test(model, datamodule=dm)
    test_fine_f1_before = results_before[0]["test_hrlc_fine_f1"]
    wandb.log({"test_fine_f1_before": test_fine_f1_before})
    wandb.finish()
    logging.info(f"Fine F1 BEFORE fine-tuning: {test_fine_f1_before:.4f}\n")

    # Trainer
    logging.info("=" * 60)
    logging.info("TRAINER SET UP")
    logging.info("=" * 60)
    target_metric = kwargs["trainer"]["target_metric"]
    callback_list = [
        callbacks.ModelCheckpoint(
            os.path.join(os.getcwd(), "checkpoints"),
            filename=f"{kwargs['run_name']}_best",
            monitor=target_metric,
            save_top_k=1,
            mode=kwargs["trainer"]["mode"],
        ),
        callbacks.ModelCheckpoint(
            os.path.join(os.getcwd(), "checkpoints"),
            filename=f"{kwargs['run_name']}_last",
        ),
    ]
    trainer = pl.Trainer(
        precision="16-mixed",
        max_epochs=kwargs["trainer"]["tune_epochs"],
        check_val_every_n_epoch=1,
        inference_mode=True,
        log_every_n_steps=1,
        enable_progress_bar=True,
        logger=WandbLogger(
            project=kwargs["experiment_name"],
            name=f"{kwargs['run_name']}_after_finetuning",
        ),
        callbacks=callback_list,
    )
    logging.info("Trainer setup complete.\n")

    # Fine-tune on second dataset
    logging.info("=" * 60)
    logging.info("FINE-TUNING")
    logging.info("=" * 60)
    trainer.fit(model, datamodule=dm)
    logging.info("Fine-tuning complete.\n")

    # Evaluate model on the second dataset
    logging.info("=" * 60)
    logging.info("EVALUATION AFTER FINE-TUNING")
    logging.info("=" * 60)
    checkpoint_path = os.path.join(
        os.getcwd(), f"checkpoints/{kwargs['run_name']}_best.ckpt"
    )
    model = models.Exp_1_Model.load_from_checkpoint(checkpoint_path)
    results_after = trainer.test(model, datamodule=dm)
    test_fine_f1_after = results_after[0]["test_hrlc_fine_f1"]
    # wandb.log({"test_fine_f1_after": test_fine_f1_after})
    wandb.finish()
    logging.info(f"Fine F1 AFTER fine-tuning: {test_fine_f1_after:.4f}\n")

    # Optional: Explicitly finish the W&B run
    if trainer.logger:
        trainer.logger.experiment.finish()


if __name__ == "__main__":
    scripting.main_wrapper(
        "Meta-parameters tuning",
        exp_1_main,
    )
