"""Models for Experiments."""

import copy
import logging
import typing

import lightning as pl
import torch
import torch.nn.functional as F

import losses
import utils
from models._backbones import (
    Exp_1_backbone,
    Exp_2_backbone,
    Exp_backbone,
)


class Exp_1_Model(pl.LightningModule):
    """Experiment 0 Model"""

    def __init__(
        self,
        lr: float = 1e-3,
        weight_decay: float = 1e-6,
        hrlc_num_classes: dict = {"coarse": 5, "inter": 10, "fine": 20},
        train_ds_len: int = 0,
        patch_size: int = 9,
        hrlc_trans_matrices: list = [None],
        ce_weights: list[float] = [1.0, 1.0, 1.0],
        consensus: bool = False,
        consensus_weight: float = 0.5,
        batch_size: int = 128,
        **kwargs,
    ):
        super(Exp_1_Model, self).__init__()
        self.save_hyperparameters()

        # Confusion matrices
        conf_mat = [
            utils.ConfMatrix(num_classes=self.hparams.hrlc_num_classes[i], use_gpu=True)
            for n, i in enumerate(self.hparams.hrlc_num_classes.keys())
        ]
        self.train_mat = dict(
            base=copy.deepcopy(conf_mat), consensus=copy.deepcopy(conf_mat)
        )
        self.val_mat = dict(
            base=copy.deepcopy(conf_mat), consensus=copy.deepcopy(conf_mat)
        )
        self.test_mat = dict(
            base=copy.deepcopy(conf_mat), consensus=copy.deepcopy(conf_mat)
        )

        # Loss Functions
        self.loss = torch.nn.CrossEntropyLoss(ignore_index=255)
        self.jsd_loss = losses.JSD_Loss()
        self.ce_weights = {
            "hrlc_coarse": self.hparams.ce_weights[0],
            "hrlc_inter": self.hparams.ce_weights[1],
            "hrlc_fine": self.hparams.ce_weights[2],
        }

        # Model
        self.model = Exp_1_backbone(
            hrlc_num_classes=self.hparams.hrlc_num_classes,
            norm_layer=torch.nn.LayerNorm,
            hrlc_trans_matrices=self.hparams.hrlc_trans_matrices,
            window_sizes=[(5, 5), (5, 5), (5, 5)],
            **self.hparams.get("swinbackbone", {}),
        )

    def training_step(self, train_batch, batch_idx):
        x, tar = train_batch["s2"], {
            "hrlc_coarse": train_batch["hrlc_coarse"],
            "hrlc_inter": train_batch["hrlc_inter"],
            "hrlc_fine": train_batch["hrlc_fine"],
        }
        y = self.model(x)

        # Loss calculation
        loss = sum(
            self.loss(y[k], tar[k]) * w for k, w in self.ce_weights.items() if w != 0
        )
        consensus_pred = {}
        if self.hparams.consensus:
            y_cropped = {k: v[:, :, 2:-2, 2:-2] for k, v in y.items()}
            consensus_loss, consensus_pred = self.calculate_consensus(y_cropped)
            loss += consensus_loss * self.hparams.consensus_weight

        self.update_matrices(
            reset=False, y=y, consensus=consensus_pred, tar=tar, stage="train"
        )
        self.log("train_loss", loss, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, val_batch, batch_idx):
        x, tar = val_batch["s2"], {
            "hrlc_coarse": val_batch["hrlc_coarse"],
            "hrlc_inter": val_batch["hrlc_inter"],
            "hrlc_fine": val_batch["hrlc_fine"],
        }
        y = self.model(x)

        # Loss calculation
        loss = sum(
            self.loss(y[k], tar[k]) * w for k, w in self.ce_weights.items() if w != 0
        )
        consensus_pred = {}
        if self.hparams.consensus:
            y_cropped = {k: v[:, :, 2:-2, 2:-2] for k, v in y.items()}
            consensus_loss, consensus_pred = self.calculate_consensus(y_cropped)
            loss += consensus_loss * self.hparams.consensus_weight

        self.update_matrices(
            reset=False, y=y, consensus=consensus_pred, tar=tar, stage="val"
        )
        self.log("val_loss", loss, on_step=False, on_epoch=True)
        return loss

    def test_step(self, test_batch, batch_idx):
        x, tar = test_batch["s2"], {
            "hrlc_coarse": test_batch["hrlc_coarse"],
            "hrlc_inter": test_batch["hrlc_inter"],
            "hrlc_fine": test_batch["hrlc_fine"],
        }
        y = self.model(x)

        # Loss calculation
        loss = sum(
            self.loss(y[k], tar[k]) * w for k, w in self.ce_weights.items() if w != 0
        )
        consensus_pred = {}
        if self.hparams.consensus:
            y_cropped = {k: v[:, :, 2:-2, 2:-2] for k, v in y.items()}
            consensus_loss, consensus_pred = self.calculate_consensus(y_cropped)
            loss += consensus_loss * self.hparams.consensus_weight

        self.update_matrices(
            reset=False, y=y, consensus=consensus_pred, tar=tar, stage="test"
        )
        self.log("test_loss", loss, on_step=False, on_epoch=True)
        return loss

    def on_train_epoch_end(self):
        """Logs metrics (OA, F1) and resets confusion matrices after the training epoch."""
        training_metrics = self.log_matrices("train")
        self.log_dict(
            training_metrics,
            on_step=False,
            on_epoch=True,
        )
        logging.info(
            f"Epoch {self.current_epoch} - Training metrics: {training_metrics}"
        )
        self.update_matrices(reset=True, stage="train")

    def on_validation_epoch_end(self):
        """Logs metrics (OA, F1) and resets confusion matrices after the validation epoch."""
        validation_metrics = self.log_matrices("val")
        self.log_dict(
            validation_metrics,
            on_step=False,
            on_epoch=True,
        )
        logging.info(
            f"Epoch {self.current_epoch} - Validation metrics: {validation_metrics}"
        )
        self.update_matrices(reset=True, stage="val")

    def on_test_epoch_end(self):
        """Logs metrics (OA, F1) and resets confusion matrices after the test epoch."""
        test_metrics = self.log_matrices("test")
        self.log_dict(
            test_metrics,
            on_step=False,
            on_epoch=True,
        )
        logging.info(f"Test metrics: {test_metrics}")
        self.update_matrices(reset=True, stage="test")

    def configure_optimizers(self):
        """Configures the optimizer and learning rate scheduler."""

        optimizer = torch.optim.AdamW(
            [
                dict(
                    params=self.model.parameters(),
                    lr=self.hparams.lr,
                    weight_decay=self.hparams.weight_decay,
                )
            ]
        )
        scheduler = utils.create_lr_scheduler(
            optimizer,
            num_step=self.hparams.train_ds_len // self.hparams.batch_size,
            epochs=self.hparams.get("model", {}).get("final_epochs", 100),
            warmup=True,
            warmup_epochs=2,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    def update_matrices(
        self,
        reset: bool,
        y: dict = {},
        consensus: dict = {},
        tar: dict = {},
        stage: str = "",
    ):
        """Updates/Resets confusion matrices for the given stage."""

        hierarchical_levels = ["hrlc_coarse", "hrlc_inter", "hrlc_fine"]
        match stage:
            case "train":
                conf_mat = self.train_mat
            case "val":
                conf_mat = self.val_mat
            case "test":
                conf_mat = self.test_mat
            case _:
                raise NotImplementedError(
                    f"Update of confusion matrices in stage {stage} not implemented."
                )
        if reset:
            for i, n in enumerate(hierarchical_levels):
                conf_mat["base"][i].reset()
                conf_mat["consensus"][i].reset()
            return

        for i, n in enumerate(y.keys()):
            conf_mat["base"][i].add(tar[n], y[n].max(1)[1])
            if self.hparams.consensus:
                conf_mat["consensus"][i].add(
                    tar[n][:, 2:-2, 2:-2], consensus[n].max(1)[1]
                )

    def log_matrices(
        self,
        stage: str = "",
    ) -> dict:
        """Returns Overall Accuracy and F1 for each hierarchical level for the given stage."""

        hierarchical_levels = ["hrlc_coarse", "hrlc_inter", "hrlc_fine"]
        match stage:
            case "train":
                conf_mat = self.train_mat
            case "val":
                conf_mat = self.val_mat
            case "test":
                conf_mat = self.test_mat
            case _:
                raise NotImplementedError(
                    f"Update of confusion matrices in stage {stage} not implemented."
                )
        stage_results = {}
        for n, i in enumerate(hierarchical_levels):
            stage_results.update(
                {
                    f"{stage}_{i}_acc": conf_mat["base"][n].get_oa(),
                }
            )
            stage_results.update(
                {
                    f"{stage}_{i}_f1": conf_mat["base"][n].get_f1(),
                }
            )
            if self.hparams.consensus:
                stage_results.update(
                    {
                        f"{stage}_{i}_consensus_acc": conf_mat["consensus"][n].get_oa(),
                    }
                )
                stage_results.update(
                    {
                        f"{stage}_{i}_consensus_f1": conf_mat["consensus"][n].get_f1(),
                    }
                )
        return stage_results

    def calculate_consensus(self, y: dict) -> typing.Tuple:
        # Get transition matrices
        t_mat = self.model.hrlc_trans_matrices
        t_mat = [(t.view(-1).log_softmax(0).view(*t.shape)) for t in t_mat[:3]]
        t_mat.extend([t.T for t in t_mat])
        # Get penalties and consensus predictions
        penalty_coarse, coarse_consensus = self.jsd_loss(
            y["hrlc_coarse"], y["hrlc_inter"], y["hrlc_fine"], t_mat[0], t_mat[2]
        )
        penalty_inter, inter_consensus = self.jsd_loss(
            y["hrlc_inter"], y["hrlc_coarse"], y["hrlc_fine"], t_mat[3], t_mat[1]
        )
        penalty_fine, fine_consensus = self.jsd_loss(
            y["hrlc_fine"], y["hrlc_inter"], y["hrlc_coarse"], t_mat[4], t_mat[5]
        )
        consensus = dict(
            hrlc_coarse=coarse_consensus,
            hrlc_inter=inter_consensus,
            hrlc_fine=fine_consensus,
        )
        penalty = (penalty_coarse + penalty_inter + penalty_fine) / 3
        return (penalty, consensus)


class Exp_2_Model(pl.LightningModule):
    """Experiment 2 Model"""

    def __init__(
        self,
        lr: float = 1e-3,
        weight_decay: float = 1e-6,
        hrlc_num_classes: dict = {"coarse": 5, "inter": 10, "fine": 20},
        wc_num_classes: dict = {"coarse": 5, "inter": 10, "fine": 20},
        train_ds_len: int = 0,
        patch_size: int = 9,
        hrlc_trans_matrices: list = [None],
        wc_trans_matrices=[None],
        hrlc_wc_align_matrices=[None],
        ce_weights: list[float] = [1.0, 1.0, 1.0],
        consensus: bool = False,
        consensus_weight: float = 0.5,
        batch_size: int = 128,
        **kwargs,
    ):
        super(Exp_2_Model, self).__init__()
        self.save_hyperparameters()

        # Confusion matrices
        conf_mat_hrlc = [
            utils.ConfMatrix(num_classes=self.hparams.hrlc_num_classes[i], use_gpu=True)
            for n, i in enumerate(self.hparams.hrlc_num_classes.keys())
        ]
        self.train_mat_hrlc = dict(
            base=copy.deepcopy(conf_mat_hrlc), consensus=copy.deepcopy(conf_mat_hrlc)
        )
        self.val_mat_hrlc = dict(
            base=copy.deepcopy(conf_mat_hrlc), consensus=copy.deepcopy(conf_mat_hrlc)
        )
        self.test_mat_hrlc = dict(
            base=copy.deepcopy(conf_mat_hrlc), consensus=copy.deepcopy(conf_mat_hrlc)
        )

        conf_mat_wc = [
            utils.ConfMatrix(num_classes=self.hparams.wc_num_classes[i], use_gpu=True)
            for n, i in enumerate(self.hparams.wc_num_classes.keys())
        ]
        self.train_mat_wc = dict(
            base=copy.deepcopy(conf_mat_wc), consensus=copy.deepcopy(conf_mat_wc)
        )
        self.val_mat_wc = dict(
            base=copy.deepcopy(conf_mat_wc), consensus=copy.deepcopy(conf_mat_wc)
        )
        self.test_mat_wc = dict(
            base=copy.deepcopy(conf_mat_wc), consensus=copy.deepcopy(conf_mat_wc)
        )

        # Loss Functions
        self.loss = torch.nn.CrossEntropyLoss(ignore_index=255)
        self.jsd_loss = losses.JSD_Loss()
        self.jsd_loss_transition = losses.JSD_loss_test_1()
        self.ce_weights = {
            "hrlc_coarse": self.hparams.ce_weights[0],
            "hrlc_inter": self.hparams.ce_weights[1],
            "hrlc_fine": self.hparams.ce_weights[2],
            "wc_coarse": self.hparams.ce_weights[0],
            "wc_inter": self.hparams.ce_weights[1],
            "wc_fine": self.hparams.ce_weights[2],
        }

        # Model
        self.model = Exp_2_backbone(
            hrlc_num_classes=self.hparams.hrlc_num_classes,
            wc_num_classes=self.hparams.wc_num_classes,
            norm_layer=torch.nn.LayerNorm,
            hrlc_trans_matrices=self.hparams.hrlc_trans_matrices,
            wc_trans_matrices=self.hparams.wc_trans_matrices,
            hrlc_wc_align_matrices=self.hparams.hrlc_wc_align_matrices,
            window_sizes=[(5, 5), (5, 5), (5, 5)],
            **self.hparams.get("swinbackbone", {}),
        )

    def training_step(self, train_batch, batch_idx):
        x, tar = train_batch["s2"], {
            "hrlc_coarse": train_batch["hrlc_coarse"],
            "hrlc_inter": train_batch["hrlc_inter"],
            "hrlc_fine": train_batch["hrlc_fine"],
            "wc_coarse": train_batch["wc_coarse"],
            "wc_inter": train_batch["wc_inter"],
            "wc_fine": train_batch["wc_fine"],
        }
        y = self.model(x)

        # Loss calculation
        loss = sum(
            self.loss(y[k], tar[k]) * w for k, w in self.ce_weights.items() if w != 0
        )
        hrlc_consensus_pred = {}
        wc_consensus_pred = {}
        if self.hparams.consensus:
            y_cropped = {k: v[:, :, 2:-2, 2:-2] for k, v in y.items()}
            consensus_loss, hrlc_consensus_pred, wc_consensus_pred = (
                self.calculate_consensus(y_cropped)
            )
            loss += consensus_loss * self.hparams.consensus_weight

        self.update_matrices(
            reset=False,
            y=y,
            hrlc_consensus=hrlc_consensus_pred,
            wc_consensus=wc_consensus_pred,
            tar=tar,
            stage="train",
        )
        self.log("train_loss", loss, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, val_batch, batch_idx):
        x, tar = val_batch["s2"], {
            "hrlc_coarse": val_batch["hrlc_coarse"],
            "hrlc_inter": val_batch["hrlc_inter"],
            "hrlc_fine": val_batch["hrlc_fine"],
            "wc_coarse": val_batch["wc_coarse"],
            "wc_inter": val_batch["wc_inter"],
            "wc_fine": val_batch["wc_fine"],
        }
        y = self.model(x)

        # Loss calculation
        loss = sum(
            self.loss(y[k], tar[k]) * w for k, w in self.ce_weights.items() if w != 0
        )
        hrlc_consensus_pred = {}
        wc_consensus_pred = {}
        if self.hparams.consensus:
            y_cropped = {k: v[:, :, 2:-2, 2:-2] for k, v in y.items()}
            consensus_loss, hrlc_consensus_pred, wc_consensus_pred = (
                self.calculate_consensus(y_cropped)
            )
            loss += consensus_loss * self.hparams.consensus_weight

        self.update_matrices(
            reset=False,
            y=y,
            hrlc_consensus=hrlc_consensus_pred,
            wc_consensus=wc_consensus_pred,
            tar=tar,
            stage="val",
        )
        self.log("val_loss", loss, on_step=False, on_epoch=True)
        return loss

    def test_step(self, test_batch, batch_idx):
        x, tar = test_batch["s2"], {
            "hrlc_coarse": test_batch["hrlc_coarse"],
            "hrlc_inter": test_batch["hrlc_inter"],
            "hrlc_fine": test_batch["hrlc_fine"],
            "wc_coarse": test_batch["wc_coarse"],
            "wc_inter": test_batch["wc_inter"],
            "wc_fine": test_batch["wc_fine"],
        }
        y = self.model(x)

        # Loss calculation
        loss = sum(
            self.loss(y[k], tar[k]) * w for k, w in self.ce_weights.items() if w != 0
        )
        hrlc_consensus_pred = {}
        wc_consensus_pred = {}
        if self.hparams.consensus:
            y_cropped = {k: v[:, :, 2:-2, 2:-2] for k, v in y.items()}
            consensus_loss, hrlc_consensus_pred, wc_consensus_pred = (
                self.calculate_consensus(y_cropped)
            )
            loss += consensus_loss * self.hparams.consensus_weight

        self.update_matrices(
            reset=False,
            y=y,
            hrlc_consensus=hrlc_consensus_pred,
            wc_consensus=wc_consensus_pred,
            tar=tar,
            stage="test",
        )
        self.log("test_loss", loss, on_step=False, on_epoch=True)
        return loss

    def on_train_epoch_end(self):
        """Logs metrics (OA, F1) and resets confusion matrices after the training epoch."""
        training_metrics = self.log_matrices("train")
        self.log_dict(
            training_metrics,
            on_step=False,
            on_epoch=True,
        )
        logging.info(
            f"Epoch {self.current_epoch} - Training metrics: {training_metrics}"
        )
        self.update_matrices(reset=True, stage="train")

    def on_validation_epoch_end(self):
        """Logs metrics (OA, F1) and resets confusion matrices after the validation epoch."""
        validation_metrics = self.log_matrices("val")
        self.log_dict(
            validation_metrics,
            on_step=False,
            on_epoch=True,
        )
        logging.info(
            f"Epoch {self.current_epoch} - Validation metrics: {validation_metrics}"
        )
        self.update_matrices(reset=True, stage="val")

    def on_test_epoch_end(self):
        """Logs metrics (OA, F1) and resets confusion matrices after the test epoch."""
        test_metrics = self.log_matrices("test")
        self.log_dict(
            test_metrics,
            on_step=False,
            on_epoch=True,
        )
        logging.info(f"Test metrics: {test_metrics}")
        self.update_matrices(reset=True, stage="test")

    def configure_optimizers(self):
        """Configures the optimizer and learning rate scheduler."""

        optimizer = torch.optim.AdamW(
            [
                dict(
                    params=self.model.parameters(),
                    lr=self.hparams.lr,
                    weight_decay=self.hparams.weight_decay,
                )
            ]
        )
        scheduler = utils.create_lr_scheduler(
            optimizer,
            num_step=self.hparams.train_ds_len // self.hparams.batch_size,
            epochs=self.hparams.get("model", {}).get("final_epochs", 100),
            warmup=True,
            warmup_epochs=2,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    def update_matrices(
        self,
        reset: bool,
        y: dict = {},
        hrlc_consensus: dict = {},
        wc_consensus: dict = {},
        tar: dict = {},
        stage: str = "",
    ):
        """Updates/Resets confusion matrices for the given stage."""

        # Update hrlc_conf_mat
        hierarchical_levels = ["hrlc_coarse", "hrlc_inter", "hrlc_fine"]
        match stage:
            case "train":
                conf_mat = self.train_mat_hrlc
            case "val":
                conf_mat = self.val_mat_hrlc
            case "test":
                conf_mat = self.test_mat_hrlc
            case _:
                raise NotImplementedError(
                    f"Update of confusion matrices in stage {stage} not implemented."
                )
        if reset:
            for i, n in enumerate(hierarchical_levels):
                conf_mat["base"][i].reset()
                conf_mat["consensus"][i].reset()
            return

        for i, n in enumerate(hierarchical_levels):
            conf_mat["base"][i].add(tar[n], y[n].max(1)[1])
            if self.hparams.consensus:
                conf_mat["consensus"][i].add(
                    tar[n][:, 2:-2, 2:-2], hrlc_consensus[n].max(1)[1]
                )

        # Update wc_conf_mat
        hierarchical_levels = ["wc_coarse", "wc_inter", "wc_fine"]
        match stage:
            case "train":
                conf_mat = self.train_mat_wc
            case "val":
                conf_mat = self.val_mat_wc
            case "test":
                conf_mat = self.test_mat_wc
            case _:
                raise NotImplementedError(
                    f"Update of confusion matrices in stage {stage} not implemented."
                )
        if reset:
            for i, n in enumerate(hierarchical_levels):
                conf_mat["base"][i].reset()
                conf_mat["consensus"][i].reset()
            return

        for i, n in enumerate(hierarchical_levels):
            conf_mat["base"][i].add(tar[n], y[n].max(1)[1])
            if self.hparams.consensus:
                conf_mat["consensus"][i].add(
                    tar[n][:, 2:-2, 2:-2], wc_consensus[n].max(1)[1]
                )

    def log_matrices(
        self,
        stage: str = "",
    ) -> dict:
        """Returns Overall Accuracy and F1 for each hierarchical level for the given stage."""

        stage_results = {}

        # Log hrlc metrics
        hierarchical_levels = ["hrlc_coarse", "hrlc_inter", "hrlc_fine"]
        match stage:
            case "train":
                conf_mat = self.train_mat_hrlc
            case "val":
                conf_mat = self.val_mat_hrlc
            case "test":
                conf_mat = self.test_mat_hrlc
            case _:
                raise NotImplementedError(
                    f"Update of confusion matrices in stage {stage} not implemented."
                )
        for n, i in enumerate(hierarchical_levels):
            stage_results.update(
                {
                    f"{stage}_{i}_acc": conf_mat["base"][n].get_oa(),
                }
            )
            stage_results.update(
                {
                    f"{stage}_{i}_f1": conf_mat["base"][n].get_f1(),
                }
            )
            if self.hparams.consensus:
                stage_results.update(
                    {
                        f"{stage}_{i}_consensus_acc": conf_mat["consensus"][n].get_oa(),
                    }
                )
                stage_results.update(
                    {
                        f"{stage}_{i}_consensus_f1": conf_mat["consensus"][n].get_f1(),
                    }
                )

        # Log wc metrics
        hierarchical_levels = ["wc_coarse", "wc_inter", "wc_fine"]
        match stage:
            case "train":
                conf_mat = self.train_mat_wc
            case "val":
                conf_mat = self.val_mat_wc
            case "test":
                conf_mat = self.test_mat_wc
            case _:
                raise NotImplementedError(
                    f"Update of confusion matrices in stage {stage} not implemented."
                )
        for n, i in enumerate(hierarchical_levels):
            stage_results.update(
                {
                    f"{stage}_{i}_acc": conf_mat["base"][n].get_oa(),
                }
            )
            stage_results.update(
                {
                    f"{stage}_{i}_f1": conf_mat["base"][n].get_f1(),
                }
            )
            if self.hparams.consensus:
                stage_results.update(
                    {
                        f"{stage}_{i}_consensus_acc": conf_mat["consensus"][n].get_oa(),
                    }
                )
                stage_results.update(
                    {
                        f"{stage}_{i}_consensus_f1": conf_mat["consensus"][n].get_f1(),
                    }
                )

        return stage_results

    def calculate_consensus(self, y: dict) -> typing.Tuple:
        # HRLC Consensus
        # Get transition matrices
        t_mat = self.model.hrlc_trans_matrices
        t_mat = [(t.view(-1).log_softmax(0).view(*t.shape)) for t in t_mat[:3]]
        t_mat.extend([t.T for t in t_mat])
        # Get penalties and consensus predictions
        hrlc_penalty_coarse, hrlc_coarse_consensus = self.jsd_loss(
            y["hrlc_coarse"], y["hrlc_inter"], y["hrlc_fine"], t_mat[0], t_mat[2]
        )
        hrlc_penalty_inter, hrlc_inter_consensus = self.jsd_loss(
            y["hrlc_inter"], y["hrlc_coarse"], y["hrlc_fine"], t_mat[3], t_mat[1]
        )
        hrlc_penalty_fine, hrlc_fine_consensus = self.jsd_loss(
            y["hrlc_fine"], y["hrlc_inter"], y["hrlc_coarse"], t_mat[4], t_mat[5]
        )
        hrlc_consensus = dict(
            hrlc_coarse=hrlc_coarse_consensus,
            hrlc_inter=hrlc_inter_consensus,
            hrlc_fine=hrlc_fine_consensus,
        )
        hrlc_penalty = (
            hrlc_penalty_coarse + hrlc_penalty_inter + hrlc_penalty_fine
        ) / 3

        # WC Consensus
        # Get transition matrices
        t_mat = self.model.wc_trans_matrices
        t_mat = [(t.view(-1).log_softmax(0).view(*t.shape)) for t in t_mat[:3]]
        t_mat.extend([t.T for t in t_mat])
        # Get penalties and consensus predictions
        wc_penalty_coarse, wc_coarse_consensus = self.jsd_loss(
            y["wc_coarse"], y["wc_inter"], y["wc_fine"], t_mat[0], t_mat[2]
        )
        wc_penalty_inter, wc_inter_consensus = self.jsd_loss(
            y["wc_inter"], y["wc_coarse"], y["wc_fine"], t_mat[3], t_mat[1]
        )
        wc_penalty_fine, wc_fine_consensus = self.jsd_loss(
            y["wc_fine"], y["wc_inter"], y["wc_coarse"], t_mat[4], t_mat[5]
        )
        wc_consensus = dict(
            wc_coarse=wc_coarse_consensus,
            wc_inter=wc_inter_consensus,
            wc_fine=wc_fine_consensus,
        )
        wc_penalty = (wc_penalty_coarse + wc_penalty_inter + wc_penalty_fine) / 3

        # HRLC - WC Alignment Consensus
        # Get transition matrices
        t_mat = self.model.hrlc_wc_align_matrices
        t_mat = [(t.view(-1).log_softmax(0).view(*t.shape)) for t in t_mat[:3]]
        # Get alignment penalties
        align_penalty_coarse, _ = self.jsd_loss_transition(
            y["hrlc_coarse"],
            y["wc_coarse"],
            t_mat[0],
        )
        align_penalty_inter, _ = self.jsd_loss_transition(
            y["hrlc_inter"],
            y["wc_inter"],
            t_mat[1],
        )
        align_penalty_fine, _ = self.jsd_loss_transition(
            y["hrlc_fine"],
            y["wc_fine"],
            t_mat[2],
        )
        align_penalty = (
            align_penalty_coarse + align_penalty_inter + align_penalty_fine
        ) / 3

        penalty = hrlc_penalty + wc_penalty + align_penalty

        return (penalty, hrlc_consensus, wc_consensus)


class Exp_Model(pl.LightningModule):
    """Experiment 2 Model"""

    def __init__(
        self,
        hrlc_n_classes: dict = {"coarse": 3, "inter": 6, "fine": 11},
        wc_n_classes: dict = {"coarse": 3, "inter": 6, "fine": 8},
        bm_n_classes: dict = {"coarse": 3, "inter": 6, "fine": 10},
        hrlc_trans_matrices: list = [None],
        wc_trans_matrices: list = [None],
        bm_trans_matrices: list = [None],
        hrlc_wc_align_matrices: list = [None],
        hrlc_bm_align_matrices: list = [None],
        wc_bm_align_matrices: list = [None],
        ch_align_matrices: list = [None],
        lr: float = 1e-3,
        weight_decay: float = 1e-6,
        train_ds_len: int = 13480,
        batch_size: int = 128,
        ce_weights: list[float] = [1.0, 1.0, 1.0],
        consensus: bool = False,
        consensus_weight: float = 0.5,
        patch_size: int = 9,
        **kwargs,
    ):
        super(Exp_Model, self).__init__()
        self.save_hyperparameters()

        # HRLC Confusion matrices
        conf_mat_hrlc = [
            utils.ConfMatrix(num_classes=self.hparams.hrlc_n_classes[i], use_gpu=True)
            for n, i in enumerate(self.hparams.hrlc_n_classes.keys())
        ]
        self.train_mat_hrlc = dict(
            base=copy.deepcopy(conf_mat_hrlc), consensus=copy.deepcopy(conf_mat_hrlc)
        )
        self.val_mat_hrlc = dict(
            base=copy.deepcopy(conf_mat_hrlc), consensus=copy.deepcopy(conf_mat_hrlc)
        )
        self.test_mat_hrlc = dict(
            base=copy.deepcopy(conf_mat_hrlc), consensus=copy.deepcopy(conf_mat_hrlc)
        )

        # WC Confusion matrices
        conf_mat_wc = [
            utils.ConfMatrix(num_classes=self.hparams.wc_n_classes[i], use_gpu=True)
            for n, i in enumerate(self.hparams.wc_n_classes.keys())
        ]
        self.train_mat_wc = dict(
            base=copy.deepcopy(conf_mat_wc), consensus=copy.deepcopy(conf_mat_wc)
        )
        self.val_mat_wc = dict(
            base=copy.deepcopy(conf_mat_wc), consensus=copy.deepcopy(conf_mat_wc)
        )
        self.test_mat_wc = dict(
            base=copy.deepcopy(conf_mat_wc), consensus=copy.deepcopy(conf_mat_wc)
        )

        # BM Confusion matrices
        conf_mat_bm = [
            utils.ConfMatrix(num_classes=self.hparams.bm_n_classes[i], use_gpu=True)
            for n, i in enumerate(self.hparams.bm_n_classes.keys())
        ]
        self.train_mat_bm = dict(
            base=copy.deepcopy(conf_mat_bm), consensus=copy.deepcopy(conf_mat_bm)
        )
        self.val_mat_bm = dict(
            base=copy.deepcopy(conf_mat_bm), consensus=copy.deepcopy(conf_mat_bm)
        )
        self.test_mat_bm = dict(
            base=copy.deepcopy(conf_mat_bm), consensus=copy.deepcopy(conf_mat_bm)
        )

        # Loss Functions
        self.loss = torch.nn.CrossEntropyLoss(ignore_index=255)
        self.jsd_loss = losses.JSD_Loss()
        self.jsd_loss_transition = losses.JSD_loss_test_1()
        self.ce_weights = {
            "hrlc_coarse": self.hparams.ce_weights[0],
            "hrlc_inter": self.hparams.ce_weights[1],
            "hrlc_fine": self.hparams.ce_weights[2],
            "wc_coarse": self.hparams.ce_weights[0],
            "wc_inter": self.hparams.ce_weights[1],
            "wc_fine": self.hparams.ce_weights[2],
            "bm_coarse": self.hparams.ce_weights[0],
            "bm_inter": self.hparams.ce_weights[1],
            "bm_fine": self.hparams.ce_weights[2],
        }

        # Model
        self.model = Exp_backbone(
            hrlc_n_classes=self.hparams.hrlc_n_classes,
            wc_n_classes=self.hparams.wc_n_classes,
            bm_n_classes=self.hparams.bm_n_classes,
            hrlc_trans_matrices=self.hparams.hrlc_trans_matrices,
            wc_trans_matrices=self.hparams.wc_trans_matrices,
            bm_trans_matrices=self.hparams.bm_trans_matrices,
            hrlc_wc_align_matrices=self.hparams.hrlc_wc_align_matrices,
            hrlc_bm_align_matrices=self.hparams.hrlc_bm_align_matrices,
            wc_bm_align_matrices=self.hparams.wc_bm_align_matrices,
            ch_align_matrices=self.hparams.ch_align_matrices,
            norm_layer=torch.nn.LayerNorm,
            window_sizes=[(5, 5), (5, 5), (5, 5)],
            **self.hparams.get("swinbackbone", {}),
        )

    def training_step(self, train_batch, batch_idx):
        x, tar = train_batch["s2"], {
            "hrlc_coarse": train_batch["hrlc_coarse"],
            "hrlc_inter": train_batch["hrlc_inter"],
            "hrlc_fine": train_batch["hrlc_fine"],
            "wc_coarse": train_batch["wc_coarse"],
            "wc_inter": train_batch["wc_inter"],
            "wc_fine": train_batch["wc_fine"],
            "bm_coarse": train_batch["bm_coarse"],
            "bm_inter": train_batch["bm_inter"],
            "bm_fine": train_batch["bm_fine"],
        }
        y = self.model(x)

        # Loss calculation
        loss = sum(
            self.loss(y[k], tar[k]) * w for k, w in self.ce_weights.items() if w != 0
        )
        hrlc_consensus_pred = {}
        wc_consensus_pred = {}
        bm_consensus_pred = {}
        if self.hparams.consensus:
            y_cropped = {k: v[:, :, 2:-2, 2:-2] for k, v in y.items()}
            (
                consensus_loss,
                hrlc_consensus_pred,
                wc_consensus_pred,
                bm_consensus_pred,
            ) = self.calculate_consensus(y_cropped)
            loss += consensus_loss * self.hparams.consensus_weight

        self.update_matrices(
            reset=False,
            y=y,
            hrlc_consensus=hrlc_consensus_pred,
            wc_consensus=wc_consensus_pred,
            bm_consensus=bm_consensus_pred,
            tar=tar,
            stage="train",
        )
        self.log("train_loss", loss, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, val_batch, batch_idx):
        x, tar = val_batch["s2"], {
            "hrlc_coarse": val_batch["hrlc_coarse"],
            "hrlc_inter": val_batch["hrlc_inter"],
            "hrlc_fine": val_batch["hrlc_fine"],
            "wc_coarse": val_batch["wc_coarse"],
            "wc_inter": val_batch["wc_inter"],
            "wc_fine": val_batch["wc_fine"],
            "bm_coarse": val_batch["bm_coarse"],
            "bm_inter": val_batch["bm_inter"],
            "bm_fine": val_batch["bm_fine"],
        }
        y = self.model(x)

        # Loss calculation
        loss = sum(
            self.loss(y[k], tar[k]) * w for k, w in self.ce_weights.items() if w != 0
        )
        hrlc_consensus_pred = {}
        wc_consensus_pred = {}
        bm_consensus_pred = {}
        if self.hparams.consensus:
            y_cropped = {k: v[:, :, 2:-2, 2:-2] for k, v in y.items()}
            (
                consensus_loss,
                hrlc_consensus_pred,
                wc_consensus_pred,
                bm_consensus_pred,
            ) = self.calculate_consensus(y_cropped)
            loss += consensus_loss * self.hparams.consensus_weight

        self.update_matrices(
            reset=False,
            y=y,
            hrlc_consensus=hrlc_consensus_pred,
            wc_consensus=wc_consensus_pred,
            bm_consensus=bm_consensus_pred,
            tar=tar,
            stage="val",
        )
        self.log("val_loss", loss, on_step=False, on_epoch=True)
        return loss

    def test_step(self, test_batch, batch_idx):
        x, tar = test_batch["s2"], {
            "hrlc_coarse": test_batch["hrlc_coarse"],
            "hrlc_inter": test_batch["hrlc_inter"],
            "hrlc_fine": test_batch["hrlc_fine"],
            "wc_coarse": test_batch["wc_coarse"],
            "wc_inter": test_batch["wc_inter"],
            "wc_fine": test_batch["wc_fine"],
            "bm_coarse": test_batch["bm_coarse"],
            "bm_inter": test_batch["bm_inter"],
            "bm_fine": test_batch["bm_fine"],
        }
        y = self.model(x)

        # Loss calculation
        loss = sum(
            self.loss(y[k], tar[k]) * w for k, w in self.ce_weights.items() if w != 0
        )
        hrlc_consensus_pred = {}
        wc_consensus_pred = {}
        bm_consensus_pred = {}
        if self.hparams.consensus:
            y_cropped = {k: v[:, :, 2:-2, 2:-2] for k, v in y.items()}
            (
                consensus_loss,
                hrlc_consensus_pred,
                wc_consensus_pred,
                bm_consensus_pred,
            ) = self.calculate_consensus(y_cropped)
            loss += consensus_loss * self.hparams.consensus_weight

        self.update_matrices(
            reset=False,
            y=y,
            hrlc_consensus=hrlc_consensus_pred,
            wc_consensus=wc_consensus_pred,
            bm_consensus=bm_consensus_pred,
            tar=tar,
            stage="test",
        )
        self.log("test_loss", loss, on_step=False, on_epoch=True)
        return loss

    def on_train_epoch_end(self):
        """Logs metrics (OA, F1) and resets confusion matrices after the training epoch."""
        training_metrics = self.log_matrices("train")
        self.log_dict(
            training_metrics,
            on_step=False,
            on_epoch=True,
        )
        logging.info(
            f"Epoch {self.current_epoch} - Training metrics: {training_metrics}"
        )
        self.update_matrices(reset=True, stage="train")

    def on_validation_epoch_end(self):
        """Logs metrics (OA, F1) and resets confusion matrices after the validation epoch."""
        validation_metrics = self.log_matrices("val")
        self.log_dict(
            validation_metrics,
            on_step=False,
            on_epoch=True,
        )
        logging.info(
            f"Epoch {self.current_epoch} - Validation metrics: {validation_metrics}"
        )
        self.update_matrices(reset=True, stage="val")

    def on_test_epoch_end(self):
        """Logs metrics (OA, F1) and resets confusion matrices after the test epoch."""
        test_metrics = self.log_matrices("test")
        self.log_dict(
            test_metrics,
            on_step=False,
            on_epoch=True,
        )
        logging.info(f"Test metrics: {test_metrics}")
        self.update_matrices(reset=True, stage="test")

    def configure_optimizers(self):
        """Configures the optimizer and learning rate scheduler."""

        optimizer = torch.optim.AdamW(
            [
                dict(
                    params=self.model.parameters(),
                    lr=self.hparams.lr,
                    weight_decay=self.hparams.weight_decay,
                )
            ]
        )
        scheduler = utils.create_lr_scheduler(
            optimizer,
            num_step=self.hparams.train_ds_len // self.hparams.batch_size,
            epochs=self.hparams.get("model", {}).get("final_epochs", 100),
            warmup=True,
            warmup_epochs=2,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    def update_matrices(
        self,
        reset: bool,
        y: dict = {},
        hrlc_consensus: dict = {},
        wc_consensus: dict = {},
        bm_consensus: dict = {},
        tar: dict = {},
        stage: str = "",
    ):
        """Updates/Resets confusion matrices for the given stage."""

        # Update hrlc_conf_mat
        hierarchical_levels = ["hrlc_coarse", "hrlc_inter", "hrlc_fine"]
        match stage:
            case "train":
                conf_mat = self.train_mat_hrlc
            case "val":
                conf_mat = self.val_mat_hrlc
            case "test":
                conf_mat = self.test_mat_hrlc
            case _:
                raise NotImplementedError(
                    f"Update of confusion matrices in stage {stage} not implemented."
                )
        if reset:
            for i, n in enumerate(hierarchical_levels):
                conf_mat["base"][i].reset()
                conf_mat["consensus"][i].reset()
            return

        for i, n in enumerate(hierarchical_levels):
            conf_mat["base"][i].add(tar[n], y[n].max(1)[1])
            if self.hparams.consensus:
                conf_mat["consensus"][i].add(
                    tar[n][:, 2:-2, 2:-2], hrlc_consensus[n].max(1)[1]
                )

        # Update wc_conf_mat
        hierarchical_levels = ["wc_coarse", "wc_inter", "wc_fine"]
        match stage:
            case "train":
                conf_mat = self.train_mat_wc
            case "val":
                conf_mat = self.val_mat_wc
            case "test":
                conf_mat = self.test_mat_wc
            case _:
                raise NotImplementedError(
                    f"Update of confusion matrices in stage {stage} not implemented."
                )
        if reset:
            for i, n in enumerate(hierarchical_levels):
                conf_mat["base"][i].reset()
                conf_mat["consensus"][i].reset()
            return

        for i, n in enumerate(hierarchical_levels):
            conf_mat["base"][i].add(tar[n], y[n].max(1)[1])
            if self.hparams.consensus:
                conf_mat["consensus"][i].add(
                    tar[n][:, 2:-2, 2:-2], wc_consensus[n].max(1)[1]
                )

        # Update bm_conf_mat
        hierarchical_levels = ["bm_coarse", "bm_inter", "bm_fine"]
        match stage:
            case "train":
                conf_mat = self.train_mat_bm
            case "val":
                conf_mat = self.val_mat_bm
            case "test":
                conf_mat = self.test_mat_bm
            case _:
                raise NotImplementedError(
                    f"Update of confusion matrices in stage {stage} not implemented."
                )
        if reset:
            for i, n in enumerate(hierarchical_levels):
                conf_mat["base"][i].reset()
                conf_mat["consensus"][i].reset()
            return

        for i, n in enumerate(hierarchical_levels):
            conf_mat["base"][i].add(tar[n], y[n].max(1)[1])
            if self.hparams.consensus:
                conf_mat["consensus"][i].add(
                    tar[n][:, 2:-2, 2:-2], bm_consensus[n].max(1)[1]
                )

    def log_matrices(
        self,
        stage: str = "",
    ) -> dict:
        """Returns Overall Accuracy and F1 for each hierarchical level for the given stage."""

        stage_results = {}

        # Log HRLC metrics
        hierarchical_levels = ["hrlc_coarse", "hrlc_inter", "hrlc_fine"]
        match stage:
            case "train":
                conf_mat = self.train_mat_hrlc
            case "val":
                conf_mat = self.val_mat_hrlc
            case "test":
                conf_mat = self.test_mat_hrlc
            case _:
                raise NotImplementedError(
                    f"Update of confusion matrices in stage {stage} not implemented."
                )
        for n, i in enumerate(hierarchical_levels):
            stage_results.update(
                {
                    f"{stage}_{i}_acc": conf_mat["base"][n].get_oa(),
                }
            )
            stage_results.update(
                {
                    f"{stage}_{i}_f1": conf_mat["base"][n].get_f1(),
                }
            )
            if self.hparams.consensus:
                stage_results.update(
                    {
                        f"{stage}_{i}_consensus_acc": conf_mat["consensus"][n].get_oa(),
                    }
                )
                stage_results.update(
                    {
                        f"{stage}_{i}_consensus_f1": conf_mat["consensus"][n].get_f1(),
                    }
                )

        # Log WC metrics
        hierarchical_levels = ["wc_coarse", "wc_inter", "wc_fine"]
        match stage:
            case "train":
                conf_mat = self.train_mat_wc
            case "val":
                conf_mat = self.val_mat_wc
            case "test":
                conf_mat = self.test_mat_wc
            case _:
                raise NotImplementedError(
                    f"Update of confusion matrices in stage {stage} not implemented."
                )
        for n, i in enumerate(hierarchical_levels):
            stage_results.update(
                {
                    f"{stage}_{i}_acc": conf_mat["base"][n].get_oa(),
                }
            )
            stage_results.update(
                {
                    f"{stage}_{i}_f1": conf_mat["base"][n].get_f1(),
                }
            )
            if self.hparams.consensus:
                stage_results.update(
                    {
                        f"{stage}_{i}_consensus_acc": conf_mat["consensus"][n].get_oa(),
                    }
                )
                stage_results.update(
                    {
                        f"{stage}_{i}_consensus_f1": conf_mat["consensus"][n].get_f1(),
                    }
                )

        # Log BM metrics
        hierarchical_levels = ["bm_coarse", "bm_inter", "bm_fine"]
        match stage:
            case "train":
                conf_mat = self.train_mat_bm
            case "val":
                conf_mat = self.val_mat_bm
            case "test":
                conf_mat = self.test_mat_bm
            case _:
                raise NotImplementedError(
                    f"Update of confusion matrices in stage {stage} not implemented."
                )
        for n, i in enumerate(hierarchical_levels):
            stage_results.update(
                {
                    f"{stage}_{i}_acc": conf_mat["base"][n].get_oa(),
                }
            )
            stage_results.update(
                {
                    f"{stage}_{i}_f1": conf_mat["base"][n].get_f1(),
                }
            )
            if self.hparams.consensus:
                stage_results.update(
                    {
                        f"{stage}_{i}_consensus_acc": conf_mat["consensus"][n].get_oa(),
                    }
                )
                stage_results.update(
                    {
                        f"{stage}_{i}_consensus_f1": conf_mat["consensus"][n].get_f1(),
                    }
                )

        return stage_results

    def calculate_consensus(self, y: dict) -> typing.Tuple:

        # HRLC Consensus
        # Get transition matrices
        t_mat = self.model.hrlc_trans_matrices
        t_mat = [(t.view(-1).log_softmax(0).view(*t.shape)) for t in t_mat[:3]]
        t_mat.extend([t.T for t in t_mat])
        # Get penalties and consensus predictions
        hrlc_coarse_penalty, hrlc_coarse_consensus = self.jsd_loss(
            y["hrlc_coarse"], y["hrlc_inter"], y["hrlc_fine"], t_mat[0], t_mat[2]
        )
        hrlc_inter_penalty, hrlc_inter_consensus = self.jsd_loss(
            y["hrlc_inter"], y["hrlc_coarse"], y["hrlc_fine"], t_mat[3], t_mat[1]
        )
        hrlc_fine_penalty, hrlc_fine_consensus = self.jsd_loss(
            y["hrlc_fine"], y["hrlc_inter"], y["hrlc_coarse"], t_mat[4], t_mat[5]
        )
        hrlc_consensus = dict(
            hrlc_coarse=hrlc_coarse_consensus,
            hrlc_inter=hrlc_inter_consensus,
            hrlc_fine=hrlc_fine_consensus,
        )
        hrlc_penalty = (
            hrlc_coarse_penalty + hrlc_inter_penalty + hrlc_fine_penalty
        ) / 3

        # WC Consensus
        # Get transition matrices
        t_mat = self.model.wc_trans_matrices
        t_mat = [(t.view(-1).log_softmax(0).view(*t.shape)) for t in t_mat[:3]]
        t_mat.extend([t.T for t in t_mat])
        # Get penalties and consensus predictions
        wc_coarse_penalty, wc_coarse_consensus = self.jsd_loss(
            y["wc_coarse"], y["wc_inter"], y["wc_fine"], t_mat[0], t_mat[2]
        )
        wc_inter_penalty, wc_inter_consensus = self.jsd_loss(
            y["wc_inter"], y["wc_coarse"], y["wc_fine"], t_mat[3], t_mat[1]
        )
        wc_fine_penalty, wc_fine_consensus = self.jsd_loss(
            y["wc_fine"], y["wc_inter"], y["wc_coarse"], t_mat[4], t_mat[5]
        )
        wc_consensus = dict(
            wc_coarse=wc_coarse_consensus,
            wc_inter=wc_inter_consensus,
            wc_fine=wc_fine_consensus,
        )
        wc_penalty = (wc_coarse_penalty + wc_inter_penalty + wc_fine_penalty) / 3

        # BM Consensus
        # Get transition matrices
        t_mat = self.model.bm_trans_matrices
        t_mat = [(t.view(-1).log_softmax(0).view(*t.shape)) for t in t_mat[:3]]
        t_mat.extend([t.T for t in t_mat])
        # Get penalties and consensus predictions
        bm_coarse_penalty, bm_coarse_consensus = self.jsd_loss(
            y["bm_coarse"], y["bm_inter"], y["bm_fine"], t_mat[0], t_mat[2]
        )
        bm_inter_penalty, bm_inter_consensus = self.jsd_loss(
            y["bm_inter"], y["bm_coarse"], y["bm_fine"], t_mat[3], t_mat[1]
        )
        bm_fine_penalty, bm_fine_consensus = self.jsd_loss(
            y["bm_fine"], y["bm_inter"], y["bm_coarse"], t_mat[4], t_mat[5]
        )
        bm_consensus = dict(
            bm_coarse=bm_coarse_consensus,
            bm_inter=bm_inter_consensus,
            bm_fine=bm_fine_consensus,
        )
        bm_penalty = (bm_coarse_penalty + bm_inter_penalty + bm_fine_penalty) / 3

        # HRLC - WC - BM Consensus

        # Coarse Alignment
        # Get alignment matrices
        t_mat = [
            self.model.hrlc_wc_align_matrices[0],
            self.model.hrlc_bm_align_matrices[0],
            self.model.wc_bm_align_matrices[0],
        ]
        t_mat = [(t.view(-1).log_softmax(0).view(*t.shape)) for t in t_mat[:3]]
        t_mat.extend([t.T for t in t_mat])
        # Get penalties and consensus predictions
        align_hrlc_coarse_penalty, align_hrlc_coarse_consensus = self.jsd_loss(
            y["hrlc_coarse"], y["wc_coarse"], y["bm_coarse"], t_mat[0], t_mat[1]
        )
        align_wc_coarse_penalty, align_wc_coarse_consensus = self.jsd_loss(
            y["wc_coarse"], y["bm_coarse"], y["hrlc_coarse"], t_mat[2], t_mat[3]
        )
        align_bm_coarse_penalty, align_bm_coarse_consensus = self.jsd_loss(
            y["bm_coarse"], y["hrlc_coarse"], y["wc_coarse"], t_mat[4], t_mat[5]
        )
        align_penalty_coarse = (
            align_hrlc_coarse_penalty
            + align_wc_coarse_penalty
            + align_bm_coarse_penalty
        ) / 3

        # Intermediate Alignment
        # Get alignment matrices
        t_mat = [
            self.model.hrlc_wc_align_matrices[1],
            self.model.hrlc_bm_align_matrices[1],
            self.model.wc_bm_align_matrices[1],
        ]
        t_mat = [(t.view(-1).log_softmax(0).view(*t.shape)) for t in t_mat[:3]]
        t_mat.extend([t.T for t in t_mat])
        # Get penalties and consensus predictions
        align_hrlc_inter_penalty, align_hrlc_inter_consensus = self.jsd_loss(
            y["hrlc_inter"], y["wc_inter"], y["bm_inter"], t_mat[0], t_mat[1]
        )
        align_wc_inter_penalty, align_wc_inter_consensus = self.jsd_loss(
            y["wc_inter"], y["bm_inter"], y["hrlc_inter"], t_mat[2], t_mat[3]
        )
        align_bm_inter_penalty, align_bm_inter_consensus = self.jsd_loss(
            y["bm_inter"], y["hrlc_inter"], y["wc_inter"], t_mat[4], t_mat[5]
        )
        align_penalty_inter = (
            align_hrlc_inter_penalty + align_wc_inter_penalty + align_bm_inter_penalty
        ) / 3

        # Fine Alignment
        # Get alignment matrices
        t_mat = [
            self.model.hrlc_wc_align_matrices[2],
            self.model.hrlc_bm_align_matrices[2],
            self.model.wc_bm_align_matrices[2],
        ]
        t_mat = [(t.view(-1).log_softmax(0).view(*t.shape)) for t in t_mat[:3]]
        t_mat.extend([t.T for t in t_mat])
        # Get penalties and consensus predictions
        align_hrlc_fine_penalty, align_hrlc_fine_consensus = self.jsd_loss(
            y["hrlc_fine"], y["wc_fine"], y["bm_fine"], t_mat[0], t_mat[1]
        )
        align_wc_fine_penalty, align_wc_fine_consensus = self.jsd_loss(
            y["wc_fine"], y["bm_fine"], y["hrlc_fine"], t_mat[2], t_mat[3]
        )
        align_bm_fine_penalty, align_bm_fine_consensus = self.jsd_loss(
            y["bm_fine"], y["hrlc_fine"], y["wc_fine"], t_mat[4], t_mat[5]
        )
        align_penalty_fine = (
            align_hrlc_fine_penalty + align_wc_fine_penalty + align_bm_fine_penalty
        ) / 3

        penalty = (
            hrlc_penalty
            + wc_penalty
            + bm_penalty
            + align_penalty_coarse
            + align_penalty_inter
            + align_penalty_fine
        ) / 6

        return (penalty, hrlc_consensus, wc_consensus, bm_consensus)


class Exp_Model_Canopy(pl.LightningModule):
    """Experiment 2 Model"""

    def __init__(
        self,
        hrlc_n_classes: dict = {"coarse": 3, "inter": 6, "fine": 11},
        wc_n_classes: dict = {"coarse": 3, "inter": 6, "fine": 8},
        bm_n_classes: dict = {"coarse": 3, "inter": 6, "fine": 10},
        hrlc_trans_matrices: list = [None],
        wc_trans_matrices: list = [None],
        bm_trans_matrices: list = [None],
        hrlc_wc_align_matrices: list = [None],
        hrlc_bm_align_matrices: list = [None],
        wc_bm_align_matrices: list = [None],
        ch_align_matrices: list = [None],
        lr: float = 1e-3,
        weight_decay: float = 1e-6,
        train_ds_len: int = 13480,
        batch_size: int = 128,
        ce_weights: list[float] = [1.0, 1.0, 1.0],
        consensus: bool = False,
        consensus_weight: float = 0.5,
        patch_size: int = 9,
        **kwargs,
    ):
        super(Exp_Model_Canopy, self).__init__()
        self.save_hyperparameters()

        # HRLC Confusion matrices
        conf_mat_hrlc = [
            utils.ConfMatrix(num_classes=self.hparams.hrlc_n_classes[i], use_gpu=True)
            for n, i in enumerate(self.hparams.hrlc_n_classes.keys())
        ]
        self.train_mat_hrlc = dict(
            base=copy.deepcopy(conf_mat_hrlc), consensus=copy.deepcopy(conf_mat_hrlc)
        )
        self.val_mat_hrlc = dict(
            base=copy.deepcopy(conf_mat_hrlc), consensus=copy.deepcopy(conf_mat_hrlc)
        )
        self.test_mat_hrlc = dict(
            base=copy.deepcopy(conf_mat_hrlc), consensus=copy.deepcopy(conf_mat_hrlc)
        )

        # WC Confusion matrices
        conf_mat_wc = [
            utils.ConfMatrix(num_classes=self.hparams.wc_n_classes[i], use_gpu=True)
            for n, i in enumerate(self.hparams.wc_n_classes.keys())
        ]
        self.train_mat_wc = dict(
            base=copy.deepcopy(conf_mat_wc), consensus=copy.deepcopy(conf_mat_wc)
        )
        self.val_mat_wc = dict(
            base=copy.deepcopy(conf_mat_wc), consensus=copy.deepcopy(conf_mat_wc)
        )
        self.test_mat_wc = dict(
            base=copy.deepcopy(conf_mat_wc), consensus=copy.deepcopy(conf_mat_wc)
        )

        # BM Confusion matrices
        conf_mat_bm = [
            utils.ConfMatrix(num_classes=self.hparams.bm_n_classes[i], use_gpu=True)
            for n, i in enumerate(self.hparams.bm_n_classes.keys())
        ]
        self.train_mat_bm = dict(
            base=copy.deepcopy(conf_mat_bm), consensus=copy.deepcopy(conf_mat_bm)
        )
        self.val_mat_bm = dict(
            base=copy.deepcopy(conf_mat_bm), consensus=copy.deepcopy(conf_mat_bm)
        )
        self.test_mat_bm = dict(
            base=copy.deepcopy(conf_mat_bm), consensus=copy.deepcopy(conf_mat_bm)
        )

        # Loss Functions
        self.loss = torch.nn.CrossEntropyLoss(ignore_index=255)
        self.jsd_loss = losses.JSD_Loss()
        self.jsd_loss_transition = losses.JSD_loss_test_1()
        self.canopy_loss = torch.nn.MSELoss()
        self.canopy_mae = torch.nn.L1Loss()
        self.ce_weights = {
            "hrlc_coarse": self.hparams.ce_weights[0],
            "hrlc_inter": self.hparams.ce_weights[1],
            "hrlc_fine": self.hparams.ce_weights[2],
            "wc_coarse": self.hparams.ce_weights[0],
            "wc_inter": self.hparams.ce_weights[1],
            "wc_fine": self.hparams.ce_weights[2],
            "bm_coarse": self.hparams.ce_weights[0],
            "bm_inter": self.hparams.ce_weights[1],
            "bm_fine": self.hparams.ce_weights[2],
        }

        # Model
        self.model = Exp_backbone(
            hrlc_n_classes=self.hparams.hrlc_n_classes,
            wc_n_classes=self.hparams.wc_n_classes,
            bm_n_classes=self.hparams.bm_n_classes,
            hrlc_trans_matrices=self.hparams.hrlc_trans_matrices,
            wc_trans_matrices=self.hparams.wc_trans_matrices,
            bm_trans_matrices=self.hparams.bm_trans_matrices,
            hrlc_wc_align_matrices=self.hparams.hrlc_wc_align_matrices,
            hrlc_bm_align_matrices=self.hparams.hrlc_bm_align_matrices,
            wc_bm_align_matrices=self.hparams.wc_bm_align_matrices,
            ch_align_matrices=self.hparams.ch_align_matrices,
            norm_layer=torch.nn.LayerNorm,
            window_sizes=[(5, 5), (5, 5), (5, 5)],
            **self.hparams.get("swinbackbone", {}),
        )

    def training_step(self, train_batch, batch_idx):
        x, tar = train_batch["s2"], {
            "hrlc_coarse": train_batch["hrlc_coarse"],
            "hrlc_inter": train_batch["hrlc_inter"],
            "hrlc_fine": train_batch["hrlc_fine"],
            "wc_coarse": train_batch["wc_coarse"],
            "wc_inter": train_batch["wc_inter"],
            "wc_fine": train_batch["wc_fine"],
            "bm_coarse": train_batch["bm_coarse"],
            "bm_inter": train_batch["bm_inter"],
            "bm_fine": train_batch["bm_fine"],
            "ch": train_batch["canopy"].unsqueeze(1),
        }
        y = self.model(x)
        ch_mask = tar["ch"] != -1

        # Loss calculation
        loss = sum(
            self.loss(y[k], tar[k]) * w for k, w in self.ce_weights.items() if w != 0
        )
        loss += self.canopy_loss(
            y["ch"][ch_mask], tar["ch"][ch_mask]
        )  # Canopy height loss
        hrlc_consensus_pred = {}
        wc_consensus_pred = {}
        bm_consensus_pred = {}
        if self.hparams.consensus:
            y_cropped = {k: v[:, :, 2:-2, 2:-2] for k, v in y.items()}
            (
                consensus_loss,
                hrlc_consensus_pred,
                wc_consensus_pred,
                bm_consensus_pred,
            ) = self.calculate_consensus(y_cropped)
            loss += consensus_loss * self.hparams.consensus_weight

        self.update_matrices(
            reset=False,
            y=y,
            hrlc_consensus=hrlc_consensus_pred,
            wc_consensus=wc_consensus_pred,
            bm_consensus=bm_consensus_pred,
            tar=tar,
            stage="train",
        )
        self.log("train_loss", loss, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, val_batch, batch_idx):
        x, tar = val_batch["s2"], {
            "hrlc_coarse": val_batch["hrlc_coarse"],
            "hrlc_inter": val_batch["hrlc_inter"],
            "hrlc_fine": val_batch["hrlc_fine"],
            "wc_coarse": val_batch["wc_coarse"],
            "wc_inter": val_batch["wc_inter"],
            "wc_fine": val_batch["wc_fine"],
            "bm_coarse": val_batch["bm_coarse"],
            "bm_inter": val_batch["bm_inter"],
            "bm_fine": val_batch["bm_fine"],
            "ch": val_batch["canopy"].unsqueeze(1),
        }
        y = self.model(x)
        ch_mask = tar["ch"] != -1

        # Loss calculation
        loss = sum(
            self.loss(y[k], tar[k]) * w for k, w in self.ce_weights.items() if w != 0
        )
        loss += self.canopy_loss(
            y["ch"][ch_mask], tar["ch"][ch_mask]
        )  # Canopy height loss
        ch_mae = self.canopy_mae(y["ch"][ch_mask], tar["ch"][ch_mask])
        self.log("val_mae", ch_mae, on_step=False, on_epoch=True)
        hrlc_consensus_pred = {}
        wc_consensus_pred = {}
        bm_consensus_pred = {}
        if self.hparams.consensus:
            y_cropped = {k: v[:, :, 2:-2, 2:-2] for k, v in y.items()}
            (
                consensus_loss,
                hrlc_consensus_pred,
                wc_consensus_pred,
                bm_consensus_pred,
            ) = self.calculate_consensus(y_cropped)
            loss += consensus_loss * self.hparams.consensus_weight

        self.update_matrices(
            reset=False,
            y=y,
            hrlc_consensus=hrlc_consensus_pred,
            wc_consensus=wc_consensus_pred,
            bm_consensus=bm_consensus_pred,
            tar=tar,
            stage="val",
        )
        self.log("val_loss", loss, on_step=False, on_epoch=True)
        return loss

    def test_step(self, test_batch, batch_idx):
        x, tar = test_batch["s2"], {
            "hrlc_coarse": test_batch["hrlc_coarse"],
            "hrlc_inter": test_batch["hrlc_inter"],
            "hrlc_fine": test_batch["hrlc_fine"],
            "wc_coarse": test_batch["wc_coarse"],
            "wc_inter": test_batch["wc_inter"],
            "wc_fine": test_batch["wc_fine"],
            "bm_coarse": test_batch["bm_coarse"],
            "bm_inter": test_batch["bm_inter"],
            "bm_fine": test_batch["bm_fine"],
            "ch": test_batch["canopy"].unsqueeze(1),
        }
        y = self.model(x)
        ch_mask = tar["ch"] != -1

        # Loss calculation
        loss = sum(
            self.loss(y[k], tar[k]) * w for k, w in self.ce_weights.items() if w != 0
        )
        loss += self.canopy_loss(
            y["ch"][ch_mask], tar["ch"][ch_mask]
        )  # Canopy height loss
        ch_mae = self.canopy_mae(y["ch"][ch_mask], tar["ch"][ch_mask])
        self.log("test_mae", ch_mae, on_step=False, on_epoch=True)
        hrlc_consensus_pred = {}
        wc_consensus_pred = {}
        bm_consensus_pred = {}
        if self.hparams.consensus:
            y_cropped = {k: v[:, :, 2:-2, 2:-2] for k, v in y.items()}
            (
                consensus_loss,
                hrlc_consensus_pred,
                wc_consensus_pred,
                bm_consensus_pred,
            ) = self.calculate_consensus(y_cropped)
            loss += consensus_loss * self.hparams.consensus_weight

        self.update_matrices(
            reset=False,
            y=y,
            hrlc_consensus=hrlc_consensus_pred,
            wc_consensus=wc_consensus_pred,
            bm_consensus=bm_consensus_pred,
            tar=tar,
            stage="test",
        )
        self.log("test_loss", loss, on_step=False, on_epoch=True)
        return loss

    def on_train_epoch_end(self):
        """Logs metrics (OA, F1) and resets confusion matrices after the training epoch."""
        training_metrics = self.log_matrices("train")
        self.log_dict(
            training_metrics,
            on_step=False,
            on_epoch=True,
        )
        logging.info(
            f"Epoch {self.current_epoch} - Training metrics: {training_metrics}"
        )
        self.update_matrices(reset=True, stage="train")

    def on_validation_epoch_end(self):
        """Logs metrics (OA, F1) and resets confusion matrices after the validation epoch."""
        validation_metrics = self.log_matrices("val")
        self.log_dict(
            validation_metrics,
            on_step=False,
            on_epoch=True,
        )
        logging.info(
            f"Epoch {self.current_epoch} - Validation metrics: {validation_metrics}"
        )
        self.update_matrices(reset=True, stage="val")

    def on_test_epoch_end(self):
        """Logs metrics (OA, F1) and resets confusion matrices after the test epoch."""
        test_metrics = self.log_matrices("test")
        self.log_dict(
            test_metrics,
            on_step=False,
            on_epoch=True,
        )
        logging.info(f"Test metrics: {test_metrics}")
        self.update_matrices(reset=True, stage="test")

    def configure_optimizers(self):
        """Configures the optimizer and learning rate scheduler."""

        optimizer = torch.optim.AdamW(
            [
                dict(
                    params=self.model.parameters(),
                    lr=self.hparams.lr,
                    weight_decay=self.hparams.weight_decay,
                )
            ]
        )
        scheduler = utils.create_lr_scheduler(
            optimizer,
            num_step=self.hparams.train_ds_len // self.hparams.batch_size,
            epochs=self.hparams.get("model", {}).get("final_epochs", 100),
            warmup=True,
            warmup_epochs=2,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    def update_matrices(
        self,
        reset: bool,
        y: dict = {},
        hrlc_consensus: dict = {},
        wc_consensus: dict = {},
        bm_consensus: dict = {},
        tar: dict = {},
        stage: str = "",
    ):
        """Updates/Resets confusion matrices for the given stage."""

        # Update hrlc_conf_mat
        hierarchical_levels = ["hrlc_coarse", "hrlc_inter", "hrlc_fine"]
        match stage:
            case "train":
                conf_mat = self.train_mat_hrlc
            case "val":
                conf_mat = self.val_mat_hrlc
            case "test":
                conf_mat = self.test_mat_hrlc
            case _:
                raise NotImplementedError(
                    f"Update of confusion matrices in stage {stage} not implemented."
                )
        if reset:
            for i, n in enumerate(hierarchical_levels):
                conf_mat["base"][i].reset()
                conf_mat["consensus"][i].reset()
            return

        for i, n in enumerate(hierarchical_levels):
            conf_mat["base"][i].add(tar[n], y[n].max(1)[1])
            if self.hparams.consensus:
                conf_mat["consensus"][i].add(
                    tar[n][:, 2:-2, 2:-2], hrlc_consensus[n].max(1)[1]
                )

        # Update wc_conf_mat
        hierarchical_levels = ["wc_coarse", "wc_inter", "wc_fine"]
        match stage:
            case "train":
                conf_mat = self.train_mat_wc
            case "val":
                conf_mat = self.val_mat_wc
            case "test":
                conf_mat = self.test_mat_wc
            case _:
                raise NotImplementedError(
                    f"Update of confusion matrices in stage {stage} not implemented."
                )
        if reset:
            for i, n in enumerate(hierarchical_levels):
                conf_mat["base"][i].reset()
                conf_mat["consensus"][i].reset()
            return

        for i, n in enumerate(hierarchical_levels):
            conf_mat["base"][i].add(tar[n], y[n].max(1)[1])
            if self.hparams.consensus:
                conf_mat["consensus"][i].add(
                    tar[n][:, 2:-2, 2:-2], wc_consensus[n].max(1)[1]
                )

        # Update bm_conf_mat
        hierarchical_levels = ["bm_coarse", "bm_inter", "bm_fine"]
        match stage:
            case "train":
                conf_mat = self.train_mat_bm
            case "val":
                conf_mat = self.val_mat_bm
            case "test":
                conf_mat = self.test_mat_bm
            case _:
                raise NotImplementedError(
                    f"Update of confusion matrices in stage {stage} not implemented."
                )
        if reset:
            for i, n in enumerate(hierarchical_levels):
                conf_mat["base"][i].reset()
                conf_mat["consensus"][i].reset()
            return

        for i, n in enumerate(hierarchical_levels):
            conf_mat["base"][i].add(tar[n], y[n].max(1)[1])
            if self.hparams.consensus:
                conf_mat["consensus"][i].add(
                    tar[n][:, 2:-2, 2:-2], bm_consensus[n].max(1)[1]
                )

    def log_matrices(
        self,
        stage: str = "",
    ) -> dict:
        """Returns Overall Accuracy and F1 for each hierarchical level for the given stage."""

        stage_results = {}

        # Log HRLC metrics
        hierarchical_levels = ["hrlc_coarse", "hrlc_inter", "hrlc_fine"]
        match stage:
            case "train":
                conf_mat = self.train_mat_hrlc
            case "val":
                conf_mat = self.val_mat_hrlc
            case "test":
                conf_mat = self.test_mat_hrlc
            case _:
                raise NotImplementedError(
                    f"Update of confusion matrices in stage {stage} not implemented."
                )
        for n, i in enumerate(hierarchical_levels):
            stage_results.update(
                {
                    f"{stage}_{i}_acc": conf_mat["base"][n].get_oa(),
                }
            )
            stage_results.update(
                {
                    f"{stage}_{i}_f1": conf_mat["base"][n].get_f1(),
                }
            )
            if self.hparams.consensus:
                stage_results.update(
                    {
                        f"{stage}_{i}_consensus_acc": conf_mat["consensus"][n].get_oa(),
                    }
                )
                stage_results.update(
                    {
                        f"{stage}_{i}_consensus_f1": conf_mat["consensus"][n].get_f1(),
                    }
                )

        # Log WC metrics
        hierarchical_levels = ["wc_coarse", "wc_inter", "wc_fine"]
        match stage:
            case "train":
                conf_mat = self.train_mat_wc
            case "val":
                conf_mat = self.val_mat_wc
            case "test":
                conf_mat = self.test_mat_wc
            case _:
                raise NotImplementedError(
                    f"Update of confusion matrices in stage {stage} not implemented."
                )
        for n, i in enumerate(hierarchical_levels):
            stage_results.update(
                {
                    f"{stage}_{i}_acc": conf_mat["base"][n].get_oa(),
                }
            )
            stage_results.update(
                {
                    f"{stage}_{i}_f1": conf_mat["base"][n].get_f1(),
                }
            )
            if self.hparams.consensus:
                stage_results.update(
                    {
                        f"{stage}_{i}_consensus_acc": conf_mat["consensus"][n].get_oa(),
                    }
                )
                stage_results.update(
                    {
                        f"{stage}_{i}_consensus_f1": conf_mat["consensus"][n].get_f1(),
                    }
                )

        # Log BM metrics
        hierarchical_levels = ["bm_coarse", "bm_inter", "bm_fine"]
        match stage:
            case "train":
                conf_mat = self.train_mat_bm
            case "val":
                conf_mat = self.val_mat_bm
            case "test":
                conf_mat = self.test_mat_bm
            case _:
                raise NotImplementedError(
                    f"Update of confusion matrices in stage {stage} not implemented."
                )
        for n, i in enumerate(hierarchical_levels):
            stage_results.update(
                {
                    f"{stage}_{i}_acc": conf_mat["base"][n].get_oa(),
                }
            )
            stage_results.update(
                {
                    f"{stage}_{i}_f1": conf_mat["base"][n].get_f1(),
                }
            )
            if self.hparams.consensus:
                stage_results.update(
                    {
                        f"{stage}_{i}_consensus_acc": conf_mat["consensus"][n].get_oa(),
                    }
                )
                stage_results.update(
                    {
                        f"{stage}_{i}_consensus_f1": conf_mat["consensus"][n].get_f1(),
                    }
                )

        return stage_results

    def calculate_consensus(self, y: dict) -> typing.Tuple:

        # HRLC Consensus
        # Get transition matrices
        t_mat = self.model.hrlc_trans_matrices
        t_mat = [(t.view(-1).log_softmax(0).view(*t.shape)) for t in t_mat[:3]]
        t_mat.extend([t.T for t in t_mat])
        # Get penalties and consensus predictions
        hrlc_coarse_penalty, hrlc_coarse_consensus = self.jsd_loss(
            y["hrlc_coarse"], y["hrlc_inter"], y["hrlc_fine"], t_mat[0], t_mat[2]
        )
        hrlc_inter_penalty, hrlc_inter_consensus = self.jsd_loss(
            y["hrlc_inter"], y["hrlc_coarse"], y["hrlc_fine"], t_mat[3], t_mat[1]
        )
        hrlc_fine_penalty, hrlc_fine_consensus = self.jsd_loss(
            y["hrlc_fine"], y["hrlc_inter"], y["hrlc_coarse"], t_mat[4], t_mat[5]
        )
        hrlc_consensus = dict(
            hrlc_coarse=hrlc_coarse_consensus,
            hrlc_inter=hrlc_inter_consensus,
            hrlc_fine=hrlc_fine_consensus,
        )
        hrlc_penalty = (
            hrlc_coarse_penalty + hrlc_inter_penalty + hrlc_fine_penalty
        ) / 3

        # WC Consensus
        # Get transition matrices
        t_mat = self.model.wc_trans_matrices
        t_mat = [(t.view(-1).log_softmax(0).view(*t.shape)) for t in t_mat[:3]]
        t_mat.extend([t.T for t in t_mat])
        # Get penalties and consensus predictions
        wc_coarse_penalty, wc_coarse_consensus = self.jsd_loss(
            y["wc_coarse"], y["wc_inter"], y["wc_fine"], t_mat[0], t_mat[2]
        )
        wc_inter_penalty, wc_inter_consensus = self.jsd_loss(
            y["wc_inter"], y["wc_coarse"], y["wc_fine"], t_mat[3], t_mat[1]
        )
        wc_fine_penalty, wc_fine_consensus = self.jsd_loss(
            y["wc_fine"], y["wc_inter"], y["wc_coarse"], t_mat[4], t_mat[5]
        )
        wc_consensus = dict(
            wc_coarse=wc_coarse_consensus,
            wc_inter=wc_inter_consensus,
            wc_fine=wc_fine_consensus,
        )
        wc_penalty = (wc_coarse_penalty + wc_inter_penalty + wc_fine_penalty) / 3

        # BM Consensus
        # Get transition matrices
        t_mat = self.model.bm_trans_matrices
        t_mat = [(t.view(-1).log_softmax(0).view(*t.shape)) for t in t_mat[:3]]
        t_mat.extend([t.T for t in t_mat])
        # Get penalties and consensus predictions
        bm_coarse_penalty, bm_coarse_consensus = self.jsd_loss(
            y["bm_coarse"], y["bm_inter"], y["bm_fine"], t_mat[0], t_mat[2]
        )
        bm_inter_penalty, bm_inter_consensus = self.jsd_loss(
            y["bm_inter"], y["bm_coarse"], y["bm_fine"], t_mat[3], t_mat[1]
        )
        bm_fine_penalty, bm_fine_consensus = self.jsd_loss(
            y["bm_fine"], y["bm_inter"], y["bm_coarse"], t_mat[4], t_mat[5]
        )
        bm_consensus = dict(
            bm_coarse=bm_coarse_consensus,
            bm_inter=bm_inter_consensus,
            bm_fine=bm_fine_consensus,
        )
        bm_penalty = (bm_coarse_penalty + bm_inter_penalty + bm_fine_penalty) / 3

        # HRLC - WC - BM Consensus

        # Coarse Alignment
        # Get alignment matrices
        t_mat = [
            self.model.hrlc_wc_align_matrices[0],
            self.model.hrlc_bm_align_matrices[0],
            self.model.wc_bm_align_matrices[0],
        ]
        t_mat = [(t.view(-1).log_softmax(0).view(*t.shape)) for t in t_mat[:3]]
        t_mat.extend([t.T for t in t_mat])
        # Get penalties and consensus predictions
        align_hrlc_coarse_penalty, align_hrlc_coarse_consensus = self.jsd_loss(
            y["hrlc_coarse"], y["wc_coarse"], y["bm_coarse"], t_mat[0], t_mat[1]
        )
        align_wc_coarse_penalty, align_wc_coarse_consensus = self.jsd_loss(
            y["wc_coarse"], y["bm_coarse"], y["hrlc_coarse"], t_mat[2], t_mat[3]
        )
        align_bm_coarse_penalty, align_bm_coarse_consensus = self.jsd_loss(
            y["bm_coarse"], y["hrlc_coarse"], y["wc_coarse"], t_mat[4], t_mat[5]
        )
        align_penalty_coarse = (
            align_hrlc_coarse_penalty
            + align_wc_coarse_penalty
            + align_bm_coarse_penalty
        ) / 3

        # Intermediate Alignment
        # Get alignment matrices
        t_mat = [
            self.model.hrlc_wc_align_matrices[1],
            self.model.hrlc_bm_align_matrices[1],
            self.model.wc_bm_align_matrices[1],
        ]
        t_mat = [(t.view(-1).log_softmax(0).view(*t.shape)) for t in t_mat[:3]]
        t_mat.extend([t.T for t in t_mat])
        # Get penalties and consensus predictions
        align_hrlc_inter_penalty, align_hrlc_inter_consensus = self.jsd_loss(
            y["hrlc_inter"], y["wc_inter"], y["bm_inter"], t_mat[0], t_mat[1]
        )
        align_wc_inter_penalty, align_wc_inter_consensus = self.jsd_loss(
            y["wc_inter"], y["bm_inter"], y["hrlc_inter"], t_mat[2], t_mat[3]
        )
        align_bm_inter_penalty, align_bm_inter_consensus = self.jsd_loss(
            y["bm_inter"], y["hrlc_inter"], y["wc_inter"], t_mat[4], t_mat[5]
        )
        align_penalty_inter = (
            align_hrlc_inter_penalty + align_wc_inter_penalty + align_bm_inter_penalty
        ) / 3

        # Fine Alignment
        # Get alignment matrices
        t_mat = [
            self.model.hrlc_wc_align_matrices[2],
            self.model.hrlc_bm_align_matrices[2],
            self.model.wc_bm_align_matrices[2],
        ]
        t_mat = [(t.view(-1).log_softmax(0).view(*t.shape)) for t in t_mat[:3]]
        t_mat.extend([t.T for t in t_mat])
        # Get penalties and consensus predictions
        align_hrlc_fine_penalty, align_hrlc_fine_consensus = self.jsd_loss(
            y["hrlc_fine"], y["wc_fine"], y["bm_fine"], t_mat[0], t_mat[1]
        )
        align_wc_fine_penalty, align_wc_fine_consensus = self.jsd_loss(
            y["wc_fine"], y["bm_fine"], y["hrlc_fine"], t_mat[2], t_mat[3]
        )
        align_bm_fine_penalty, align_bm_fine_consensus = self.jsd_loss(
            y["bm_fine"], y["hrlc_fine"], y["wc_fine"], t_mat[4], t_mat[5]
        )
        align_penalty_fine = (
            align_hrlc_fine_penalty + align_wc_fine_penalty + align_bm_fine_penalty
        ) / 3

        # Canopy Alignment
        # Get alignment matrices
        hrlc_pred = torch.softmax(y["hrlc_fine"], dim=1)
        hrlc_ch_pred = torch.nn.functional.conv2d(
            hrlc_pred.double(),
            torch.exp(self.model.ch_align_matrices[0]).view(1, 11, 1, 1),
        )

        wc_pred = torch.softmax(y["wc_fine"], dim=1)
        wc_ch_pred = torch.nn.functional.conv2d(
            wc_pred.double(),
            torch.exp(self.model.ch_align_matrices[1]).view(1, 8, 1, 1),
        )

        bm_pred = torch.softmax(y["bm_fine"], dim=1)
        bm_ch_pred = torch.nn.functional.conv2d(
            bm_pred.double(),
            torch.exp(self.model.ch_align_matrices[2]).view(1, 10, 1, 1),
        )

        ch_loss = (
            self.canopy_loss(hrlc_ch_pred, y["ch"].double())
            + self.canopy_loss(wc_ch_pred, y["ch"].double())
            + self.canopy_loss(bm_ch_pred, y["ch"].double())
        ) / 3

        self.log("ch_consensus_loss", ch_loss, on_step=False, on_epoch=True)

        penalty = (
            hrlc_penalty
            + wc_penalty
            + bm_penalty
            + align_penalty_coarse
            + align_penalty_inter
            + align_penalty_fine
            + ch_loss
        ) / 7

        return (penalty, hrlc_consensus, wc_consensus, bm_consensus)
