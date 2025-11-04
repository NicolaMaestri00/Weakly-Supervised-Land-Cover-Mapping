import logging

# import pathlib
# import typing

# import numpy as np
# import pandas as pd
import torch
from torch import nn

# T = typing.TypeVar("T", bound=np.generic, covariant=True)

# Scalar = np.ndarray[tuple[()], np.dtype[T]]
# Vector = np.ndarray[tuple[int], np.dtype[T]]
# Matrix = np.ndarray[tuple[int, int], np.dtype[T]]
# Tensor = np.ndarray[tuple[int, ...], np.dtype[T]]


class ConfMatrix(nn.Module):

    def __init__(self, num_classes: int, use_gpu: bool):
        super(ConfMatrix, self).__init__()
        self.num_classes: int = num_classes
        self.device: str = "cuda" if use_gpu else "cpu"
        self.state: torch.Tensor
        self.register_buffer(
            "state",
            torch.zeros(
                (self.num_classes, self.num_classes),
                dtype=torch.int64,
                device=self.device,
            ),
        )

    def reset(self) -> None:
        self.state.fill_(0)

    def calc(self, gt: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        """Calculates and returns the CM without saving it to state"""
        return torch.bincount(
            gt.long() * self.num_classes + pred, minlength=self.num_classes**2
        ).view(self.num_classes, self.num_classes)

    def get_existing_classes(self) -> torch.Tensor:
        """Returns the number of actual classes in the data, i.e. at least 1 reference/ground truth sample."""
        return self.state.sum(dim=1).gt(0).sum()

    def add(
        self,
        gt: torch.Tensor,
        pred: torch.Tensor,
        ignore_index: int = 255,
    ):
        """Adds data to the confusion matrix."""
        logger = logging.getLogger("metrics.ConfMatrix.add")
        if gt.squeeze().size() != pred.squeeze().size():
            logger.error(
                f"`gt` {gt.squeeze().size()} and `pred` {pred.squeeze().size()} must have the same shape"
            )
            raise ValueError(
                f"`gt` {gt.squeeze().size()} and `pred` {pred.squeeze().size()} must have the same shape"
            )

        gt = gt.flatten()
        pred = pred.flatten()
        mask = gt.not_equal(ignore_index)
        pred = pred[mask]
        gt = gt[mask]

        if len(gt.size()) > 0:
            self.state += self.calc(gt, pred)

    def norm_on_lines(self) -> torch.Tensor:
        """Normalizes the confusion matrix along the lines."""
        result = torch.zeros_like(self.state, dtype=torch.float32)
        divisor = self.state.sum(dim=1, keepdim=True)
        mask = divisor.gt(0)
        result[mask.squeeze(1)] = self.state[mask.squeeze(1)] / divisor[mask.squeeze(1)]
        return result

    def norm_on_cols(self) -> torch.Tensor:
        """Normalizes the confusion matrix along the cols."""
        result = torch.zeros_like(self.state, dtype=torch.float32)
        divisor = self.state.sum(dim=0, keepdim=True)
        mask = divisor.gt(0)
        result[:, mask.squeeze(0)] = (
            self.state[:, mask.squeeze(0)] / divisor[:, mask.squeeze(0)]
        )
        return result

    def get_aa(self) -> torch.Tensor:
        """Return the Average Accuracy metric."""
        confmatrix = self.norm_on_lines()
        return torch.diagonal(confmatrix).sum() / self.get_existing_classes()

    def get_oa(self) -> torch.Tensor:
        """Return the Overall Accuracy metric."""
        return torch.diagonal(self.state).sum() / self.state.sum()

    def get_f1(self) -> torch.Tensor:
        """Return the Average F1 score."""
        precision = torch.diagonal(self.norm_on_cols())  # TP / (TP + FP)
        recall = torch.diagonal(self.norm_on_lines())  # TP / (TP + FN)

        f1_per_class = 2 * precision * recall / (precision + recall + 1e-9)
        return f1_per_class.sum() / self.get_existing_classes()

    def get_IoU(self) -> torch.Tensor:
        """Return the Intersection over Union metric."""
        result = torch.zeros(
            self.num_classes, dtype=torch.float32, device=self.state.device
        )

        row_sum = self.state.sum(dim=0)
        col_sum = self.state.sum(dim=1)
        dividend = torch.diagonal(self.state)
        divisor = row_sum + col_sum - dividend

        # Divide only where doable
        mask = divisor.gt(0)
        result[mask] = dividend[mask] / divisor[mask]

        return result

    def get_mIoU(self) -> torch.Tensor:
        """Return the mean Intersection over Union metric."""
        mask = self.get_IoU().gt(0)
        if mask.sum() == 0:
            return torch.tensor(0.0, device=self.state.device)
        return self.get_IoU()[mask].mean()
