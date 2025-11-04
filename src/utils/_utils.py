"""Utility functions for the project."""

import math
import os
import socket

import yaml
import torch
from ray import tune


def create_lr_scheduler(
    optimizer,
    num_step: int,
    epochs: int,
    warmup=True,
    warmup_epochs=1,
    warmup_factor=1e-3,
    end_factor=1e-6,
):
    """Creates a learning rate scheduler with cosine annealing and optional warmup."""

    assert num_step > 0 and epochs > 0
    if warmup is False:
        warmup_epochs = 0

    def f(x):
        if warmup is True and x <= (warmup_epochs * num_step):
            alpha = float(x) / (warmup_epochs * num_step)
            return warmup_factor * (1 - alpha) + alpha
        else:
            current_step = x - warmup_epochs * num_step
            cosine_steps = (epochs - warmup_epochs) * num_step
            return ((1 + math.cos(current_step * math.pi / cosine_steps)) / 2) * (
                1 - end_factor
            ) + end_factor

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=f)


def parse_search_space(config_space: dict) -> dict:
    """Parse the search space from the tuning configuration."""
    search_space = dict()
    for key, config in config_space.items():
        match config["type"]:
            case "loguniform":
                search_space.update(
                    {key: tune.loguniform(float(config["min"]), float(config["max"]))}
                )
            case "uniform":
                search_space.update(
                    {key: tune.uniform(float(config["min"]), float(config["max"]))}
                )
            case "choice":
                search_space.update({key: tune.choice(config["values"])})
            case _:
                raise NotImplementedError(f"{key} not implemented!")
    return search_space


def mlflow_set_environ(mlflow_config_path: str):
    with open(mlflow_config_path["mlflow_auth_path"], "r") as file:
        credentials = yaml.safe_load(file)
    mlflow_tracking_uri = credentials.get("mlflow_tracking_uri")
    mlflow_username = credentials.get("mlflow_username")
    mlflow_password = credentials.get("mlflow_password")
    os.environ["MLFLOW_TRACKING_USERNAME"] = mlflow_username
    os.environ["MLFLOW_TRACKING_PASSWORD"] = mlflow_password
    return mlflow_tracking_uri


def get_rslab_workstation():
    return socket.gethostname().split("_")[0]

