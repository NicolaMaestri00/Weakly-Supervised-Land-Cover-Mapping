import logging
import os
import typing

import optuna
import ray
import torch
from ray import tune
from ray.tune.search.optuna import OptunaSearch

import utils

_CPUS = os.cpu_count()
if _CPUS is None:
    _CPUS = 1

_GPUS = torch.cuda.device_count()

if _GPUS > 1:  # A single trial for each GPU
    _GPUS_X_TRIAL = 1
    _CPUS_X_TRIAL = max(1, _CPUS // _GPUS)
else:  # 2 trials for on the only GPU
    _GPUS_X_TRIAL = 1 / 1
    _CPUS_X_TRIAL = max(1, _CPUS // 1)


def custom_trial_name_creator(trial):
    return trial.trial_id


def meta_parameters_tuning_pl(
    train_function: typing.Callable, selected_seed: int, **kwargs
) -> dict[str, typing.Any]:
    """Meta-parameters tuning with Ray Tune."""

    ray.init()
    logging.info("Ray initialized.")

    sampler = optuna.samplers.TPESampler(
        n_startup_trials=int(kwargs["ray_config"]["startup_trials"]),
        multivariate=True,
        seed=selected_seed,
    )
    meta_optimizer = OptunaSearch(
        metric="target_metric",
        mode=kwargs["ray_config"]["mode"],
        sampler=sampler,
        seed=selected_seed,
    )

    # Setup search space
    kwargs["search_space"] = utils.parse_search_space(
        kwargs["ray_config"]["search_space"]
    )

    # Set up reporters and configs
    reporter = tune.CLIReporter(
        metric="target_metric",
        mode=kwargs["ray_config"]["mode"],
        metric_columns=kwargs["ray_config"]["metric_col"],
        parameter_columns=list(kwargs["ray_config"]["search_space"].keys()),
        max_progress_rows=20,
        max_report_frequency=300,
        print_intermediate_tables=True,
        sort_by_metric=True,
    )

    experiment_name = kwargs["ray_config"]["experiment_name"]
    run_config = tune.RunConfig(
        name=experiment_name,
        progress_reporter=reporter,
        verbose=1,
        failure_config=tune.FailureConfig(fail_fast="raise"),
    )

    # Get old runs to start from checkpoint
    non_failed_trials = []
    if os.path.exists(os.path.expanduser(f"~/ray_results/{experiment_name}")):
        meta_optimizer.restore_from_dir(
            os.path.expanduser(f"~/ray_results/{experiment_name}")
        )
        assert meta_optimizer._ot_study
        old_trials = meta_optimizer._ot_study.get_trials(deepcopy=False)
        non_failed_trials = [
            trial for trial in old_trials if trial.state != optuna.trial.TrialState.FAIL
        ]

    # Tuner
    ray_trainer = tune.with_parameters(train_function, **kwargs)
    ray_trainer = tune.with_resources(
        ray_trainer, resources=dict(GPU=_GPUS_X_TRIAL, CPU=_CPUS_X_TRIAL // 2)
    )

    tune_config = tune.TuneConfig(
        search_alg=meta_optimizer,
        num_samples=kwargs["ray_config"]["tune_trials"] - len(non_failed_trials),
        trial_name_creator=custom_trial_name_creator,
        trial_dirname_creator=custom_trial_name_creator,
    )
    tuner = tune.Tuner(
        trainable=ray_trainer,
        param_space=(
            None
            if os.path.exists(os.path.expanduser(f"~/ray_results/{experiment_name}"))
            else kwargs["search_space"]
        ),
        tune_config=tune_config,
        run_config=run_config,
    )

    logging.info("Tuner setup complete.")

    # Start Tuning
    if kwargs["ray_config"]["tune_trials"] - len(non_failed_trials) <= 0:
        print("\n" + "=" * 60)
        print("No new trials to run, using existing trials.")
        print("=" * 60 + "\n")
    else:
        logging.info("Starting tuning...")
        tuner.fit()
        logging.info("Tuning complete.")

    assert meta_optimizer._ot_study
    trials = meta_optimizer._ot_study.get_trials(deepcopy=False)

    # Filter out trials with None values and get only completed trials
    valid_trials = [
        trial
        for trial in trials
        if trial.value is not None and trial.state == optuna.trial.TrialState.COMPLETE
    ]

    if not valid_trials:
        raise ValueError(
            f"No completed trials found. "
            f"Total trials: {len(trials)}, "
            f"Failed trials: {len([t for t in trials if t.state == optuna.trial.TrialState.FAIL])}, "
            f"Incomplete trials: {len([t for t in trials if t.value is None])}"
        )

    # Find best trial
    best_trial = max(valid_trials, key=lambda trial: trial.value)
    best_config = best_trial.params

    # Log best configuration
    max_key_length = max(len(str(key)) for key in best_config.keys())
    aligned_output = ""
    for key, value in best_config.items():
        aligned_output += f"{key:<{max_key_length}} : {value}\n"
    logging.info("Best configuration found:\n%s", aligned_output)

    ray.shutdown()
    logging.info("Ray shutdown complete.\n")

    return best_config
