"""Wrapper for the main function to handle configuration loading and logging."""

import argparse
import datetime
import logging
import pathlib
import sys
import typing

import yaml


def is_valid_file(path: str) -> str:
    """Checks whether the given path is a valid file or not."""
    file = pathlib.Path(path)
    if not file.is_file:
        raise argparse.ArgumentTypeError(f"{path} does not exist")
    return path


def get_parser(description: str) -> argparse.ArgumentParser:
    """Generates the argument parser for the processor."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--conf",
        "-c",
        dest="config_file_path",
        required=True,
        metavar="FILE",
        type=lambda x: is_valid_file(x),
        help="The YAML configuration file.",
    )
    return parser


def main_minimal_wrapper(description: str, main_fn: typing.Callable):
    """Minimal wrapper for the main function that handles configuration loading."""

    # Loading configuration file
    parser = get_parser(description)
    args = parser.parse_args()
    config_file = args.config_file_path
    with open(config_file) as yaml_file:
        config = yaml.full_load(yaml_file)

    # Run Main Function
    main_fn(**config)


def main_wrapper(description: str, main_fn: typing.Callable):
    """Wrapper for the main function that handles logging and configuration loading."""

    start_time = datetime.datetime.now()

    # Loading configuration file
    parser = get_parser(description)
    args = parser.parse_args()
    config_file = args.config_file_path
    with open(config_file) as yaml_file:
        config = yaml.full_load(yaml_file)

    # Log folder
    log_folder = config["log_dir"]
    log_folder = pathlib.Path(log_folder)
    log_folder.mkdir(exist_ok=True, parents=True)
    log_level = config["log_level"]

    # Change root logger level to NOTSET in order for all messages to be delegated.
    logging.getLogger().setLevel(logging.NOTSET)
    log_filename = (
        log_folder
        / f"{main_fn.__name__}_{datetime.datetime.now().strftime('%Y-%m-%d-%H-%M')}.log"
    )

    # Add stdout handler with log_level.
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.getLevelName(log_level.upper()))
    frmttr_console = logging.Formatter(
        "%(asctime)s [%(name)s-%(levelname)s]: %(message)s"
    )
    console_handler.setFormatter(frmttr_console)
    logging.getLogger().addHandler(console_handler)

    # Add file rotating handler with level DEBUG
    logfile_handler = logging.FileHandler(filename=log_filename)
    logfile_handler.setLevel(logging.DEBUG)
    frmttr_logfile = logging.Formatter(
        "%(asctime)s [%(name)s-%(levelname)s]: %(message)s"
    )
    logfile_handler.setFormatter(frmttr_logfile)
    logging.getLogger().addHandler(logfile_handler)

    # OPTIONAL: Suppress verbose third-party library logging
    logging.getLogger("rasterio").setLevel(logging.WARNING)
    logging.getLogger("rasterio.env").setLevel(logging.WARNING)
    logging.getLogger("rasterio._base").setLevel(logging.WARNING)
    logging.getLogger("rasterio._io").setLevel(logging.WARNING)
    logging.getLogger("rasterio._env").setLevel(logging.WARNING)
    logging.getLogger("rasterio._filepath").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("fsspec.local").setLevel(logging.WARNING)
    logging.getLogger("filelock").setLevel(logging.WARNING)

    # Log the configuration file
    max_key_length = max(len(str(key)) for key in config.keys())
    aligned_output = ""
    for key, value in config.items():
        aligned_output += f"{key:<{max_key_length}} : {value}\n"

    logging.info(f"Start Execution: {start_time}\n")
    logging.info("=" * 60)
    logging.info("CONFIGURATION")
    logging.info("=" * 60)
    logging.info(f"Path: {config_file}")
    logging.info("YAML Config File:\n%s", aligned_output)

    # Validate seed parameter
    if "seed" in config and not isinstance(config["seed"], list):
        logging.warning("Seed parameter is not a list. Skipping execution.")
        logging.info(f"Close all. Execution time: {datetime.datetime.now()-start_time}")
        logging.getLogger().handlers.clear()
        logging.shutdown()
        return

    # Run Main Function
    main_fn(**config)

    # Close logging handlers
    logging.info(f"Close all. Execution time: {datetime.datetime.now()-start_time}")
    logging.getLogger().handlers.clear()
    logging.shutdown()
