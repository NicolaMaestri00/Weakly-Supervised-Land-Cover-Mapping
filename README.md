# 🗺️ High Resolution Land Cover Mapping


## Organizzazione repository

```
├── scripts/                        # Folder containing experiment setups
│   └── exp_<id>/                   # Each experiment folder (e.g., exp_0, exp_1, ...)
│       ├── config_files/           # Config files for the experiment
│       │   └── exp_<id>.yaml
│       └── exp_<id>.py             # Main script for the experiment
│
├── src/                            # Source code modules
│   ├── datasets/                   # Data loading and preprocessing
│   ├── models/                     # Model architectures
│   ├── losses/                     # Custom loss functions
│   └── utils/                      # Utility functions
│
├── .gitignore
├── Dockerfile
├── entrypoint.sh
├── launch_docker.sh
├── launch_queue.sh
├── LICENSE
├── pyproject.toml
└── README.md

```
