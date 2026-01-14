#!/bin/bash

# rs_qsub <job_name> <time_limit> bash path/to/launch_queue.sh <path/to/script.py> <path/to/config_file.yaml>
# Example: rs_qsub my_job 1:00:00 bash launch_queue.sh /home/user/my_script.py /home/user/my_config.yaml

if [ -z "$1" ] || [ -z "$2" ]; then
  echo "Usage: $0 <path_to_python_script> <path_to_config_file>"
  exit 1
fi
# Extract the script name from the full path
script_dir=$(dirname "$1")
script_name=$(basename "$1")
config_path="$2"

# Restart Docker container and execute the script with config
docker restart nm_github_thesis_$USER
docker exec nm_github_thesis_$USER bash -c "cd $script_dir && python $script_name --conf $config_path"