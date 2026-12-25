# SLURM scripts

Submit them from the root of the repo, for example `sbatch slurm/train.sbatch`. Before the first run, set
`--partition`, `--mem` and `--time` for your cluster. `PYTHON`, `DATA_ROOT` and `OUTPUT_ROOT` can be set as
environment variables; by default the scripts use `python`, `./data` and `./outputs`.
Create `logs/` first: SLURM needs it to write the job output.
