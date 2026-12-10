# Cluster scripts (optional)

The multi-seed MP1 computation (about 200 core-hours) is easiest on a Slurm cluster. Copy the
repository and the downloaded `data/` folder to the cluster, install the package in an environment on
your `PATH`, then submit `run_multiseed.sbatch` from the repository root (see its header). Results
appear in `results_campaign/multiseed/<set>/`; copy them back before running the analyses that use them.
