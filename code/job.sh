#!/bin/bash
#SBATCH --job-name=ddp-test
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1        # torchrun starts one process per GPU itself
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.log

source .venv/bin/activate
srun torchrun --standalone --nproc_per_node=2 ddp.py
