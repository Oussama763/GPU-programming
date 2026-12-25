# GPU programming course

A self-paced course that goes from PyTorch to CUDA C++ to multi-GPU training, on one static web page.

**Open the course: https://oussama763.github.io/GPU-programming/**

Each stage has exercises to tick off. The page also has interactive demos of cache misses, CUDA thread indexing and parallel speedup. Progress and notes are saved in your browser.

## Stages

1. **Setup:** Python, a C++ compiler and a free cloud GPU
2. **PyTorch:** tensors, autograd, training loops and timing
3. **CPU performance:** caches, SIMD and OpenMP
4. **CUDA C++:** kernels, blocks, shared memory and synchronization
5. **CUDA in PyTorch:** profiling, mixed precision and custom operators
6. **Multi-GPU:** collectives, DDP, FSDP and Slurm

## Run the code

You need Python and `g++`. The CUDA examples also need an NVIDIA GPU and the CUDA toolkit; Google Colab or Kaggle can provide both.

Install PyTorch (this is the CPU-only build):

```bash
uv venv
source .venv/bin/activate        # fish: source .venv/bin/activate.fish
uv pip install torch numpy --index-url https://download.pytorch.org/whl/cpu
```

Then, from the `code` folder:

```bash
# PyTorch
python train.py

# CPU
g++ -O3 -march=native matmul.cpp -o matmul && ./matmul

# Two training processes, no GPU needed
torchrun --standalone --nproc_per_node=2 ddp.py

# CUDA
nvcc -O3 vecadd.cu -o vecadd && ./vecadd
```

`matmul_ikj.inc` and `matmul_fast.inc` are solutions to the CPU project. Try it yourself before opening them.

## Edit the site

| Path | Purpose |
| --- | --- |
| `template.html` | Lessons, styles and scripts |
| `code/` | Code examples shown in the lessons |
| `build.py` | Combines them into `index.html` |
| `index.html` | The built page; don't edit it directly |

After changing the template or an example, rebuild the page:

```bash
python build.py
```

## Testing status

The PyTorch scripts and CPU matrix multiplication have been run on a CPU. The CUDA programs and custom operator have been compiled but not yet run on a GPU. The Slurm script has only had a syntax check.
