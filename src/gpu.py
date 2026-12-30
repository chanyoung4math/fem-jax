"""Restrict JAX to a single GPU."""
import os
import subprocess


def select_gpu(GPU_num=None):
    """Use GPU_num, or the GPU with the least used memory if it is None.

    Call before the first JAX computation: JAX opens every visible GPU at that point.
    """
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # same numbering as nvidia-smi
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # do not reserve 75% of the memory

    if GPU_num is None:
        if "CUDA_VISIBLE_DEVICES" in os.environ:  # already chosen in the shell
            return
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                stdout=subprocess.PIPE, text=True, check=True).stdout
        except (FileNotFoundError, subprocess.CalledProcessError):
            print("nvidia-smi not available, GPU not selected")
            return
        gpus = [tuple(map(int, line.split(","))) for line in out.strip().splitlines()]
        GPU_num = min(gpus, key=lambda gpu: gpu[1])[0]

    os.environ["CUDA_VISIBLE_DEVICES"] = str(GPU_num)
    print(f"Using GPU {GPU_num}")
