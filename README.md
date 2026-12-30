# fem-jax

Nonlinear and time-dependent PDEs with FEM: FEniCSx builds the mesh and matrices, JAX runs Newton.

```bash
conda create -n femjax python=3.11 fenics-dolfinx matplotlib -c conda-forge -y
conda activate femjax
pip install jax
```

## Usage

JAX opens every visible GPU, so choose one with `CUDA_VISIBLE_DEVICES`:

```bash
CUDA_VISIBLE_DEVICES=0 python rd_1d.py       # -eps u'' + u^3 = f     -> figure/RD_1D/
CUDA_VISIBLE_DEVICES=0 python Burgers_1d.py  # u_t + u u_x = nu u_xx  -> figure/Burgers_1D/
```

Options and defaults:

- `rd_1d.py`: `--Nx 32 --basis_order 1 --eps 0.1 0.01 0.001`
- `Burgers_1d.py`: `--Nx 64 --basis_order 1 --nu 0.02 --T 1.0 --steps 100 --theta 0.5` (`theta`: 0.5 implicit midpoint, 1 backward Euler)

Add `export CUDA_DEVICE_ORDER=PCI_BUS_ID` to `~/.bashrc` to make GPU numbers match `nvidia-smi`.
