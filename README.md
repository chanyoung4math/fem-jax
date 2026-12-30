# fem-jax

Nonlinear and time-dependent PDEs with FEM: FEniCSx builds the mesh and matrices, JAX runs Newton.

```bash
conda create -n femjax python=3.11 fenics-dolfinx matplotlib -c conda-forge -y
conda activate femjax
pip install jax

python rd_1d.py       # -eps u'' + u^3 = f      -> figure/RD_1D/
python Burgers_1d.py  # u_t + u u_x = nu u_xx   -> figure/Burgers_1D/
```

Each script uses one GPU: the one with the least used memory, or the one given by `--GPU_num 0`.
