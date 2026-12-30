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

## Notation

$`\phi_k`$ are the FEM basis functions, and

```math
S_{jk} = \int \phi_j' \phi_k', \qquad
M_{jk} = \int \phi_j \phi_k, \qquad
F_j = \int f \phi_j
```

In the code, `fe.Phi` is $`\Phi`$, `fe.T_val` is $`W\Phi`$ and `fe.T_dx` is $`W\Phi'`$.

## 1. Nonlinear reaction-diffusion (`rd_1d.py`)

```math
-\epsilon u'' + u^3 = f \quad \text{on } (0,1), \qquad u(0) = u(1) = 0
```

The exact solution has boundary layers of width $`\sqrt{\epsilon}`$, and $`f`$ is chosen to match it:

```math
u(x) = 1 - \frac{\cosh\big((x - 1/2)/\sqrt{\epsilon}\big)}{\cosh\big(1/(2\sqrt{\epsilon})\big)},
\qquad f = 1 - u + u^3
```

### Quadrature + Newton-Raphson

**(1)** Choose quadrature points and weights:

```math
W := \mathrm{diag}(w_1, \cdots, w_Q),
\qquad
\Phi_{qk} = \phi_k(x_q),
\qquad
U_h := \begin{bmatrix} u_h(x_1) \\ \vdots \\ u_h(x_Q) \end{bmatrix} = \Phi \alpha
```

**(2)** Obtain the residual (nonlinear):

```math
R(\alpha) := \epsilon S \alpha + C(\alpha) - F
```

where

```math
C_j(\alpha) := \int (u_h)^3 \phi_j,
\qquad
C(\alpha) = (W\Phi)^\top (\Phi \alpha)^{\odot 3}
```

**(3)** Newton-Raphson with iteration index $`n`$, starting from $`\alpha^{(0)} = 0`$:

```math
\begin{aligned}
& \alpha^{(n+1)} = \alpha^{(n)} + \Delta \alpha^{(n)} \\
& J(\alpha^{(n)})\,\Delta \alpha^{(n)} = -R(\alpha^{(n)})
\end{aligned}
```

where

```math
J(\alpha) = \epsilon S + (W\Phi)^\top \mathrm{diag}\big(3(\Phi\alpha)^{\odot 2}\big)\, \Phi
```

For Dirichlet nodes $`j`$, set $`R_j = 0`$ and replace the $`j`$-th row of $`J`$ by $`e_j^\top`$.

## 2. Burgers equation (`Burgers_1d.py`)

```math
u_t + \Big(\tfrac{u^2}{2}\Big)_x = \nu u_{xx} \quad \text{on } (-1,1),
\qquad u(\pm 1, t) = 0,
\qquad u(x, 0) = -\sin(\pi x)
```

The exact solution is computed from the Cole-Hopf formula with Gauss-Hermite quadrature.

### Time discretization + Quadrature + Newton-Raphson

**(0)** Time discretization ($`\theta`$-scheme). With $`\tau := \theta \Delta t`$, solve for

```math
\hat\alpha^{(t)} := \theta \alpha^{(t+1)} + (1-\theta)\alpha^{(t)},
\qquad
\alpha^{(t+1)} = \alpha^{(t)} + \frac{\hat\alpha^{(t)} - \alpha^{(t)}}{\theta}
```

where $`t`$ is the time-step index, $`\theta = 1`$ is backward Euler and $`\theta = 1/2`$ is implicit midpoint.

```math
\hat u_h := \sum_k \hat\alpha_k \phi_k
```

**(1)** Choose quadrature points and weights:

```math
W := \mathrm{diag}(w_1, \cdots, w_Q),
\qquad
\Phi_{qk} = \phi_k(x_q),
\qquad
\hat U_h := \begin{bmatrix} \hat u_h(x_1) \\ \vdots \\ \hat u_h(x_Q) \end{bmatrix} = \Phi \hat\alpha
```

**(2)** Obtain the residual (nonlinear) at each time step $`t`$:

```math
R^{(t)}(\hat\alpha) := \Big(\tfrac{1}{\tau} M + \nu S\Big)\hat\alpha + C(\hat\alpha) - \tfrac{1}{\tau} M \alpha^{(t)}
```

where

```math
C_j(\hat\alpha) := -\int \tfrac{1}{2} (\hat u_h)^2\, \phi_j',
\qquad
C(\hat\alpha) = -\tfrac{1}{2} (W\Phi')^\top (\Phi \hat\alpha)^{\odot 2}
```

**(3)** Newton-Raphson with iteration index $`n`$, starting from $`\hat\alpha^{(t,0)} = \alpha^{(t)}`$:

```math
\begin{aligned}
& \hat\alpha^{(t,n+1)} = \hat\alpha^{(t,n)} + \Delta\hat\alpha^{(t,n)} \\
& J(\hat\alpha^{(t,n)})\,\Delta\hat\alpha^{(t,n)} = -R^{(t)}(\hat\alpha^{(t,n)})
\end{aligned}
```

where

```math
J(\hat\alpha^{(t,n)}) = \tfrac{1}{\tau} M + \nu S - (W\Phi')^\top \mathrm{diag}(\Phi\hat\alpha^{(t,n)})\, \Phi
```

For Dirichlet nodes $`j`$, set $`R^{(t)}_j = 0`$ and replace the $`j`$-th row of $`J`$ by $`e_j^\top`$.

**(4)** Set $`\hat\alpha^{(t)}`$ to the converged $`\hat\alpha^{(t,n)}`$, update $`\alpha^{(t+1)}`$ by (0), and go to the next time step.
