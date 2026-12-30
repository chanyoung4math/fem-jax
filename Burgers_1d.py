"""u_t + (u^2/2)_x = nu u_xx on (-1, 1),  u(+-1, t) = 0,  u(x, 0) = -sin(pi x).

Theta scheme. Newton solves for U = theta u^{n+1} + (1 - theta) u^n:
    (U - u^n, v)/(theta dt) + nu (U', v') - (U^2/2, v') = 0,   u^{n+1} = u^n + (U - u^n)/theta
theta = 1: backward Euler (1st order),  theta = 1/2: implicit midpoint (2nd order).
"""
import argparse

import jax
import jax.numpy as jnp
import numpy as np

from src.FEM import FiniteElement
from src.gpu import select_gpu
from src.plot import plot_error, plot_solution, plt, save


def solve(fe, nu, T, steps, theta):
    """Returns the trajectory (steps + 1, n_dof) and Newton iterations per step."""
    tau = theta * T / steps
    A = fe.M / tau + nu * fe.S

    def step(u, _):
        U, its = fe.newton(A, -fe.T_dx, lambda U: U**2 / 2, fe.M @ u / tau, u)
        u_new = u + (U - u) / theta
        return u_new, (u_new, its)

    u0 = (-jnp.sin(jnp.pi * fe.x_coords)).at[fe.b_idx].set(0.0)
    _, (us, its) = jax.lax.scan(step, u0, None, length=steps)
    return jnp.concatenate([u0[None], us]), its


def exact(x, t, nu):
    """Cole-Hopf solution by Gauss-Hermite quadrature."""
    s, w = np.polynomial.hermite.hermgauss(150)
    y = np.asarray(x)[..., None] - np.sqrt(4 * nu * t) * s
    e = -np.cos(np.pi * y) / (2 * np.pi * nu)
    g = w * np.exp(e - e.max(axis=-1, keepdims=True))
    return -(g * np.sin(np.pi * y)).sum(-1) / g.sum(-1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--Nx", type=int, default=64)
    parser.add_argument("--basis_order", type=int, default=1)
    parser.add_argument("--nu", type=float, default=0.02)
    parser.add_argument("--T", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--GPU_num", type=int, default=None, help="default: GPU with the least used memory")
    args = parser.parse_args()
    select_gpu(args.GPU_num)
    nu, T, steps = args.nu, args.T, args.steps

    # Refine h and dt together: theta = 1/2 with P1 should give rate 2
    prev = None
    for k in [1, 2, 4]:
        fe = FiniteElement(k * args.Nx, (-1.0, 1.0), args.basis_order)
        us, its = solve(fe, nu, T, k * steps, args.theta)
        err = fe.l2_error(us[-1], lambda x: exact(x, T, nu))
        rate = "" if prev is None else f"  rate {np.log2(prev / err):.2f}"
        print(f"Nx={k * args.Nx:4d}  steps={k * steps:4d}  L2 error at T {err:.3e}  max Newton its {its.max()}{rate}")
        prev = err
        if k == 1:
            x, traj = np.array(fe.x_coords), np.array(us)

    fig, axs = plt.subplots(2, 4, figsize=(24, 11))
    fig.suptitle(rf"$u_t + u u_x = \nu u_{{xx}}$,  $\nu$ = {nu:g},  Nx = {args.Nx},  steps = {steps}", fontsize=22)
    for j, k in enumerate([steps // 4, steps // 2, 3 * steps // 4, steps]):
        t = k * T / steps
        u_exact = lambda x: exact(x, t, nu)
        plot_solution(axs[0, j], x, traj[k], u_exact, f"Solution, t = {t:.2f}")
        plot_error(axs[1, j], x, traj[k], u_exact)
    save(fig, "Burgers_1D", f"solution_nu_{nu:g}_Nx_{args.Nx}_P{args.basis_order}")
