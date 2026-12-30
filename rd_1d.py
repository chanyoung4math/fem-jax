"""-eps u'' + u^3 = f on (0, 1),  u(0) = u(1) = 0.

Weak form:  eps (u', v') + (u^3, v) = (f, v)
Exact solution with boundary layers of width sqrt(eps):
    u = 1 - cosh((x - 1/2)/sqrt(eps)) / cosh(1/(2 sqrt(eps))),   f = 1 - u + u^3
"""
import argparse

import jax.numpy as jnp
import numpy as np

from src.FEM import FiniteElement
from src.gpu import select_gpu
from src.plot import plot_error, plot_forcing, plot_solution, plt, save


def exact(x, eps):
    s = np.sqrt(eps)
    return 1 - (jnp.exp(-x / s) + jnp.exp(-(1 - x) / s)) / (1 + np.exp(-1 / s))


def forcing(x, eps):
    u = exact(x, eps)
    return 1 - u + u**3


def solve(fe, eps):
    b = fe.load(lambda x: forcing(x, eps))
    return fe.newton(eps * fe.S, fe.T_val, lambda u: u**3, b, jnp.zeros_like(fe.x_coords))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--Nx", type=int, default=32)
    parser.add_argument("--basis_order", type=int, default=1)
    parser.add_argument("--eps", type=float, nargs="+", default=[1e-1, 1e-2, 1e-3])
    parser.add_argument("--GPU_num", type=int, default=None, help="default: GPU with the least used memory")
    args = parser.parse_args()
    select_gpu(args.GPU_num)

    for eps in args.eps:
        u_exact = lambda x: exact(x, eps)
        print(f"eps = {eps:.0e}")
        prev = None
        for n in [args.Nx, 2 * args.Nx, 4 * args.Nx, 8 * args.Nx]:
            fe = FiniteElement(n, (0.0, 1.0), args.basis_order)
            u, its = solve(fe, eps)
            err = fe.l2_error(u, u_exact)
            rate = "" if prev is None else f"  rate {np.log2(prev / err):.2f}"
            print(f"  Nx={n:4d}  L2 error {err:.3e}  Newton its {its}{rate}")
            prev = err

        fe = FiniteElement(args.Nx, (0.0, 1.0), args.basis_order)
        u, _ = solve(fe, eps)
        x, u = np.array(fe.x_coords), np.array(u)
        fig, axs = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle(rf"$-\epsilon u'' + u^3 = f$,  $\epsilon$ = {eps:g},  Nx = {args.Nx}", fontsize=22)
        plot_forcing(axs[0], x, lambda x: forcing(x, eps))
        plot_solution(axs[1], x, u, u_exact, "Solution $u(x)$")
        plot_error(axs[2], x, u, u_exact)
        save(fig, "RD_1D", f"solution_eps_{eps:g}_Nx_{args.Nx}_P{args.basis_order}")
