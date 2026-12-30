"""u_t + (u^2/2)_x = nu u_xx on (-1, 1),  u(+-1, t) = 0,  u(x, 0) = -sin(pi x).

Theta scheme, with U = theta u^{n+1} + (1 - theta) u^n:
    ((u^{n+1} - u^n)/dt, v) - (U^2/2, v') + nu (U', v') = 0
theta = 1: backward Euler (1st order),  theta = 1/2: implicit midpoint (2nd order).
"""
from functools import partial

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from src.FEM import N, element, l2_error, newton


@partial(jax.jit, static_argnames="steps")
def solve(u0, x, nu, T, steps, theta):
    """Returns the trajectory (steps + 1, nodes) and Newton iterations per step."""
    dt = T / steps

    def res_e(ue, xe, ue_old):
        _, w, dN = element(xe)
        Ue = theta * ue + (1 - theta) * ue_old
        U, dU = N @ Ue, dN @ Ue
        mass = N.T @ (w * (N @ (ue - ue_old))) / dt
        return mass + (w @ (nu * dU - U**2 / 2)) * dN

    def step(u, _):
        u_new, its, _ = newton(res_e, u, x, u)
        return u_new, (u_new, its)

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
    grid = lambda n: jnp.linspace(-1, 1, n + 1)
    u_init = lambda x: -jnp.sin(jnp.pi * x)

    nu, T = 0.05, 0.5
    x = grid(4096)
    for theta, name in [(1.0, "backward Euler"), (0.5, "implicit midpoint")]:
        print(f"Time convergence, {name} (nu={nu}, T={T})")
        prev = None
        for steps in [10, 20, 40, 80]:
            us, its = solve(u_init(x), x, nu, T, steps, theta)
            err = l2_error(us[-1], x, lambda x: exact(x, T, nu))
            rate = "" if prev is None else f"  rate {jnp.log2(prev / err):.2f}"
            print(f"  steps={steps:3d}  L2 error {err:.3e}  max Newton its {its.max()}{rate}")
            prev = err

    nu, T, steps = 0.01 / np.pi, 1.0, 200
    x = grid(1024)
    us, its = solve(u_init(x), x, nu, T, steps, 0.5)
    err = l2_error(us[-1], x, lambda x: exact(x, T, nu))
    print(f"nu=0.01/pi, n=1024, steps={steps}: L2 error at t=1 {err:.3e}, max Newton its {its.max()}")

    for k, c in zip([0, 50, 100, 200], plt.cm.Blues([0.4, 0.6, 0.8, 1.0])):
        plt.plot(x, us[k], color=c, lw=2, label=f"t = {k * T / steps:.2f}")
    plt.xlabel("x"); plt.ylabel("u"); plt.legend(frameon=False)
    plt.title("Burgers, nu = 0.01/pi")
    plt.savefig("burgers_1d.png", dpi=150)
