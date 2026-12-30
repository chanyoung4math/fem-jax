"""-eps u'' + u^3 = f on (0, 1),  u(0) = u(1) = 0.

Weak form: find u with  eps (u', v') + (u^3, v) - (f, v) = 0  for all v.
"""
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from src.FEM import N, element, l2_error, newton


def make_residual(eps, f):
    def res_e(ue, xe):
        xq, w, dN = element(xe)
        u, du = N @ ue, dN @ ue
        return N.T @ (w * (u**3 - f(xq))) + eps * du * w.sum() * dN
    return res_e


@jax.jit
def solve_manufactured(x, eps):
    f = lambda x: eps * jnp.pi**2 * jnp.sin(jnp.pi * x) + jnp.sin(jnp.pi * x) ** 3
    return newton(make_residual(eps, f), jnp.zeros_like(x), x)


@jax.jit
def solve_constant_f(x, eps):
    return newton(make_residual(eps, lambda x: jnp.ones_like(x)), jnp.zeros_like(x), x)


if __name__ == "__main__":
    print("Exact solution u = sin(pi x), eps = 0.1")
    prev = None
    for n in [16, 32, 64, 128, 256]:
        x = jnp.linspace(0, 1, n + 1)
        u, its, _ = solve_manufactured(x, 0.1)
        err = l2_error(u, x, lambda x: jnp.sin(jnp.pi * x))
        rate = "" if prev is None else f"  rate {jnp.log2(prev / err):.2f}"
        print(f"  n={n:4d}  L2 error {err:.3e}  Newton its {its}{rate}")
        prev = err

    print("f = 1: boundary layers of width ~ sqrt(eps)")
    x = jnp.linspace(0, 1, 513)
    for eps, c in zip([1e-1, 1e-2, 1e-3, 1e-4], plt.cm.Blues([0.4, 0.6, 0.8, 1.0])):
        u, its, last = solve_constant_f(x, eps)
        print(f"  eps={eps:.0e}  max u {u.max():.4f}  Newton its {its}  last step {last:.1e}")
        plt.plot(x, u, color=c, lw=2, label=f"eps = {eps:.0e}")
    plt.xlabel("x"); plt.ylabel("u"); plt.legend(frameon=False)
    plt.title("-eps u'' + u^3 = 1")
    plt.savefig("reaction_diffusion_1d.png", dpi=150)
