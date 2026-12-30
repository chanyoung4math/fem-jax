"""Minimal 1D P1 finite elements in JAX.

You write only the element residual  R_e(u_e, x_e, ...) -> (2,)  (the weak form on one element).
The tangent matrix comes from autodiff, and Newton solves R(u) = 0.
"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

# 3-point Gauss rule on [0, 1] (exact up to degree 5, so u^3 v is integrated exactly for P1)
_q, _w = np.polynomial.legendre.leggauss(3)
QP, QW = jnp.array((_q + 1) / 2), jnp.array(_w / 2)
N = jnp.stack([1 - QP, QP], axis=1)  # (quad, 2) shape functions


def element(xe):
    """Quadrature points, weights * h, and shape-function derivatives (2,) on one element."""
    h = xe[1] - xe[0]
    return N @ xe, QW * h, jnp.array([-1.0, 1.0]) / h


def assemble(res_e, u, x, *nodal):
    """Global residual R and tridiagonal tangent (lower, diag, upper).

    `nodal` holds extra nodal fields (e.g. the previous time step), passed to res_e per element.
    """
    pair = lambda v: jnp.stack([v[:-1], v[1:]], axis=1)  # nodal (n+1,) -> element (n, 2)
    args = [pair(v) for v in (u, x, *nodal)]
    Re = jax.vmap(res_e)(*args)
    Ke = jax.vmap(jax.jacfwd(res_e))(*args)  # d R_e / d u_e
    z = jnp.zeros_like(u)
    R = z.at[:-1].add(Re[:, 0]).at[1:].add(Re[:, 1])
    diag = z.at[:-1].add(Ke[:, 0, 0]).at[1:].add(Ke[:, 1, 1])
    return R, (z.at[1:].set(Ke[:, 1, 0]), diag, z.at[:-1].set(Ke[:, 0, 1]))


def newton(res_e, u0, x, *nodal, bc=(0.0, 0.0), tol=1e-10, maxit=50):
    """Solve R(u) = 0 with Dirichlet values bc. Returns (u, iterations, last step size)."""
    ends = jnp.array([0, -1])
    u0 = u0.at[ends].set(jnp.array(bc))

    def step(state):
        u, k, _ = state
        R, (lo, d, up) = assemble(res_e, u, x, *nodal)
        # u already satisfies the BC, so the update is zero at both ends
        R, d = R.at[ends].set(0.0), d.at[ends].set(1.0)
        lo, up = lo.at[-1].set(0.0), up.at[0].set(0.0)
        du = jax.lax.linalg.tridiagonal_solve(lo, d, up, -R[:, None])[:, 0]
        return u + du, k + 1, jnp.max(jnp.abs(du))

    keep_going = lambda s: (s[2] > tol) & (s[1] < maxit)
    return jax.lax.while_loop(keep_going, step, (u0, 0, jnp.inf))


def l2_error(u, x, exact):
    """L2 norm of u_h - exact, by element quadrature."""
    xq = x[:-1, None] * N[:, 0] + x[1:, None] * N[:, 1]
    uq = u[:-1, None] * N[:, 0] + u[1:, None] * N[:, 1]
    return jnp.sqrt(jnp.sum((uq - exact(xq)) ** 2 * QW * jnp.diff(x)[:, None]))
