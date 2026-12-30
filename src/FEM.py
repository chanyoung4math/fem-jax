"""FEniCSx builds the mesh and the matrices; JAX solves the nonlinear system.

Every problem here is written as
    R(u) = A u + T^T g(Phi u) - b = 0
    Phi : nodal values -> values at quadrature points
    T   : weighted test functions (T_val) or their derivatives (T_dx) at quadrature points
    g   : pointwise nonlinearity, differentiated by JAX to get the Jacobian
"""
import basix.ufl
import jax
import jax.numpy as jnp
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI

jax.config.update("jax_enable_x64", True)


class FiniteElement:
    """Lagrange elements on an interval, homogeneous Dirichlet boundary conditions."""

    def __init__(self, Nx=32, x_bounds=(0.0, 1.0), basis_order=1):
        domain = mesh.create_interval(MPI.COMM_SELF, Nx, x_bounds)
        V = fem.functionspace(domain, ("Lagrange", basis_order))
        self.x_coords = jnp.array(V.tabulate_dof_coordinates()[:, 0])

        fdim = domain.topology.dim - 1
        domain.topology.create_connectivity(fdim, fdim + 1)
        facets = mesh.exterior_facet_indices(domain.topology)
        self.b_idx = jnp.array(fem.locate_dofs_topological(V, fdim, facets))

        # Quadrature space: one dof per quadrature point (degree 4p integrates u^3 v exactly)
        degree = 4 * basis_order
        Q = fem.functionspace(domain, basix.ufl.quadrature_element(domain.basix_cell(), degree=degree))
        dx = ufl.dx(metadata={"quadrature_degree": degree, "quadrature_scheme": "default"})
        u, v, q = ufl.TrialFunction(V), ufl.TestFunction(V), ufl.TestFunction(Q)

        self.S = self.to_jax(ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx)  # stiffness
        self.M = self.to_jax(u * v * ufl.dx)                              # mass
        self.T_val = self.to_jax(u * q * dx)                              # w_q phi_i(x_q)
        self.T_dx = self.to_jax(u.dx(0) * q * dx)                         # w_q phi_i'(x_q)
        self.w = jnp.array(fem.assemble_vector(fem.form(q * dx)).array)   # w_q
        self.Phi = self.T_val / self.w[:, None]                           # phi_i(x_q)
        self.x_quad = self.Phi @ self.x_coords

    @staticmethod
    def to_jax(form):
        return jnp.array(fem.assemble_matrix(fem.form(form)).to_dense())

    def load(self, f):
        """Load vector (f, v)."""
        return self.T_val.T @ f(self.x_quad)

    def l2_error(self, u, exact):
        return jnp.sqrt(self.w @ (self.Phi @ u - exact(self.x_quad)) ** 2)

    def newton(self, A, T, g, b, u0, tol=1e-10, maxit=50):
        """Solve A u + T^T g(Phi u) = b with u = 0 on the boundary. Returns (u, iterations)."""
        dg = jax.vmap(jax.grad(g))

        def step(state):
            u, k, _ = state
            uq = self.Phi @ u
            R = A @ u + T.T @ g(uq) - b
            J = A + T.T @ (dg(uq)[:, None] * self.Phi)
            R = R.at[self.b_idx].set(0.0)
            J = J.at[self.b_idx].set(0.0).at[self.b_idx, self.b_idx].set(1.0)
            du = jnp.linalg.solve(J, -R)
            return u + du, k + 1, jnp.max(jnp.abs(du))

        keep_going = lambda s: (s[2] > tol) & (s[1] < maxit)
        u, its, _ = jax.lax.while_loop(keep_going, step, (u0.at[self.b_idx].set(0.0), 0, jnp.inf))
        return u, its
