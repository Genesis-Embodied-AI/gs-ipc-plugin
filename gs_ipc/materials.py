"""Cloth, volumetric elastic, and rigid materials for the Incremental Potential Contact (IPC) coupler."""

import math
from typing import Annotated, Any, Literal

from pydantic import Field
import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.materials.base import EntityOnly
from genesis.typing import NonNegativeFloat, PositiveFloat, ValidFloat

from .contact import ContactElement


class IPCCloth(gs.materials.FEM.Cloth):
    """
    Cloth material for thin shell/membrane simulation using the Incremental Potential Contact (IPC) coupler.

    Extends ``gs.materials.FEM.Cloth`` with plane-stress St. Venant-Kirchhoff (StVK) or Baraff-Witkin membrane
    elasticity, cubic strain limiting under tension, quadratic or dihedral-angle hinge bending, independent contact
    thickness, and ``ContactTabular`` element binding.

    Parameters
    ----------
    E : float, optional
        Young's modulus (Pa), controlling membrane stretch stiffness. Higher values make the cloth less stretchy at the
        cost of stiffer linear solves. Defaults to 1e4.
    nu : float, optional
        Poisson's ratio in ``(-1, 0.5)``, used by the ``"stvk"`` membrane model and flexural rigidity
        ``D = E_b (2 * thickness)^3 / (12 (1 - nu^2))``. Cannot be set with ``model="baraff_witkin"``. Defaults to 0.49.
    rho : float, optional
        Material density (kg/m^3). Defaults to 200.
    thickness : float, optional
        Half thickness of the shell (m) for mass and bending (full shell thickness is ``2 * thickness``). Defaults to
        0.001.
    model : str, optional
        Membrane constitutive model: ``"stvk"`` (isotropic plane-stress St. Venant-Kirchhoff parameterized by ``E`` and
        ``nu``) or ``"baraff_witkin"`` (anisotropic Poisson-free stretch and shear parameterized by ``E`` and
        ``shear_modulus``). Defaults to ``"stvk"``.
    shear_modulus : float | None, optional
        Effective shear modulus of the membrane (Pa) for ``model="baraff_witkin"``. If None, uses ``E / 2``. Cannot be
        set with ``model="stvk"``. Defaults to None.
    strain_limit_multiplier : float, optional
        Strength of cubic strain limiting relative to stretch stiffness under tension. Larger values keep the cloth
        closer to inextensible at the cost of a stiffer solve, and 0 disables it. Defaults to 100.
    bending : str | None, optional
        Bending model for IPC: ``"quadratic"`` (fast, exact for flat rest shapes under small folds),
        ``"hinge"`` (dihedral angle, accurate for large folds and curved rest shapes at higher solve cost), or None for
        no bending. Defaults to ``"quadratic"``.
    bending_E : float | None, optional
        Young's modulus of bending (Pa) over the full thickness of the shell. If None, uses ``E``. Defaults to None.
    contact_thickness : float | None, optional
        Minimum contact gap maintained between the cloth and other surfaces (m). If None, uses ``thickness``. Defaults
        to None.
    friction_mu : float, optional
        Friction coefficient of contacts. Defaults to 0.05.
    contact_resistance : float | None, optional
        Contact stiffness override (Pa). If None, uses the coupler default. Defaults to None.
    contact_element : ContactElement | None, optional
        The contact element of the entities of this material in ``IPCCouplerOptions.contact_tabular``, which
        sets their friction, contact stiffness and adhesion against every other element. If None, the default element
        of the tabular. Defaults to None.
    """

    model: Literal["stvk", "baraff_witkin"] = "stvk"
    nu: Annotated[ValidFloat, Field(gt=-1.0, lt=0.5)] = 0.49
    shear_modulus: PositiveFloat | None = None
    strain_limit_multiplier: NonNegativeFloat = 100.0
    bending: Literal["quadratic", "hinge"] | None = "quadratic"
    bending_E: NonNegativeFloat | None = None
    contact_thickness: NonNegativeFloat | None = None
    friction_mu: NonNegativeFloat = 0.05
    contact_element: ContactElement | None = None

    def model_post_init(self, context: Any) -> None:
        if self.model == "stvk" and self.shear_modulus is not None:
            gs.raise_exception(
                "IPCCloth with model='stvk' derives shear stiffness from (E, nu); set 'nu' instead of 'shear_modulus'."
            )
        if self.model == "baraff_witkin" and "nu" in self.model_fields_set:
            gs.raise_exception(
                "IPCCloth with model='baraff_witkin' is Poisson-free; set 'shear_modulus' instead of 'nu'."
            )


class IPCElastic(gs.materials.FEM.Elastic):
    """
    Volumetric tetrahedral elastic material for the Incremental Potential Contact (IPC) coupler.

    Extends ``gs.materials.FEM.Elastic`` with the Stable Neo-Hookean constitutive model, independent contact
    thickness, and ``ContactTabular`` element binding.

    Parameters
    ----------
    E : float, optional
        Young's modulus (Pa). Defaults to 1e6.
    nu : float, optional
        Poisson's ratio. Defaults to 0.2.
    rho : float, optional
        Material density (kg/m^3). Defaults to 1000.
    friction_mu : float, optional
        Friction coefficient of contacts. Defaults to 0.1.
    model : str, optional
        Constitutive model. Only ``"stable_neohookean"`` is supported by ``IPCCoupler``. Defaults to
        ``"stable_neohookean"``.
    contact_resistance : float | None, optional
        Contact stiffness override (Pa). If None, uses the coupler default. Defaults to None.
    contact_thickness : float, optional
        Minimum contact gap maintained between the solid boundary and other surfaces (m). Defaults to 0.0.
    contact_element : ContactElement | None, optional
        The contact element of the entities of this material in ``IPCCouplerOptions.contact_tabular``, which
        sets their friction, contact stiffness and adhesion against every other element. If None, the default element
        of the tabular. Defaults to None.
    """

    model: Literal["stable_neohookean"] = "stable_neohookean"
    contact_thickness: NonNegativeFloat = 0.0
    contact_element: ContactElement | None = None


class IPCRigid(gs.materials.Rigid):
    """
    Rigid material extending ``gs.materials.Rigid`` with a ``ContactTabular`` element binding for IPC.

    Parameters
    ----------
    contact_element : ContactElement | None, optional
        The contact element of this entity in ``IPCCouplerOptions.contact_tabular``, which sets its friction,
        contact stiffness and adhesion against every other element. If None, the default element of the tabular.
        Defaults to None.
    """

    contact_element: Annotated[ContactElement | None, EntityOnly] = None


# ------------------------------------------------------------------------------------
# ------------------------------------ membrane --------------------------------------
# ------------------------------------------------------------------------------------

# The deformation gradient F of a triangle maps its rest plane to the world, F = [x2 - x1, x3 - x1] D^-1 with D the
# edges of the triangle at rest in its own plane. Its columns f_u and f_v are the images of the two rest axes, and its
# Hessians act on vec(F) = [f_u; f_v].


@qd.func
def func_triangle_deformation_gradient(
    x1: qd.types.vector(3), x2: qd.types.vector(3), x3: qd.types.vector(3), rest_inv: qd.types.matrix(2, 2)
):
    """Compute the 3x2 deformation gradient of a triangle from its vertices and the inverse of its rest edges."""
    return qd.Matrix.cols([x2 - x1, x3 - x1]) @ rest_inv


@qd.func
def func_baraff_witkin_energy(
    F: qd.types.matrix(3, 2), stretch_stiffness: float, shear_stiffness: float, strain_limit_multiplier: float
) -> float:
    """
    Compute the Baraff-Witkin energy density of a membrane with strain limiting.

    The stretch of each rest axis is |f| - 1, its energy the stretch squared plus 'strain_limit_multiplier' times its
    cube under tension. The shear is f_u . f_v, its energy its square. The density is 'stretch_stiffness' times the
    stretch energy plus 'shear_stiffness' times the shear energy.
    """
    f_u = F[:, 0]
    f_v = F[:, 1]
    stretch = qd.Vector([f_u.norm(), f_v.norm()]) - 1.0
    tension = qd.max(stretch, 0.0)
    shear = f_u.dot(f_v)
    stretch_energy = stretch.dot(stretch) + strain_limit_multiplier * (tension * tension).dot(tension)
    return stretch_stiffness * stretch_energy + shear_stiffness * shear * shear


@qd.func
def func_baraff_witkin_gradient_hessian(
    F: qd.types.matrix(3, 2), stretch_stiffness: float, shear_stiffness: float, strain_limit_multiplier: float
):
    """
    Compute the gradient and the positive semi-definite Hessian of the Baraff-Witkin energy density in the deformation
    gradient.

    The stretch of an axis keeps its curvature along f, and its curvature across f under tension only, where it is
    positive. The shear Hessian is projected analytically onto its positive eigenspace. Returns the 3x2 gradient and
    the 6x6 Hessian in vec(F).
    """
    EPS = qd.static(1e-30)
    f_u = F[:, 0]
    f_v = F[:, 1]
    shear = f_u.dot(f_v)

    # Stretch of each axis, independent of the other one
    gradient_u = qd.Vector.zero(gs.qd_float, 3)
    gradient_v = qd.Vector.zero(gs.qd_float, 3)
    hessian = qd.Matrix.zero(gs.qd_float, 6, 6)
    identity3 = qd.Matrix.identity(gs.qd_float, 3)
    for i_axis in qd.static(range(2)):
        f = f_u if i_axis == 0 else f_v
        length = f.norm()
        if length > EPS:
            coefficient = 1.0 - 1.0 / length
            across = gs.qd_float(0.0)
            along = gs.qd_float(2.0)
            if length > 1.0:
                coefficient = coefficient + 1.5 * strain_limit_multiplier * (length + 1.0 / length - 2.0)
                across = (2.0 + 3.0 * strain_limit_multiplier * (length - 1.0)) * (length - 1.0) / length
                along = (2.0 + 3.0 * strain_limit_multiplier * (length * length - 1.0)) / length
            direction = f / length
            block = across * identity3 + along * direction.outer_product(direction)
            if i_axis == 0:
                gradient_u = 2.0 * coefficient * f
            else:
                gradient_v = 2.0 * coefficient * f
            hessian[3 * i_axis : 3 * i_axis + 3, 3 * i_axis : 3 * i_axis + 3] = stretch_stiffness * block
    gradient = stretch_stiffness * qd.Matrix.cols([gradient_u, gradient_v]) + (2.0 * shear_stiffness * shear) * (
        qd.Matrix.cols([f_v, f_u])
    )

    # Shear: the exact Hessian 2 (g g^T + I6 S), with S swapping the two columns and g = vec(F S), keeps its two
    # eigenvalues of the eigenspace of S of the sign of I6 and its largest one, along q0
    swap = qd.Matrix.zero(gs.qd_float, 6, 6)
    swap[0:3, 3:6] = identity3
    swap[3:6, 0:3] = identity3
    g = qd.Vector.zero(gs.qd_float, 6)
    g[0:3] = f_v
    g[3:6] = f_u
    norm_sq = f_u.norm_sqr() + f_v.norm_sqr()
    eigenvalue_max = 0.5 * (norm_sq + qd.sqrt(norm_sq * norm_sq + 12.0 * shear * shear))
    q0 = shear * (swap @ g) + eigenvalue_max * g
    q0_norm = q0.norm()
    if q0_norm > EPS:
        q0 = q0 / q0_norm
        sign = qd.select(shear >= 0.0, 1.0, -1.0)
        eigenspace = 0.5 * (qd.Matrix.identity(gs.qd_float, 6) + sign * swap)
        projected = eigenspace @ q0
        projected_norm_sq = projected.norm_sqr()
        shear_hessian = eigenvalue_max * q0.outer_product(q0)
        if projected_norm_sq > EPS:
            shear_hessian = shear_hessian + qd.abs(shear) * (
                eigenspace - projected.outer_product(projected) / projected_norm_sq
            )
        hessian = hessian + (2.0 * shear_stiffness) * shear_hessian
    return gradient, hessian


@qd.func
def _func_sym_eig_2x2(a: float, b: float, d: float):
    """
    Compute the closed-form eigendecomposition of a symmetric 2x2 matrix ``[[a, b], [b, d]]``.

    Returns descending eigenvalues ``(lam1, lam2)`` and an orthogonal 2x2 matrix ``V = [v1, v2]`` whose columns are the
    corresponding unit eigenvectors with ``det(V) = +1``.
    """
    EPS = qd.static(1e-30)
    shift = 0.5 * (a + d)
    half_diff = 0.5 * (a - d)
    radius = qd.sqrt(half_diff * half_diff + b * b)
    lam1 = shift + radius
    lam2 = shift - radius
    v1 = qd.Vector([1.0, 0.0], dt=gs.qd_float)
    if radius > EPS:
        if half_diff >= 0.0:
            v1 = qd.Vector([half_diff + radius, b], dt=gs.qd_float)
        else:
            v1 = qd.Vector([b, radius - half_diff], dt=gs.qd_float)
        v1 = v1 / v1.norm()
    v2 = qd.Vector([-v1[1], v1[0]], dt=gs.qd_float)
    return lam1, lam2, qd.Matrix.cols([v1, v2])


@qd.func
def func_svd_3x2(F: qd.types.matrix(3, 2)):
    """
    Compute the thin singular value decomposition (SVD) ``F = U diag(sigma) V^T`` of a 3x2 deformation gradient.

    Returns ``(U, sigma, V, u3)`` with orthonormal columns ``U = [u1, u2]``, descending non-negative singular values
    ``sigma = [s1, s2]``, orthogonal 2x2 ``V``, and left-null normal ``u3 = u1 x u2``.
    """
    SIGMA_TOL = qd.static(1e-12)
    FtF = F.transpose() @ F
    ev1, ev2, V = _func_sym_eig_2x2(FtF[0, 0], FtF[0, 1], FtF[1, 1])
    s1 = qd.sqrt(qd.max(ev1, 0.0))
    s2 = qd.sqrt(qd.max(ev2, 0.0))
    FV = F @ V
    u1 = qd.Vector([1.0, 0.0, 0.0], dt=gs.qd_float)
    if s1 > SIGMA_TOL:
        u1 = FV[:, 0] / s1
    u2 = qd.Vector.zero(gs.qd_float, 3)
    if s2 > SIGMA_TOL:
        u2 = FV[:, 1] / s2
    else:
        axis = qd.Vector([1.0, 0.0, 0.0], dt=gs.qd_float)
        if qd.abs(u1[0]) >= 0.9:
            axis = qd.Vector([0.0, 1.0, 0.0], dt=gs.qd_float)
        u2 = u1.cross(axis)
        u2 = u2 / u2.norm()
    u3 = u1.cross(u2)
    return qd.Matrix.cols([u1, u2]), qd.Vector([s1, s2], dt=gs.qd_float), V, u3


@qd.func
def _func_add_membrane_mode(hessian: qd.types.matrix(6, 6), eig: float, Q: qd.types.matrix(3, 2)):
    """Accumulate ``max(eig, 0) * vec(Q) vec(Q)^T`` into a 6x6 membrane Hessian in ``vec(F) = [f_u; f_v]``."""
    out = hessian
    if eig > 0.0:
        q = qd.Vector.zero(gs.qd_float, 6)
        q[0:3] = Q[:, 0]
        q[3:6] = Q[:, 1]
        out = out + eig * q.outer_product(q)
    return out


@qd.func
def func_stvk_shell_energy(F: qd.types.matrix(3, 2), mu: float, lam: float, strain_limit_stiffness: float) -> float:
    """
    Compute the plane-stress St. Venant-Kirchhoff (StVK) membrane energy density with optional tension-only cubic
    strain limiting.

    With Green-Lagrange strain ``E_G = 0.5 (F^T F - I_2)`` and plane-stress Lame parameters
    ``mu = E / (2 (1 + nu))``, ``lam = E nu / (1 - nu^2)``, the density is
    ``mu ||E_G||_F^2 + 0.5 lam (tr E_G)^2 + k_sl sum_i max(sigma_i - 1, 0)^3``.
    """
    E_G = 0.5 * (F.transpose() @ F - qd.Matrix.identity(gs.qd_float, 2))
    tr_E = E_G.trace()
    energy = mu * E_G.norm_sqr() + 0.5 * lam * tr_E * tr_E
    if strain_limit_stiffness > 0.0:
        FtF = F.transpose() @ F
        ev1, ev2, _ = _func_sym_eig_2x2(FtF[0, 0], FtF[0, 1], FtF[1, 1])
        d1 = qd.max(qd.sqrt(qd.max(ev1, 0.0)) - 1.0, 0.0)
        d2 = qd.max(qd.sqrt(qd.max(ev2, 0.0)) - 1.0, 0.0)
        energy = energy + strain_limit_stiffness * (d1 * d1 * d1 + d2 * d2 * d2)
    return energy


@qd.func
def func_stvk_shell_gradient_hessian(F: qd.types.matrix(3, 2), mu: float, lam: float, strain_limit_stiffness: float):
    """
    Compute the gradient and the analytically positive semi-definite (PSD) Hessian of the plane-stress StVK membrane
    energy density in the deformation gradient.

    Decomposes the 6x6 Hessian in ``vec(F) = [f_u; f_v]`` into its 6 closed-form eigenpairs (Smith et al. 2019): two
    coupled scaling modes, one in-plane rotation mode, one in-plane flip mode, and two out-of-plane normal modes,
    clamping negative eigenvalues to zero. Returns the 3x2 gradient and the 6x6 PSD Hessian.
    """
    EPS = qd.static(1e-9)
    INV_SQRT2 = qd.static(1.0 / math.sqrt(2.0))
    U, sigma, V, u3 = func_svd_3x2(F)
    s1, s2 = sigma[0], sigma[1]

    ssum = s1 * s1 + s2 * s2 - 2.0
    g1 = mu * s1 * (s1 * s1 - 1.0) + 0.5 * lam * s1 * ssum
    g2 = mu * s2 * (s2 * s2 - 1.0) + 0.5 * lam * s2 * ssum
    P11 = mu * (3.0 * s1 * s1 - 1.0) + 0.5 * lam * (3.0 * s1 * s1 + s2 * s2 - 2.0)
    P22 = mu * (3.0 * s2 * s2 - 1.0) + 0.5 * lam * (s1 * s1 + 3.0 * s2 * s2 - 2.0)
    P12 = lam * s1 * s2

    gsl1 = gs.qd_float(0.0)
    gsl2 = gs.qd_float(0.0)
    if strain_limit_stiffness > 0.0:
        if s1 > 1.0:
            d1 = s1 - 1.0
            gsl1 = 3.0 * strain_limit_stiffness * d1 * d1
            g1 = g1 + gsl1
            P11 = P11 + 6.0 * strain_limit_stiffness * d1
        if s2 > 1.0:
            d2 = s2 - 1.0
            gsl2 = 3.0 * strain_limit_stiffness * d2 * d2
            g2 = g2 + gsl2
            P22 = P22 + 6.0 * strain_limit_stiffness * d2

    V_T = V.transpose()
    gradient = U @ qd.Matrix([[g1, 0.0], [0.0, g2]], dt=gs.qd_float) @ V_T

    ev_scale1, ev_scale2, C = _func_sym_eig_2x2(P11, P12, P22)
    lam_rot = 0.5 * (P11 + P22)
    if s1 + s2 > EPS:
        lam_rot = (g1 + g2) / (s1 + s2)

    lam_flip = mu * (s1 * s1 + s1 * s2 + s2 * s2 - 1.0) + 0.5 * lam * ssum
    if strain_limit_stiffness > 0.0:
        if qd.abs(s1 - s2) > EPS:
            lam_flip = lam_flip + (gsl1 - gsl2) / (s1 - s2)
        elif s1 > 1.0:
            lam_flip = lam_flip + 6.0 * strain_limit_stiffness * (s1 - 1.0)

    lam_n1 = mu * (s1 * s1 - 1.0) + 0.5 * lam * ssum
    lam_n2 = mu * (s2 * s2 - 1.0) + 0.5 * lam * ssum
    if strain_limit_stiffness > 0.0:
        if s1 > 1.0:
            d1 = s1 - 1.0
            lam_n1 = lam_n1 + 3.0 * strain_limit_stiffness * d1 * d1 / s1
        if s2 > 1.0:
            d2 = s2 - 1.0
            lam_n2 = lam_n2 + 3.0 * strain_limit_stiffness * d2 * d2 / s2

    hessian = qd.Matrix.zero(gs.qd_float, 6, 6)
    Q_s1 = U @ qd.Matrix([[C[0, 0], 0.0], [0.0, C[1, 0]]], dt=gs.qd_float) @ V_T
    Q_s2 = U @ qd.Matrix([[C[0, 1], 0.0], [0.0, C[1, 1]]], dt=gs.qd_float) @ V_T
    Q_rot = U @ qd.Matrix([[0.0, INV_SQRT2], [-INV_SQRT2, 0.0]], dt=gs.qd_float) @ V_T
    Q_flip = U @ qd.Matrix([[0.0, INV_SQRT2], [INV_SQRT2, 0.0]], dt=gs.qd_float) @ V_T
    Q_n1 = qd.Matrix.cols([u3 * V[0, 0], u3 * V[1, 0]])
    Q_n2 = qd.Matrix.cols([u3 * V[0, 1], u3 * V[1, 1]])

    hessian = _func_add_membrane_mode(hessian, ev_scale1, Q_s1)
    hessian = _func_add_membrane_mode(hessian, ev_scale2, Q_s2)
    hessian = _func_add_membrane_mode(hessian, lam_rot, Q_rot)
    hessian = _func_add_membrane_mode(hessian, lam_flip, Q_flip)
    hessian = _func_add_membrane_mode(hessian, lam_n1, Q_n1)
    hessian = _func_add_membrane_mode(hessian, lam_n2, Q_n2)
    return gradient, hessian


@qd.func
def func_triangle_gradient_hessian(
    rest_inv: qd.types.matrix(2, 2), gradient_F: qd.types.matrix(3, 2), hessian_F: qd.types.matrix(6, 6)
):
    """
    Map the gradient and the Hessian of a function of the deformation gradient of a triangle to its vertices.

    'gradient_F' and 'hessian_F' are the 3x2 gradient and 6x6 Hessian in ``vec(F) = [f_u; f_v]`` returned by a membrane
    constitutive helper. Returns the 9-vector gradient and the 9x9 Hessian in the vertices (x1, x2, x3).
    """
    # Row k holds the derivative of each column of F with respect to vertex k, a multiple of the identity, and the
    # Jacobian of vec(F) in the vertices is its Kronecker product with the identity
    shape = qd.Matrix([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]]) @ rest_inv
    identity3 = qd.Matrix.identity(gs.qd_float, 3)
    jacobian = qd.Matrix.zero(gs.qd_float, 6, 9)
    for i_col in qd.static(range(2)):
        for i_v in qd.static(range(3)):
            jacobian[3 * i_col : 3 * i_col + 3, 3 * i_v : 3 * i_v + 3] = shape[i_v, i_col] * identity3
    gradient_vec = qd.Vector.zero(gs.qd_float, 6)
    gradient_vec[0:3] = gradient_F[:, 0]
    gradient_vec[3:6] = gradient_F[:, 1]
    return jacobian.transpose() @ gradient_vec, jacobian.transpose() @ hessian_F @ jacobian


# ------------------------------------------------------------------------------------
# ------------------------------------- bending --------------------------------------
# ------------------------------------------------------------------------------------

# A hinge is two triangles sharing an edge, its vertices given as the rows of a 4x3 matrix: the quadratic model takes
# them as (edge0, edge1, wing0, wing1) and the dihedral model as (wing0, edge0, edge1, wing1). Gradients and Hessians
# are over the stacked vertex positions of the hinge.


@qd.func
def func_quadratic_bending_energy(
    positions: qd.types.matrix(4, 3), Q: qd.types.matrix(4, 4), stiffness: float
) -> float:
    """
    Compute the quadratic bending energy of a hinge, 1/2 k sum_ab Q_ab x_a . x_b.

    'Q' is the bending form of the hinge at rest (Bergou et al. 2006), symmetric and positive semi-definite, of zero row
    sums, and 'stiffness' k its flexural rigidity.
    """
    # Zero row sums make the energy translation invariant: positions relative to the first vertex give the same value
    # without the cancellation of absolute coordinates, which buries the decrease of the line search in rounding
    positions_rel = qd.Matrix.zero(gs.qd_float, 4, 3)
    pos_ref = positions[0, :]
    for i in qd.static(range(4)):
        positions_rel[i, :] = positions[i, :] - pos_ref
    return 0.5 * stiffness * (positions_rel * (Q @ positions_rel)).sum()


@qd.func
def func_quadratic_bending_gradient_hessian(
    positions: qd.types.matrix(4, 3), Q: qd.types.matrix(4, 4), stiffness: float
):
    """
    Compute the gradient and the Hessian of the quadratic bending energy of a hinge (see func_quadratic_bending_energy).

    The Hessian is k Q_ab times the identity, constant and positive semi-definite. Returns the 12-vector gradient and
    the 12x12 Hessian.
    """
    # Relative positions, as in func_quadratic_bending_energy
    positions_rel = qd.Matrix.zero(gs.qd_float, 4, 3)
    pos_ref = positions[0, :]
    for i in qd.static(range(4)):
        positions_rel[i, :] = positions[i, :] - pos_ref
    vertices_gradient = stiffness * (Q @ positions_rel)
    identity3 = qd.Matrix.identity(gs.qd_float, 3)
    gradient = qd.Vector.zero(gs.qd_float, 12)
    hessian = qd.Matrix.zero(gs.qd_float, 12, 12)
    for i in qd.static(range(4)):
        gradient[3 * i : 3 * i + 3] = vertices_gradient[i, :]
        for j in qd.static(range(4)):
            hessian[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] = (stiffness * Q[i, j]) * identity3
    return gradient, hessian


@qd.func
def func_dihedral_angle(
    x1: qd.types.vector(3), x2: qd.types.vector(3), x3: qd.types.vector(3), x4: qd.types.vector(3)
) -> float:
    """
    Compute the signed dihedral angle of a hinge (wing1, edge1, edge2, wing2), zero for a flat hinge.

    It is the angle between the normals (x2 - x1) x (x3 - x1) and (x3 - x4) x (x2 - x4) of its two triangles, signed
    about the edge x2 -> x3.
    """
    normal1 = (x2 - x1).cross(x3 - x1)
    normal2 = (x3 - x4).cross(x2 - x4)
    edge = x3 - x2
    return qd.atan2(normal1.cross(normal2).dot(edge) / edge.norm(), normal1.dot(normal2))


@qd.func
def func_dihedral_bending_energy(angle: float, rest_angle: float, weight: float, stiffness: float) -> float:
    """
    Compute the dihedral bending energy of a hinge, w k (theta - theta_rest)^2.

    'weight' w is the squared rest length of the edge over the rest area of the two triangles, and 'stiffness' k is half
    the flexural rigidity.
    """
    deviation = angle - rest_angle
    return weight * stiffness * deviation * deviation


@qd.func
def _func_projected_spectrum(F: qd.types.matrix(4, 4), eigenvalues: qd.types.vector(4)):
    """
    Project a symmetric 4x4 matrix of known eigenvalues onto its positive eigenspace, without its eigenvectors.

    The projection sums its positive eigenvalues times the spectral projector onto their eigenspace, the Lagrange
    product of (F - lam_j I) / (lam_i - lam_j) over the other eigenvalues. Eigenvalues below 1e-7 of the largest one
    count as zero, which keeps the denominators large, and two positive eigenvalues closer than 1e-9 of it share one
    projector, onto their joint eigenspace.
    """
    RATIO_ZERO = qd.static(1e-7)
    RATIO_MERGED = qd.static(1e-9)
    scale = qd.abs(eigenvalues).max()
    identity = qd.Matrix.identity(gs.qd_float, 4)
    projected = qd.Matrix.zero(gs.qd_float, 4, 4)
    for i in qd.static(range(4)):
        is_kept = eigenvalues[i] > RATIO_ZERO * scale
        for j in qd.static(range(i)):
            if eigenvalues[j] > RATIO_ZERO * scale and qd.abs(eigenvalues[i] - eigenvalues[j]) < RATIO_MERGED * scale:
                is_kept = False
        if is_kept:
            projector = identity
            for j in qd.static(range(4)):
                if qd.static(j != i):
                    is_merged = (
                        eigenvalues[j] > RATIO_ZERO * scale
                        and qd.abs(eigenvalues[i] - eigenvalues[j]) < RATIO_MERGED * scale
                    )
                    if not is_merged:
                        projector = projector @ (F - eigenvalues[j] * identity) / (eigenvalues[i] - eigenvalues[j])
            projected = projected + eigenvalues[i] * projector
    return projected


@qd.func
def func_dihedral_bending_gradient_hessian(
    positions: qd.types.matrix(4, 3), rest_angle: float, weight: float, stiffness: float
):
    """
    Compute the gradient and the positive semi-definite Hessian of the dihedral bending energy of a hinge (see
    func_dihedral_bending_energy).

    The Hessian is projected analytically (Wang et al. 2023, "Stable Discrete Bending by Analytic Eigensystem"): it is
    Z F Z^T in an invariant subspace Z spanned by eight products of a vertex weight vector with a geometric direction,
    its 8x8 core F being two 4x4 blocks of closed-form eigenvalues, each clamped to its positive part. A degenerate
    hinge (zero edge, flat triangle, or wing on the edge) gives a zero gradient and Hessian. Returns the 12-vector
    gradient and the 12x12 Hessian in the order of the rows of 'positions'.
    """
    EPS = qd.static(1e-30)
    PI = qd.static(math.pi)
    gradient = qd.Vector.zero(gs.qd_float, 12)
    hessian = qd.Matrix.zero(gs.qd_float, 12, 12)
    # The analysis takes the edge first then the wings: (edge1, edge2, wing1, wing2)
    p1 = positions[1, :]
    p2 = positions[2, :]
    p3 = positions[0, :]
    p4 = positions[3, :]
    edge = p2 - p1
    length = edge.norm()
    normal1 = edge.cross(p3 - p1)
    normal2 = (p1 - p2).cross(p4 - p2)
    area1 = normal1.norm()
    area2 = normal2.norm()
    altitude = (p3 - p1) - (p3 - p1).dot(edge) / (length * length) * edge
    altitude_norm = altitude.norm()
    if length > EPS and area1 > EPS and area2 > EPS and altitude_norm > EPS:
        direction = edge / length
        unit_normal1 = normal1 / area1
        unit_normal2 = normal2 / area2
        inward = -altitude / altitude_norm
        coord1 = (p3 - p1).dot(direction) / length
        coord2 = (p4 - p1).dot(direction) / length
        # The angle of the analysis is pi minus the dihedral angle, pi for a flat hinge
        angle = PI - qd.atan2(normal1.cross(normal2).dot(direction), normal1.dot(normal2))
        rest = PI - rest_angle
        stiffness_angle = 2.0 * stiffness
        moment = stiffness_angle * (angle - rest)

        weights1 = qd.Vector([coord1 - 1.0, -coord1, 1.0, 0.0]) * (length / area1)
        weights2 = qd.Vector([coord2 - 1.0, -coord2, 0.0, 1.0]) * (length / area2)
        weights_edge = qd.Vector([1.0, -1.0, 0.0, 0.0]) / length
        sin = qd.sin(angle)
        cos = qd.cos(angle)
        sin_2theta = 2.0 * sin * cos
        cos_2theta = cos * cos - sin * sin
        core1 = qd.Matrix(
            [
                [stiffness_angle, -stiffness_angle * cos, stiffness_angle * sin, moment],
                [
                    -stiffness_angle * cos,
                    stiffness_angle * cos * cos - moment * sin_2theta,
                    -0.5 * stiffness_angle * sin_2theta - moment * cos_2theta,
                    0.0,
                ],
                [
                    stiffness_angle * sin,
                    -0.5 * stiffness_angle * sin_2theta - moment * cos_2theta,
                    stiffness_angle * sin * sin + moment * sin_2theta,
                    0.0,
                ],
                [moment, 0.0, 0.0, 0.0],
            ]
        )
        core2 = moment * qd.Matrix(
            [
                [-sin * cos, sin * sin, -cos, 1.0],
                [sin * sin, sin * cos, sin, 0.0],
                [-cos, sin, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
            ]
        )
        radius = qd.sqrt(stiffness_angle * stiffness_angle + moment * moment)
        root1 = qd.sqrt(sin * sin + 4.0 * (1.0 - cos))
        root2 = qd.sqrt(sin * sin + 4.0 * (1.0 + cos))
        eigenvalues1 = qd.Vector([stiffness_angle + radius, moment, stiffness_angle - radius, -moment])
        eigenvalues2 = 0.5 * moment * qd.Vector([sin + root1, root2 - sin, sin - root1, -sin - root2])

        # The subspace of each block, column c being the product of a weight vector over the vertices with a direction
        for i_block in range(2):
            core = core1
            eigenvalues = eigenvalues1
            if i_block == 1:
                core = core2
                eigenvalues = eigenvalues2
            projected = _func_projected_spectrum(core, eigenvalues)
            basis = qd.Matrix.zero(gs.qd_float, 12, 4)
            for i_v in qd.static(range(4)):
                if i_block == 0:
                    basis[3 * i_v : 3 * i_v + 3, 0] = weights1[i_v] * unit_normal1
                    basis[3 * i_v : 3 * i_v + 3, 1] = weights2[i_v] * unit_normal1
                    basis[3 * i_v : 3 * i_v + 3, 2] = weights2[i_v] * inward
                    basis[3 * i_v : 3 * i_v + 3, 3] = weights1[i_v] * inward
                else:
                    basis[3 * i_v : 3 * i_v + 3, 0] = weights_edge[i_v] * unit_normal1
                    basis[3 * i_v : 3 * i_v + 3, 1] = weights_edge[i_v] * inward
                    basis[3 * i_v : 3 * i_v + 3, 2] = weights2[i_v] * direction
                    basis[3 * i_v : 3 * i_v + 3, 3] = weights1[i_v] * direction
            hessian = hessian + basis @ projected @ basis.transpose()
        hessian = weight * hessian
        for i_v in qd.static(range(4)):
            gradient[3 * i_v : 3 * i_v + 3] = (
                weight * moment * (weights1[i_v] * unit_normal1 + weights2[i_v] * unit_normal2)
            )

    # Back from (edge1, edge2, wing1, wing2) to the order of the rows of 'positions'
    ORDER = qd.static((2, 0, 1, 3))
    gradient_out = qd.Vector.zero(gs.qd_float, 12)
    hessian_out = qd.Matrix.zero(gs.qd_float, 12, 12)
    for i_v in qd.static(range(4)):
        i_src = qd.static(ORDER[i_v])
        gradient_out[3 * i_v : 3 * i_v + 3] = gradient[3 * i_src : 3 * i_src + 3]
        for j_v in qd.static(range(4)):
            j_src = qd.static(ORDER[j_v])
            hessian_out[3 * i_v : 3 * i_v + 3, 3 * j_v : 3 * j_v + 3] = hessian[
                3 * i_src : 3 * i_src + 3, 3 * j_src : 3 * j_src + 3
            ]
    return gradient_out, hessian_out


# ------------------------------------------------------------------------------------
# ----------------------------- volumetric elasticity --------------------------------
# ------------------------------------------------------------------------------------

# The deformation gradient F of a tetrahedron maps its rest edges to world edges,
# F = [x1 - x0, x2 - x0, x3 - x0] Dm^-1, with det(Dm) > 0. The Stable Neo-Hookean model
# (Smith et al. 2018) uses Lame parameters adjusted to (mu = 4/3 mu_0, lam = lam_0 + 5/6 mu_0)
# so its small-strain linearization matches linear elasticity with (mu_0, lam_0).


@qd.func
def func_tet_deformation_gradient(
    x0: qd.types.vector(3),
    x1: qd.types.vector(3),
    x2: qd.types.vector(3),
    x3: qd.types.vector(3),
    rest_inv: qd.types.matrix(3, 3),
):
    """Compute the 3x3 deformation gradient of a tetrahedron from its vertices and rest inverse."""
    return qd.Matrix.cols([x1 - x0, x2 - x0, x3 - x0]) @ rest_inv


@qd.func
def func_stable_neohookean_energy(F: qd.types.matrix(3, 3), mu: float, lam: float) -> float:
    """
    Compute the Stable Neo-Hookean energy density (Smith et al. 2018), shifted to vanish at rest (F = I).

    'mu' and 'lam' are the adjusted Lame parameters (mu = 4/3 mu_0, lam = lam_0 + 5/6 mu_0).
    """
    alpha = 1.0 + 0.75 * mu / lam
    Ic = F.norm_sqr()
    J = F.determinant()
    psi_0 = -0.5 * mu * qd.log(4.0) + 0.5 * lam * (1.0 - alpha) * (1.0 - alpha)
    return 0.5 * mu * (Ic - 3.0) - 0.5 * mu * qd.log(Ic + 1.0) + 0.5 * lam * (J - alpha) * (J - alpha) - psi_0


@qd.func
def func_stable_neohookean_pk1(F: qd.types.matrix(3, 3), mu: float, lam: float):
    """Compute the first Piola-Kirchhoff stress tensor of the Stable Neo-Hookean energy density."""
    alpha = 1.0 + 0.75 * mu / lam
    Ic = F.norm_sqr()
    J = F.determinant()
    cof = qd.Matrix.cols([F[:, 1].cross(F[:, 2]), F[:, 2].cross(F[:, 0]), F[:, 0].cross(F[:, 1])])
    return mu * (1.0 - 1.0 / (Ic + 1.0)) * F + lam * (J - alpha) * cof


@qd.func
def func_stable_neohookean_hessian_frame(
    F: qd.types.matrix(3, 3),
    mu: float,
    lam: float,
    eigen_tolerance: float,
    max_sweeps: int,
):
    """
    Compute the SVD-frame factors of the positive semi-definite Stable Neo-Hookean Hessian (Smith et al. 2019).

    Returns `(U, V, Sp, cs, cd)`: proper rotations `U, V` from `F = U S V^T`, the PSD-projected 3x3 stretching block
    `Sp`, and the PSD-projected twist/flip off-diagonal coefficients `(cs, cd)` for each axis pair.
    """
    U, S, V = gu.qd_svd(F)
    s0, s1, s2 = S[0, 0], S[1, 1], S[2, 2]
    s = qd.Vector([s0, s1, s2])
    Ic = s.norm_sqr()
    J = s0 * s1 * s2
    alpha = 1.0 + 0.75 * mu / lam
    c1 = mu * (1.0 - 1.0 / (Ic + 1.0))
    c2 = 2.0 * mu / ((Ic + 1.0) * (Ic + 1.0))
    cJ = lam * (J - alpha)
    j_grad = qd.Vector([s1 * s2, s2 * s0, s0 * s1])

    A = (
        c1 * qd.Matrix.identity(gs.qd_float, 3)
        + c2 * s.outer_product(s)
        + lam * j_grad.outer_product(j_grad)
        + cJ * qd.Matrix([[0.0, s2, s1], [s2, 0.0, s0], [s1, s0, 0.0]], dt=gs.qd_float)
    )
    Sp = gu.qd_project_psd(A, 3, 0.0, eigen_tolerance, max_sweeps)

    cs = qd.Vector.zero(gs.qd_float, 3)
    cd = qd.Vector.zero(gs.qd_float, 3)
    for k in qd.static(range(3)):
        sk = s[k]
        lam_twist = qd.max(c1 + cJ * sk, 0.0)
        lam_flip = qd.max(c1 - cJ * sk, 0.0)
        cs[k] = 0.5 * (lam_flip + lam_twist)
        cd[k] = 0.5 * (lam_flip - lam_twist)
    return U, V, Sp, cs, cd


@qd.func
def func_isotropic_frame_block(
    Sp: qd.types.matrix(3, 3),
    cs: qd.types.vector(3),
    cd: qd.types.vector(3),
    y_a: qd.types.vector(3),
    y_b: qd.types.vector(3),
):
    """Assemble one 3x3 SVD-frame Hessian block K_hat_ab for isotropic elasticity from `(Sp, cs, cd)` and `y_a, y_b`."""
    return qd.Matrix(
        [
            [
                Sp[0, 0] * y_a[0] * y_b[0] + cs[2] * y_a[1] * y_b[1] + cs[1] * y_a[2] * y_b[2],
                Sp[0, 1] * y_a[0] * y_b[1] + cd[2] * y_a[1] * y_b[0],
                Sp[0, 2] * y_a[0] * y_b[2] + cd[1] * y_a[2] * y_b[0],
            ],
            [
                Sp[1, 0] * y_a[1] * y_b[0] + cd[2] * y_a[0] * y_b[1],
                Sp[1, 1] * y_a[1] * y_b[1] + cs[2] * y_a[0] * y_b[0] + cs[0] * y_a[2] * y_b[2],
                Sp[1, 2] * y_a[1] * y_b[2] + cd[0] * y_a[2] * y_b[1],
            ],
            [
                Sp[2, 0] * y_a[2] * y_b[0] + cd[1] * y_a[0] * y_b[2],
                Sp[2, 1] * y_a[2] * y_b[1] + cd[0] * y_a[1] * y_b[2],
                Sp[2, 2] * y_a[2] * y_b[2] + cs[1] * y_a[0] * y_b[0] + cs[0] * y_a[1] * y_b[1],
            ],
        ],
        dt=gs.qd_float,
    )
