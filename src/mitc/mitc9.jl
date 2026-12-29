"""
    MITC{9} <: TiedShear{9,12,T}

Mixed Interpolation of Tensorial Components data for the 9-node quadrilateral shell element
(Bucalem & Bathe 1993).

Tying points (reference domain ``[-1,1]^2``), on the ``\\pm1/\\sqrt3`` Gauss lines:
  ``\\gamma_1 = a_1 \\cdot d`` at ``(\\pm1/\\sqrt3,\\ -1), (\\pm1/\\sqrt3,\\ 0), (\\pm1/\\sqrt3,\\ +1)``
  ``\\gamma_2 = a_2 \\cdot d`` at ``(-1,\\ \\pm1/\\sqrt3), (0,\\ \\pm1/\\sqrt3), (+1,\\ \\pm1/\\sqrt3)``
Each condition ties a single covariant component, so ``M = 12`` and the off-component
components of `h_tie` vanish.

Assumed field: ``\\tilde\\gamma_1 \\in`` span``\\{1,\\xi_1\\}\\otimes\\{1,\\xi_2,\\xi_2^2\\}`` — linear in ``\\xi_1``,
quadratic in ``\\xi_2`` — and ``\\tilde\\gamma_2`` its transpose. The ``\\pm1/\\sqrt3`` stations are the
superconvergent points of the degree that is dropped.
"""
MITC9(ip_shape::Interpolation, qr::QuadratureRule; ip_geo::Interpolation = ip_shape) = TiedShear{9}(ip_shape, qr, MITC9; ip_geo)

# Gauss station of the reduced direction: γ₁ is sampled at ξ₁ = ∓S_Q9, γ₂ at ξ₂ = ∓S_Q9.
const S_Q9 = 1 / sqrt(3)

tying_conditions(::typeof(MITC9)) = (
    ((Vec{2}((-S_Q9, -1.0)), Ê₁), (Vec{2}((S_Q9, -1.0)), Ê₁),
     (Vec{2}((-S_Q9,  0.0)), Ê₁), (Vec{2}((S_Q9,  0.0)), Ê₁),
     (Vec{2}((-S_Q9,  1.0)), Ê₁), (Vec{2}((S_Q9,  1.0)), Ê₁),
     (Vec{2}((-1.0, -S_Q9)), Ê₂), (Vec{2}((0.0, -S_Q9)), Ê₂), (Vec{2}((1.0, -S_Q9)), Ê₂),
     (Vec{2}((-1.0,  S_Q9)), Ê₂), (Vec{2}((0.0,  S_Q9)), Ê₂), (Vec{2}((1.0,  S_Q9)), Ê₂)),
    (ξ -> Vec{2}((1.0, 0.0)),           ξ -> Vec{2}((ξ[1], 0.0)),
     ξ -> Vec{2}((ξ[2], 0.0)),          ξ -> Vec{2}((ξ[1]*ξ[2], 0.0)),
     ξ -> Vec{2}((ξ[2]^2, 0.0)),        ξ -> Vec{2}((ξ[1]*ξ[2]^2, 0.0)),
     ξ -> Vec{2}((0.0, 1.0)),           ξ -> Vec{2}((0.0, ξ[1])),
     ξ -> Vec{2}((0.0, ξ[2])),          ξ -> Vec{2}((0.0, ξ[1]*ξ[2])),
     ξ -> Vec{2}((0.0, ξ[1]^2)),        ξ -> Vec{2}((0.0, ξ[1]^2*ξ[2]))),
)

# In-plane part of MITC9 (Bucalem & Bathe 1993), selected by `membrane = MITC9`: E₁₁ and E₂₂ are
# tied at the stations and in the spaces of γ₁ and γ₂, and E₁₂ at the 2×2 Gauss points against the
# bilinear space.
membrane_tying_conditions(::typeof(MITC9)) = (
    (Tuple((Vec{2}((x, y)), Ê₁₁) for y in (-1.0, 0.0, 1.0) for x in (-s_Q9, s_Q9))...,
     Tuple((Vec{2}((x, y)), Ê₂₂) for y in (-s_Q9, S_Q9) for x in (-1.0, 0.0, 1.0))...,
     Tuple((Vec{2}((x, y)), Ê₁₂) for y in (-s_Q9, S_Q9) for x in (-s_Q9, s_Q9))...),
    (Tuple(ξ -> ξ[1]^i * ξ[2]^j * Ê₁₁ for j in 0:2 for i in 0:1)...,
     Tuple(ξ -> ξ[1]^i * ξ[2]^j * Ê₂₂ for j in 0:1 for i in 0:2)...,
     Tuple(ξ -> ξ[1]^i * ξ[2]^j * Ê₁₂ for j in 0:1 for i in 0:1)...)
)
