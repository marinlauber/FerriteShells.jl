using Tensors
using ForwardDiff

abstract type AbstractMaterial end

"""
    LinearElastic(E, ν, thickness=1.0)

Linear elastic shell material defined by Young's modulus `E`, Poisson's ratio `ν`,
and thickness `thickness`.
"""
struct LinearElastic{T} <: AbstractMaterial
    E::T
    ν::T
    thickness::T
    function LinearElastic(E::T, ν::T, thickness::T=one(T)) where T
        @assert E > 0 "Young's modulus must be positive"
        @assert 0 ≤ ν < 0.5 "Poisson's ratio must be in [0, 0.5)"
        @assert thickness > 0 "Thickness must be positive"
        new{typeof(E)}(E, ν, thickness)
    end
end

# LinearElastic: frame arguments accepted but ignored.
function membrane_stress_and_tangent(mat::LinearElastic, c_ms::SymmetricTensor{2,2,T},
                                     A_metric, A₁=nothing, A₂=nothing, G₃=nothing) where T
    Aup = inv(A_metric)
    μ = mat.E * mat.thickness / (2*(1 + mat.ν))
    λ = mat.ν * mat.thickness * mat.E / (1 - mat.ν^2)
    # C^{αβγδ} = λ Aup^{αβ} Aup^{γδ} + μ (Aup^{αγ} Aup^{βδ} + Aup^{αδ} Aup^{βγ})
    C = λ * (Aup ⊗ Aup) + μ * symmetric(otimesu(Aup, Aup) + otimesl(Aup, Aup))
    return C ⊡ ((c_ms - A_metric) / 2), C
end

# LinearElastic: frame arguments accepted but ignored.
function shear_stiffness(mat::LinearElastic, c_ms, A_metric::SymmetricTensor{2,2,T},
                         A₁=nothing, A₂=nothing, G₃=nothing) where T
    cs  = T(5//6) * mat.E / (2*(1 + mat.ν)) * mat.thickness
    Aup = inv(A_metric)
    SymmetricTensor{2,2,T}((cs*Aup[1,1], cs*Aup[1,2], cs*Aup[2,2]))
end

# used to specialise the Hyperelastic formulation
abstract type Compressible end
abstract type Incompressible end
"""
    Hyperelastic(W, thickness=1.0; incompressible=true)

Hyperelastic shell material defined by a full 3D strain energy density
`W(C::SymmetricTensor{2,3,T}) -> T`.

The through-thickness component `C₃₃` of the natural-frame right Cauchy–Green tensor is
not a degree of freedom of the shell — it is condensed out of `W`, and `incompressible`
selects which condition does it.

`incompressible=true` (default) enforces the *kinematic* constraint `det(C) = 1`, which
gives `C₃₃` analytically from the in-plane metric `C_αβ` and transverse shear `C_α3 = γ_α`
(no iteration):

```math
C_{33} = \\frac{\\det A + C_{22}\\gamma_1^2 - 2C_{12}\\gamma_1\\gamma_2 + C_{11}\\gamma_2^2}{\\det_2(C_{\\alpha\\beta})}
```

Because the reduced energy is then differentiated with `C₃₃(C_αβ)` substituted, the chain
rule reproduces exactly the pressure multiplier that `S³³ = 0` would give, so plane stress
holds as well.  This is the correct — and cheapest — choice for a genuinely incompressible
`W` (Neo-Hookean, Mooney–Rivlin, …).

`incompressible=false` enforces the *static* plane-stress condition `S³³ = 2 ∂W/∂C₃₃ = 0`
instead, solved by Newton on `C₃₃` (started from the incompressible value, quadratic
convergence; exact in one step for energies quadratic in the Green–Lagrange strain).
Use this for any compressible `W` — Saint-Venant–Kirchhoff, compressible Neo-Hookean, or
anything carrying a volumetric term `U(J)`, all of which are otherwise silently forced to
`ν = 0.5`.  `W` must depend on `C₃₃` (every physical 3D energy does).

Transverse shear carries the same `κ_s = 5/6` correction as [`LinearElastic`](@ref),
applied as `γ → √κ_s·γ` before `W` is evaluated.

Bending and shear are integrated through the thickness: the RM kernels (explicit and
`_FD!`) and the KL bending energy evaluate `W` at `C_αβ(ξ₃) = c_αβ + 2ξ₃κ_αβ` on the
`thickness_qr` rule mapped to `ξ₃ ∈ [-t/2, t/2]`, so membrane, bending and shear resultants are
coupled. `thickness_qr` is any Ferrite `QuadratureRule{RefLine}`; the default 3-point
Gauss–Legendre `QuadratureRule{RefLine}(3)` is exact when `W` is a polynomial of degree ≤ 5 in `ξ₃`.
Use e.g. `QuadratureRule{RefLine}(5)` for strongly nonlinear `W` at large `t·κ`, or
`QuadratureRule{RefLine}(:lobatto, n)` to place points on the top and bottom surfaces. The
membrane-only kernels use the midsurface value `t·W(c)`; [`bending_residuals_RM!`](@ref) and
[`bending_tangent_RM!`](@ref) add the remainder, so the split and fused kernels agree.

Note: `W` runs inside nested `ForwardDiff` (and, under `incompressible=false`, a
Newton iteration underneath that), so it must be type-stable — closing over
non-`const` globals allocates on every call. Prefer a callable struct, as in the
Saint-Venant–Kirchhoff example below.

Example — Neo-Hookean incompressible

```julia
struct NeoHookean{T}
    μ::T
end
(w::NeoHookean)(C) = w.μ/2 * (tr(C) - 3)

μ = 80.0e3; t = 1.0e-3
mat = Hyperelastic(NeoHookean(μ), t)
```

Example — Mooney–Rivlin

```julia
struct MooneyRivlin{T}
    c₁::T
    c₂::T
end
(w::MooneyRivlin)(C) = w.c₁*(tr(C) - 3) + w.c₂*((tr(C)^2 - C ⊡ C)/2 - 3)

c₁ = 40.0e3; c₂ = 20.0e3; t = 1.0e-3
mat = Hyperelastic(MooneyRivlin(c₁, c₂), t)
```

Example — Saint-Venant–Kirchhoff (compressible, `ν = 0.3`), type-stable functor form

```julia
struct SaintVenantKirchhoff{T}
    λ::T
    μ::T
end
(w::SaintVenantKirchhoff)(C) = (Eg = (C - one(C))/2; w.λ/2 * tr(Eg)^2 + w.μ * (Eg ⊡ Eg))

E = 0.35e8; ν = 0.3; t = 0.2e-3
mat = Hyperelastic(SaintVenantKirchhoff(E*ν/((1+ν)*(1-2ν)), E/(2*(1+ν))), t; incompressible=false)
```
"""
struct Hyperelastic{I, F, T<:AbstractFloat, Q<:QuadratureRule{RefLine}} <: AbstractMaterial
    W              :: F
    thickness      :: T
    thickness_qr   :: Q
    function Hyperelastic(W::F, thickness::T=one(Float64); incompressible::Bool=true,
                          thickness_qr::Q=QuadratureRule{RefLine}(3)) where {F, T<:AbstractFloat, Q<:QuadratureRule{RefLine}}
        @assert thickness > 0 "Thickness must be positive"
        I = incompressible ? Incompressible : Compressible
        new{I, F, T, Q}(W, thickness, thickness_qr)
    end
end

# C₃₃ from det(C_nat) = det_A so that det(C_cart) = 1 (physical incompressibility).
# det_A = det(A_metric) = |A₁ × A₂|² (reference area element squared).
# Reduces to det_A/det₂(c) when γ=0 (KL / no-shear limit).
@inline get_C33(c::SymmetricTensor{2,2}, γ₁, γ₂, det_A) = (det_A + c[2,2]*γ₁^2 - 2*c[1,2]*γ₁*γ₂ + c[1,1]*γ₂^2) / det(c)
@inline get_C33(::Hyperelastic{Incompressible}, c::SymmetricTensor{2,2}, γ₁, γ₂, det_A, Jinv) = get_C33(c, γ₁, γ₂, det_A)

# Build the full 3×3 right Cauchy–Green tensor.
# SymmetricTensor{2,3} lower-triangle column-major storage: (C₁₁,C₁₂,C₁₃,C₂₂,C₂₃,C₃₃)
@inline function build_C3D(c::SymmetricTensor{2,2}, γ₁, γ₂, C33)
    TT = promote_type(eltype(c), typeof(C33))
    SymmetricTensor{2,3,TT}((TT(c[1,1]), TT(c[1,2]), TT(γ₁), TT(c[2,2]), TT(γ₂), TT(C33)))
end

# Reference Jacobian: columns = A₁, A₂, G₃ in Cartesian.  Stored column-major.
@inline J_ref(A₁, A₂, G₃) = Tensor{2,3}((A₁[1],A₁[2],A₁[3], A₂[1],A₂[2],A₂[3], G₃[1],G₃[2],G₃[3]))

# Reference data the Hyperelastic energy needs at a point: det(A_metric) and J_ref⁻¹.
@inline reference_frame(A_metric, A₁, A₂, G₃) = det(A_metric), inv(J_ref(A₁, A₂, G₃))

# Points ξ₃ ∈ [-t/2, t/2] and weights (summing to t) of the through-thickness rule,
# mapped from the reference line [-1, 1].
@inline function thickness_points(mat::Hyperelastic)
    h = mat.thickness / 2
    ((h * ξ[1], h * w) for (ξ, w) in zip(Ferrite.getpoints(mat.thickness_qr), Ferrite.getweights(mat.thickness_qr)))
end

# Transform C_nat (natural frame) → C_cart (Cartesian): C_cart = Jinv' C_nat Jinv.
@inline to_C_cart(C_nat::SymmetricTensor{2,3}, Jinv::Tensor{2,3}) = symmetric(Jinv' ⋅ Tensor{2,3}(C_nat) ⋅ Jinv)

# Strip every layer of ForwardDiff nesting — used to branch on primal values only.
@inline rawvalue(x::Real) = x
@inline rawvalue(x::ForwardDiff.Dual) = rawvalue(ForwardDiff.value(x))


# Transverse shear correction κ_s = 5/6
const κₛ = sqrt(5/6)

# C₃₃ from the plane-stress condition S³³ = 2 ∂W/∂C₃₃ = 0, i.e. W stationary in C₃₃.
@inline function get_C33(mat::Hyperelastic{Compressible}, c::SymmetricTensor{2,2}, γ₁, γ₂, det_A, Jinv)
    f(x)  = mat.W(to_C_cart(build_C3D(c, γ₁, γ₂, x), Jinv))
    df(x) = ForwardDiff.derivative(f, x)
    C33 = get_C33(c, γ₁, γ₂, det_A) # initial guess
    for _ in 1:20
        δ = df(C33) / ForwardDiff.derivative(df, C33)
        C33 -= δ
        abs(rawvalue(δ)) ≤ 1e-13 * (1 + abs(rawvalue(C33))) && break
    end
    C33
end

# Evaluate W at the physical Cartesian C, no shear (γ=0).
@inline function W_phys(mat::Hyperelastic, c::SymmetricTensor{2,2}, det_A, Jinv)
    z = zero(eltype(c))
    W_phys(mat, c, z, z, det_A, Jinv)
end

# Evaluate W at the physical Cartesian C, with shear γ₁, γ₂ (scaled by √κ_s).
@inline function W_phys(mat::Hyperelastic, c::SymmetricTensor{2,2}, γ₁, γ₂, det_A, Jinv)
    g₁ = κₛ * γ₁; g₂ = κₛ * γ₂
    C33 = get_C33(mat, c, g₁, g₂, det_A, Jinv)
    mat.W(to_C_cart(build_C3D(c, g₁, g₂, C33), Jinv))
end

# Membrane stress N and consistent tangent C via nested gradient of W_phys.
# N^{αβ} = 2t ∂W/∂C_{αβ}; factor 2 from Tensors.jl Mandel off-diagonal convention.
membrane_stress_and_tangent(mat::Hyperelastic, c_ms::SymmetricTensor{2,2}, A_metric, A₁, A₂, G₃) =
    membrane_stress_and_tangent(mat, c_ms, reference_frame(A_metric, A₁, A₂, G₃))
function membrane_stress_and_tangent(mat::Hyperelastic, c_ms::SymmetricTensor{2,2}, (det_A, Jinv)::Tuple)
    ∇W(c) = gradient(x -> W_phys(mat, x, det_A, Jinv), c)
    H, S  = gradient(∇W, c_ms, :all)
    N = 2 * mat.thickness * S
    C = 4 * mat.thickness * H
    return N, C
end

# Transverse shear stiffness in the physical Cartesian frame.
shear_stiffness(mat::Hyperelastic, c_ms::SymmetricTensor{2,2}, A_metric, A₁, A₂, G₃) =
    shear_stiffness(mat, c_ms, reference_frame(A_metric, A₁, A₂, G₃))
function shear_stiffness(mat::Hyperelastic, c_ms::SymmetricTensor{2,2,T}, (det_A, Jinv)::Tuple) where T
    W_sh(γ) = W_phys(mat, c_ms, γ[1], γ[2], det_A, Jinv)
    Cs_full = mat.thickness * hessian(W_sh, zero(Vec{2,T}))
    SymmetricTensor{2,2,T}((Cs_full[1,1], Cs_full[1,2], Cs_full[2,2]))
end

# Bending stiffness D = t²/12·C from the membrane tangent C.
@inline bending_stiffness(mat, C) = (mat.thickness^2 / 12) * C

# Membrane stress and tangent, bending stiffness and shear stiffness, with the membrane
# tangent evaluated once — for Hyperelastic it is the dominant per-point cost, and the
# reference frame it shares with the shear stiffness is built once too.
function shell_stress_and_stiffness(mat::LinearElastic, c_ms, A_metric, A₁=nothing, A₂=nothing, G₃=nothing)
    N, C = membrane_stress_and_tangent(mat, c_ms, A_metric)
    N, C, bending_stiffness(mat, C), shear_stiffness(mat, c_ms, A_metric)
end
function shell_stress_and_stiffness(mat::Hyperelastic, c_ms, A_metric, A₁, A₂, G₃)
    ref  = reference_frame(A_metric, A₁, A₂, G₃)
    N, C = membrane_stress_and_tangent(mat, c_ms, ref)
    N, C, bending_stiffness(mat, C), shear_stiffness(mat, c_ms, ref)
end

# Any other material, through its membrane_stress_and_tangent / bending_and_shear_stiffness.
function shell_stress_and_stiffness(mat, c_ms, A_metric, A₁=nothing, A₂=nothing, G₃=nothing)
    N, C  = membrane_stress_and_tangent(mat, c_ms, A_metric, A₁, A₂, G₃)
    D, Cs = bending_and_shear_stiffness(mat, c_ms, A_metric, A₁, A₂, G₃)
    N, C, D, Cs
end

# Bending and shear stiffness tensors in the physical Cartesian frame.
function bending_and_shear_stiffness(mat::Union{LinearElastic,Hyperelastic}, c_ms, A_metric,
                                     A₁=nothing, A₂=nothing, G₃=nothing)
    _, _, D, Cs = shell_stress_and_stiffness(mat, c_ms, A_metric, A₁, A₂, G₃)
    D, Cs
end
# Section response at a quadrature point of a Reissner–Mindlin shell: the stress resultants
# N = ∂Π/∂E, M = ∂Π/∂κ, Q = ∂Π/∂γ of the section energy Π(E, κ, γ), and its Hessian split into
# the blocks Cᴺᴺ, Cᴹᴹ, Cᵞᵞ and the couplings Cᴺᴹ, Cᴺᵞ = (∂N/∂γ₁, ∂N/∂γ₂), Cᴹᵞ.
# Materials without through-thickness coupling (`is_coupled` false) leave the couplings `nothing`.
is_coupled(mat) = false
is_coupled(::Hyperelastic) = true

function section_response(mat, c_ms, κ, γ, A_metric, A₁=nothing, A₂=nothing, G₃=nothing)
    N, C, D, Cs = shell_stress_and_stiffness(mat, c_ms, A_metric, A₁, A₂, G₃)
    (; N, M = D ⊡ κ, Q = Cs ⋅ γ, Cᴺᴺ = C, Cᴹᴹ = D, Cᵞᵞ = Cs, Cᴺᴹ = nothing, Cᴺᵞ = nothing, Cᴹᵞ = nothing)
end

# Hyperelastic: Π = ∫ W(c_ms + 2ξκ, γ) dξ over ξ ∈ [-t/2, t/2] by `mat.thickness_qr`
function section_response(mat::Hyperelastic, c_ms::SymmetricTensor{2,2,T}, κ, γ, A_metric, A₁, A₂, G₃) where T
    det_A, Jinv = reference_frame(A_metric, A₁, A₂, G₃)
    # W as a function of the natural-frame tensor X = [c γ; γᵀ ·] (X₃₃ unused)
    W(X) = W_phys(mat, SymmetricTensor{2,2}((X[1,1], X[1,2], X[2,2])), X[1,3], X[2,3], det_A, Jinv)
    z2 = zero(SymmetricTensor{2,2,T}); z4 = zero(SymmetricTensor{4,2,T})
    N = M = z2; Q = zero(Vec{2,T}); Cᴺᴺ = Cᴺᴹ = Cᴹᴹ = z4; Cᵞᵞ = z2; Cᴺᵞ = Cᴹᵞ = (z2, z2)
    for (ξ, w) in thickness_points(mat) # integrate
        c = c_ms + 2ξ*κ
        H, G = hessian(W, SymmetricTensor{2,3}((c[1,1], c[1,2], γ[1], c[2,2], γ[2], zero(T))), :all)
        n  = SymmetricTensor{2,2}((i, j) -> 2G[i,j])
        ℂ  = SymmetricTensor{4,2}((i, j, k, l) -> 4H[i,j,k,l])
        nγ = ntuple(r -> SymmetricTensor{2,2}((i, j) -> 4H[i,j,r,3]), 2)
        N += w*n;    M += (w*ξ)*n;    Q += w*Vec{2}((2G[1,3], 2G[2,3]))
        Cᴺᴺ += w*ℂ;  Cᴺᴹ += (w*ξ)*ℂ;  Cᴹᴹ += (w*ξ^2)*ℂ
        Cᵞᵞ += w*SymmetricTensor{2,2}((i, j) -> 4H[i,3,j,3])
        Cᴺᵞ = map((a, b) -> a + w*b, Cᴺᵞ, nγ)
        Cᴹᵞ = map((a, b) -> a + (w*ξ)*b, Cᴹᵞ, nγ)
    end
    (; N, M, Q, Cᴺᴺ, Cᴹᴹ, Cᵞᵞ, Cᴺᴹ, Cᴺᵞ, Cᴹᵞ)
end
