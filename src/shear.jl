"""
    AbstractShearTreatment

How the covariant transverse shear strains reach the quadrature points of a [`ShellCellValues`](@ref):
[`FullShear`](@ref) evaluates them there, [`TiedShear`](@ref) interpolates them from tying points.
Select one with the `shear` keyword of `ShellCellValues`.
"""
abstract type AbstractShearTreatment end

"""
    TiedShear{N,M,T}

Assumed transverse shear data for the N-node shell element, shared by the MITC schemes (Mixed
Interpolation of Tensorial Components, Bucalem & Bathe 1993) and [`ReducedShear`](@ref).
Eliminates transverse shear locking by evaluating the covariant shear strains ``\\gamma_\\alpha = a_\\alpha \\cdot d`` at fixed
tying points and interpolating back to Gauss points.

The `M` tying entries are *component-tagged*: entry `k` ties the covariant component `α_tie[k]`
at `ξ_tie[k]`, and the weights `h_tie[q,k]::Vec{2}` span all entries,
``\\gamma_\\alpha(\\xi_q) = \\sum_k h^\\alpha_{qk}\\,\\gamma_k`` with ``h^\\alpha_{qk}`` = `h_tie[q,k][α]`. Quadrilateral schemes leave the off-component
columns zero (``\\gamma_1`` is built from ``\\gamma_1`` tying values only); triangular ones do not, since
the hypotenuse condition couples the two components (Lee & Bathe 2004).

Every scheme is declared the same way: a `tying_conditions(scheme)` method returning
its tying conditions and the assumed-strain space they are tied against, which the shared
`TiedShear{N}(ip_shape, qr, scheme)` constructor feeds to [`tying_weights`](@ref).

Static fields (`N_tie`, `dN_tie`, `dNgeo_tie`, `h_tie`) are precomputed once at construction.
`A_tie` and `γ₀_tie` are updated each [`reinit!`](@ref) call; the nodal frames are not stored
here but read from the `ShellCellValues` that owns this object.
"""
struct TiedShear{N,M,T<:AbstractFloat} <: AbstractShearTreatment
    N_tie     :: Matrix{T}          # shape functions          at the tying points  [n_shape × M]
    dN_tie    :: Matrix{T}          # ∂N_I/∂ξ_{α_k} of the tied component (ip_shape) [n_shape × M]
    dNgeo_tie :: Matrix{T}          # ∂N_i/∂ξ_{α_k} of the tied component (ip_geo)   [n_geo × M]
    h_tie     :: Matrix{Vec{2,T}}   # interpolation weights (γ₁, γ₂) [n_qp × M]
    ξ_tie     :: Vector{Vec{2,T}}   # local coordinates of the tying points
    α_tie     :: Vector{Int}        # tied covariant component (1 or 2) of each entry
    A_tie     :: Vector{Vec{3,T}}   # reference tangent A_{α_k} at the tying points
    γ₀_tie    :: Vector{T}          # reference shear A_{α_k}·d₀(ξ_k), d₀ = Σ N_I G₃_I NOT normalized
end
function TiedShear{N}(ip_shape::Interpolation, ip_geo::Interpolation, ξ_tie::Vector{Vec{2,T}}, α_tie::Vector{Int},
                      h_tie::Matrix{Vec{2,T}}) where {N,T}
    n_shape = getnbasefunctions(ip_shape)
    # `N_tie` is indexed alongside the per-node frames `scv.G₃_elem`/`T₁_elem`/`T₂_elem`, which are
    # sized to `ip_shape`, so the tying scheme and the shape interpolation must have the same node count.
    n_shape == N || throw(ArgumentError(
        "TiedShear{$N} tying needs an $N-node shape interpolation, got $ip_shape with $n_shape base functions"))
    M = length(ξ_tie)
    # shape values and the derivative along the tied direction at each tying point; `ip_shape`
    # for the displacement/director, `ip_geo` for the reference tangent (coordinates)
    N_tie     = [Ferrite.reference_shape_value(ip_shape, ξ_tie[k], I) for I in 1:n_shape, k in 1:M]
    dN_tie    = [Ferrite.reference_shape_gradient(ip_shape, ξ_tie[k], I)[α_tie[k]] for I in 1:n_shape, k in 1:M]
    dNgeo_tie = [Ferrite.reference_shape_gradient(ip_geo, ξ_tie[k], i)[α_tie[k]] for i in 1:getnbasefunctions(ip_geo), k in 1:M]
    TiedShear{N,M,T}(N_tie, dN_tie, dNgeo_tie, h_tie, ξ_tie, α_tie, zeros(Vec{3,T}, M), zeros(T, M))
end

# Every scheme is declared by a `tying_conditions(scheme)` method returning its tying
# conditions and the assumed-strain space they are tied against
function TiedShear{N}(ip_shape::Interpolation, qr::QuadratureRule, scheme; ip_geo::Interpolation = ip_shape) where {N}
    conds, basis = tying_conditions(scheme)
    ξ_tie, α_tie, h_tie = tying_weights(qr, conds, basis)
    TiedShear{N}(ip_shape, ip_geo, ξ_tie, α_tie, h_tie)
end

# safe copy for multi-threaded assembly
Base.copy(m::TiedShear{N,M,T}) where {N,M,T} = TiedShear{N,M,T}(ntuple(i -> copy(getfield(m, i)), fieldcount(TiedShear{N,M,T}))...)

"""
    FullShear()

No shear treatment (the default): ``\\gamma_\\alpha = a_\\alpha \\cdot d`` is evaluated directly at the
element's quadrature points. Locks for thin shells.
"""
struct FullShear <: AbstractShearTreatment end
Base.copy(m::FullShear) = m

# Shear data of an element from the `shear` keyword of `ShellCellValues`: `nothing`, a scheme
# called as `scheme(ip_shape, qr; ip_geo)`, or a quadrature rule, short for `ReducedShear(rule)`.
shear_treatment(::Nothing, ip_shape, qr, ip_geo) = FullShear()
shear_treatment(scheme, ip_shape, qr, ip_geo) = scheme(ip_shape, qr; ip_geo)
shear_treatment(rule::QuadratureRule, ip_shape, qr, ip_geo) = ReducedShear(rule)(ip_shape, qr; ip_geo)

import Ferrite: reinit!

"""
    reinit!(shear, x, G₃_nodes)

Update the reference geometry at the tying points for a cell with coordinates `x` (sized to
`ip_geo`) and nodal normals `G₃_nodes` (sized to `ip_shape`): the covariant tangent
`A_tie[k]` and the reference shear `γ₀_tie[k] = A_tie[k]·d₀(ξ_k)`.

``d_0 = \\sum_I N_I(\\xi_k) G_{3,I}`` is left un-normalized: exactly the director `shear_tying_state`
builds at ``u = 0``, so the tying strains vanish in the reference configuration. Normalizing it
would leave ``\\gamma_\\alpha(0) = (A_\\alpha\\cdot d_0)(1 - 1/\\Vert d_0\\Vert)`` on any curved element
driven with `NodeFrames`. Same rule as the QP-direct (`FullShear`) reference shear `scv.γ₀`.
"""
reinit!

reinit!(::FullShear, args...) = nothing
function reinit!(shear::TiedShear{N,M,T}, x::AbstractVector{<:Vec{3}}, G₃_nodes::AbstractVector{<:Vec{3}}) where {N,M,T}
    @inbounds for k in 1:M
        A = zero(Vec{3,T}); d₀ = zero(Vec{3,T})
        for i in axes(shear.dNgeo_tie, 1); A  += x[i] * shear.dNgeo_tie[i,k]; end
        for I in 1:N;                     d₀ += shear.N_tie[I,k] * G₃_nodes[I]; end
        shear.A_tie[k] = A
        shear.γ₀_tie[k] = dot(A, d₀)
    end
    return shear
end


# Deformed tangent and director (a_k, d_k) at every tying point, from the element
# vector (displacement dofs at `ru`) and the nodal directors `dirs`; nothing with FullShear.
shear_tying_state(::FullShear, u_e, ru, dirs) = nothing
function shear_tying_state(shear::TiedShear{N,M}, u_e::AbstractVector{T}, ru, dirs) where {N,M,T} # do not put T in type params of TiedShear, breaks autodiff
    ntuple(Val(M)) do k
        Δa = zero(Vec{3,T}); d_k = zero(Vec{3,T})
        @inbounds for I in 1:N
            Δa  += Vec{3}(@view u_e[ru[3I-2:3I]]) * shear.dN_tie[I,k]
            d_k += shear.N_tie[I,k] * dirs[I]
        end
        (shear.A_tie[k] + Δa, d_k)
    end
end

# Tying strains γ_k = a_k·d_k − A_k·d₀_k of a tying state; each vanishes in the reference.
tying_strains(::FullShear, ::Nothing) = nothing
tying_strains(shear::TiedShear{N,M}, tie) where {N,M} = ntuple(k -> dot(tie[k][1],tie[k][2])-shear.γ₀_tie[k], Val(M))

"""
    tying_shear_strains(scv, u_e)

Compute the covariant shear strain ``\\gamma_k = a_{\\alpha_k} \\cdot d - A_{\\alpha_k}\\cdot d_0`` of every
tying entry `k` of `scv.shear` from the element vector `u_e` (dof layout `scv.ru`, `scv.rθ`),
with the nodal frames of `scv`. Returns an NTuple of length `M`, ForwardDiff-safe, vanishing in the
reference configuration; `nothing` with `FullShear`. The kernels build the same values from the
element's nodal directors (`element_tying_strains`).
"""
tying_shear_strains(scv, u_e) = element_tying_strains(scv, u_e, nodal_directors(scv, u_e))

# default shear strains
@inline shear_strains(a₁, a₂, d, ::Int, ::Nothing, ::FullShear) = Vec{2}((dot(a₁, d), dot(a₂, d)))

"""
    shear_strains(a₁, a₂, d, qp, γ_k, shear)

Return the covariant shear strain `γ::Vec{2}` at quadrature point `qp`.
With `TiedShear`: weighted sum of the tying-entry values from `tying_shear_strains`.
With `FullShear`: direct `dot(a₁, d)`, `dot(a₂, d)`, still to be measured from the reference
shear `scv.γ₀[qp]` (the tying strains already are).
"""
@inline function shear_strains(a₁, a₂, d, qp::Int, γ_k, shear::TiedShear{N,M,T}) where {N,M,T}
    γ = zero(Vec{2,eltype(γ_k)})
    @inbounds for k in 1:M
        γ += shear.h_tie[qp, k] * γ_k[k]
    end; γ
end

# Product w·f of a tied direction with a strain field value, and its coefficient on component α.
tied_product(w::Vec{2}, f::Vec{2}) = w ⋅ f
tied_product(w::SymmetricTensor{2,2}, f::SymmetricTensor{2,2}) = w ⊡ f
tied_coefficient(w::Vec{2}, α) = w[α]
tied_coefficient(w::SymmetricTensor{2,2}, α) = α == 2 ? 2w[1,2] : w.data[α]   # E₁₂ counts twice in w ⊡ E

"""
    tying_weights(qr, conds, basis)

Build the tying entries and interpolation weights of an assumed transverse-shear field
``\\tilde\\gamma(\\xi) = \\sum_j c_j P_j(\\xi)`` from its tying conditions (Lee & Bathe 2004, §3.2).

The same solve serves the membrane strains of [`TiedMembrane`](@ref), with
`SymmetricTensor{2,2}` fields and directions, `⊡` for the product and the components
``(E_{11}, E_{12}, E_{22})``.

* `basis[j](ξ) -> Vec{2}` — the ``j``-th assumed field, as covariant components ``(\\gamma_1,\\gamma_2)``.
* `conds[i] = (ξ, w)` — condition ``w \\cdot \\tilde\\gamma(\\xi) = w \\cdot \\gamma(\\xi)``, with `w` the tied
  direction: `Ê₁`/`Ê₂` on the ``\\xi_1``/``\\xi_2`` edges, `Ê_q` on the hypotenuse.

A condition needs the displacement-based ``\\gamma_\\alpha(\\xi)`` for every component with
``w_\\alpha \\neq 0``; the union of those ``(\\xi,\\alpha)`` pairs forms the tying entries ``k = 1\\ldots M``.
With `C[i,j] = w_i ⋅ P_j(ξ_i)` and `W[i,k] = w_i[α_k]` (entry `k` located at `ξ_i`, else 0), the
coefficients are ``c = C^{-1} W \\gamma^\\text{tie}``, hence the weights
``h[q,k] = \\sum_j P_j(\\xi_q) (C^{-1}W)_{jk}``, returned as a `Matrix` of the basis' value type (`n_qp × M`)
together with `ξ_tie` and `α_tie`.
"""
function tying_weights(qr::QuadratureRule, conds, basis; atol = 1e-12)
    T = eltype(qr.weights)
    V = typeof(basis[1](qr.points[1]))
    length(conds) == length(basis) ||
        throw(ArgumentError("$(length(conds)) tying conditions for $(length(basis)) basis fields"))
    ξ_tie = Vec{2,T}[]; α_tie = Int[]
    for (ξ, w) in conds, α in 1:length(zero(V).data)
        abs(tied_coefficient(w, α)) ≤ atol && continue
        any(k -> α_tie[k] == α && norm(ξ_tie[k] - ξ) ≤ atol, eachindex(ξ_tie)) && continue
        push!(ξ_tie, ξ); push!(α_tie, α)
    end
    M = length(ξ_tie); n_b = length(basis)
    C = zeros(T, n_b, n_b); W = zeros(T, n_b, M)
    for (i, (ξ, w)) in enumerate(conds)
        for j in 1:n_b
            C[i,j] = tied_product(w, basis[j](ξ))
        end
        for k in 1:M
            norm(ξ_tie[k] - ξ) ≤ atol && (W[i,k] = tied_coefficient(w, α_tie[k]))
        end
    end
    A = C \ W
    n_qp = length(qr.weights)
    h = fill(zero(V), n_qp, M)
    for q in 1:n_qp, j in 1:n_b
        P = basis[j](qr.points[q])
        for k in 1:M
            h[q,k] += P * A[j,k]
        end
    end
    return ξ_tie, α_tie, h
end

# Tied directions used by the schemes below: the two natural directions, and — on triangles —
# the hypotenuse of the right-angled reference triangle, γ_q = (γ₂ - γ₁)/√2 (Lee & Bathe Eq. 19).
const Ê₁  = Vec{2}((1.0, 0.0))
const Ê₂  = Vec{2}((0.0, 1.0))
const Ê_q = Vec{2}((-1.0, 1.0)) / sqrt(2)

# Tied membrane components E₁₁, E₂₂ and E₁₂ (Ê₁₂ ⊡ E = E₁₂)
const Ê₁₁ = SymmetricTensor{2,2}((1.0, 0.0, 0.0))
const Ê₂₂ = SymmetricTensor{2,2}((0.0, 0.0, 1.0))
const Ê₁₂ = SymmetricTensor{2,2}((0.0, 0.5, 0.0))

# MITC3
include("mitc/mitc3.jl")
export MITC3

# MITC4
include("mitc/mitc4.jl")
export MITC4

# MITC6
include("mitc/mitc6.jl")
export MITC6, MITC6a

# MITC9
include("mitc/mitc9.jl")
export MITC9

# Selective reduced integration
include("reduced_shear.jl")

# Names used before the shear treatment was generalised beyond MITC
Base.@deprecate_binding AbstractMITC AbstractShearTreatment
Base.@deprecate_binding NoMITC FullShear
Base.@deprecate_binding MITC TiedShear
