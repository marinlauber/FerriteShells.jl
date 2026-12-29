# Membrane (in-plane) strain treatment, the counterpart of shear.jl for E_αβ

"""
    AbstractMembraneTreatment

How the covariant membrane strains reach the quadrature points of a [`ShellCellValues`](@ref):
[`FullMembrane`](@ref) evaluates them there, [`TiedMembrane`](@ref) interpolates them from tying
points. Select one with the `membrane` keyword of `ShellCellValues`.
"""
abstract type AbstractMembraneTreatment end

"""
    FullMembrane()

No membrane treatment (the default): ``E_{\\alpha\\beta}`` is evaluated directly at the element's
quadrature points. Locks for thin curved shells in bending-dominated problems.
"""
struct FullMembrane <: AbstractMembraneTreatment end
Base.copy(m::FullMembrane) = m

"""
    TiedMembrane{N,M,T}

Assumed membrane strain data for the N-node shell element: the in-plane part of the MITC schemes
(Bucalem & Bathe 1993), which removes the membrane locking of curved elements. Built by
`ShellCellValues(...; membrane = MITC9)`.

As in [`TiedShear`](@ref), the `M` tying entries are component-tagged. Entry `k` samples the
Green–Lagrange component `α_tie[k]` (1, 2, 3 for ``E_{11}, E_{12}, E_{22}``) at `ξ_tie[k]`, and

``\\tilde E(\\xi_q) = \\sum_k h_{qk} E_k`` with `h_tie[q,k]::SymmetricTensor{2,2}`.

The kernels use the metric ``\\tilde c = A + 2\\tilde E`` in place of ``a_\\alpha \\cdot a_\\beta``, and vary
the interpolated strain, so residual and tangent stay the exact derivatives of the energy.

`A₁_tie`, `A₂_tie` (the reference tangents at the tying points) are updated by [`reinit!`](@ref);
everything else is fixed at construction. A scheme is declared by a
`membrane_tying_conditions(scheme)` method.
"""
struct TiedMembrane{N,M,T<:AbstractFloat} <: AbstractMembraneTreatment
    dN_tie    :: Matrix{Vec{2,T}}                    # ∇N_I at the tying points (ip_shape) [N × M]
    dNgeo_tie :: Matrix{Vec{2,T}}                    # ∇N_i at the tying points (ip_geo)   [n_geo × M]
    h_tie     :: Matrix{SymmetricTensor{2,2,T,3}}    # interpolation weights               [n_qp × M]
    dNdN      :: Array{SymmetricTensor{2,2,T,3},3}   # interpolated sym(∇N_I ⊗ ∇N_J)       [N × N × n_qp]
    ξ_tie     :: Vector{Vec{2,T}}                    # local coordinates of the tying points
    α_tie     :: Vector{Int}                         # tied component of each entry
    A₁_tie    :: Vector{Vec{3,T}}                    # reference tangents at the tying points
    A₂_tie    :: Vector{Vec{3,T}}
end

function TiedMembrane(ip_shape::Interpolation, qr::QuadratureRule, scheme; ip_geo::Interpolation = ip_shape)
    conds, basis = membrane_tying_conditions(scheme)
    ξ_tie, α_tie, h_tie = tying_weights(qr, conds, basis)
    T = eltype(qr.weights); M = length(ξ_tie); N = getnbasefunctions(ip_shape)
    dN_tie    = [Ferrite.reference_shape_gradient(ip_shape, ξ_tie[k], I) for I in 1:N, k in 1:M]
    dNgeo_tie = [Ferrite.reference_shape_gradient(ip_geo, ξ_tie[k], i) for i in 1:getnbasefunctions(ip_geo), k in 1:M]
    dNdN = [sum(h_tie[q,k] * symmetric(dN_tie[I,k] ⊗ dN_tie[J,k]).data[α_tie[k]] for k in 1:M)
            for I in 1:N, J in 1:N, q in axes(h_tie, 1)]
    TiedMembrane{N,M,T}(dN_tie, dNgeo_tie, h_tie, dNdN, ξ_tie, α_tie, zeros(Vec{3,T}, M), zeros(Vec{3,T}, M))
end

# Only the reference tangents are rewritten by `reinit!`; the rest is shared between copies.
Base.copy(m::TiedMembrane{N,M,T}) where {N,M,T} =
    TiedMembrane{N,M,T}(m.dN_tie, m.dNgeo_tie, m.h_tie, m.dNdN, m.ξ_tie, m.α_tie, copy(m.A₁_tie), copy(m.A₂_tie))

# Membrane data of an element from the `membrane` keyword of `ShellCellValues`.
membrane_treatment(::Nothing, ip_shape, qr, ip_geo) = FullMembrane()
membrane_treatment(scheme, ip_shape, qr, ip_geo) = TiedMembrane(ip_shape, qr, scheme; ip_geo)

membrane_tying_conditions(scheme) = throw(ArgumentError("no membrane tying is defined for $scheme; available: MITC9"))

reinit!(::FullMembrane, x) = nothing
function reinit!(m::TiedMembrane{N,M,T}, x::AbstractVector{<:Vec{3}}) where {N,M,T}
    @inbounds for k in 1:M
        A₁ = zero(Vec{3,T}); A₂ = zero(Vec{3,T})
        for i in axes(m.dNgeo_tie, 1)
            dN = m.dNgeo_tie[i,k]
            A₁ += x[i] * dN[1]; A₂ += x[i] * dN[2]
        end
        m.A₁_tie[k] = A₁; m.A₂_tie[k] = A₂
    end
    return m
end

# Deformed tangents (a₁, a₂) at every membrane tying point; nothing with FullMembrane.
membrane_tying_state(::FullMembrane, u_e, ru) = nothing
function membrane_tying_state(m::TiedMembrane{N,M}, u_e::AbstractVector{T}, ru) where {N,M,T}
    ntuple(Val(M)) do k
        Δa₁ = zero(Vec{3,T}); Δa₂ = zero(Vec{3,T})
        @inbounds for I in 1:N
            u_I = Vec{3}(@view u_e[ru[3I-2:3I]]); dN = m.dN_tie[I,k]
            Δa₁ += u_I * dN[1]; Δa₂ += u_I * dN[2]
        end
        (m.A₁_tie[k] + Δa₁, m.A₂_tie[k] + Δa₂)
    end
end
@inline membrane_tying_state(scv, u_e) = membrane_tying_state(scv.membrane, u_e, scv.ru)

# Metric the membrane strain and the material see at qp: a_α·a_β, or A + 2Ẽ when tied.
@inline membrane_metric(scv, qp, a₁, a₂, ::Nothing) = metric_tensor(a₁, a₂)
@inline function membrane_metric(scv, qp, a₁, a₂, mtie::Tuple)
    m = scv.membrane
    E = zero(SymmetricTensor{2,2,eltype(a₁)})
    @inbounds for k in eachindex(mtie)
        E_k = membrane_strain(mtie[k]..., metric_tensor(m.A₁_tie[k], m.A₂_tie[k]))
        E  += m.h_tie[qp,k] * E_k.data[m.α_tie[k]]
    end
    scv.A_metric[qp] + 2E
end

# Tied membrane operator of node I at qp: vectors (b₁₁, b₁₂, b₂₂) with δẼ_αβ = b_αβ·δu_I.
@inline function membrane_operator(scv, qp, mtie::Tuple, I)
    m = scv.membrane
    V = eltype(first(mtie))
    b₁₁ = zero(V); b₁₂ = zero(V); b₂₂ = zero(V)
    @inbounds for k in eachindex(mtie)
        h = m.h_tie[qp,k]
        iszero(h) && continue    # component tied elsewhere
        a₁, a₂ = mtie[k]; dN = m.dN_tie[I,k]; α = m.α_tie[k]
        v = α == 1 ? dN[1]*a₁ : α == 2 ? (dN[1]*a₂ + dN[2]*a₁)/2 : dN[2]*a₂
        b₁₁ += h[1,1]*v; b₁₂ += h[1,2]*v; b₂₂ += h[2,2]*v
    end
    b₁₁, b₁₂, b₂₂
end

# Membrane residual and tangent at a quadrature point with the tied strain (the untied
# methods are in membrane.jl).
@inline function membrane_residual_qp!(re, scv, qp, a₁, a₂, N, mtie::Tuple)
    dΩ = scv.detJdV[qp]; ru = scv.ru
    for I in 1:getnbasefunctions(scv.ip_shape)
        b₁₁, b₁₂, b₂₂ = membrane_operator(scv, qp, mtie, I)
        @views re[ru[3I-2:3I]] .+= (N[1,1]*b₁₁ + 2N[1,2]*b₁₂ + N[2,2]*b₂₂) * dΩ
    end
end
function membrane_tangent_qp!(ke, scv, qp, a₁, a₂, N, C, mtie::Tuple)
    dΩ = scv.detJdV[qp]; ru = scv.ru
    B  = ntuple(I -> membrane_operator(scv, qp, mtie, I), Val(getnbasefunctions(scv.ip_shape)))
    for I in eachindex(B)
        b₁₁, b₁₂, b₂₂ = B[I]
        # δN_αβ = C : δẼ, contracted with node I
        s₁₁ = C[1,1,1,1]*b₁₁ + 2C[1,2,1,1]*b₁₂ + C[2,2,1,1]*b₂₂
        s₁₂ = C[1,1,1,2]*b₁₁ + 2C[1,2,1,2]*b₁₂ + C[2,2,1,2]*b₂₂
        s₂₂ = C[1,1,2,2]*b₁₁ + 2C[1,2,2,2]*b₁₂ + C[2,2,2,2]*b₂₂
        for J in eachindex(B)
            c₁₁, c₁₂, c₂₂ = B[J]
            K_mat = s₁₁⊗c₁₁ + 2(s₁₂⊗c₁₂) + s₂₂⊗c₂₂
            K_geo = (N ⊡ scv.membrane.dNdN[I,J,qp]) * one(SymmetricTensor{2,3})
            @views ke[ru[3I-2:3I], ru[3J-2:3J]] .+= (K_mat + K_geo) * dΩ
        end
    end
end
