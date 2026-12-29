# Reissner-Mindlin bending and transverse shear, and the RM element kernel

# Per-QP strain energy density for the RM element, κ_s = 5/6 shear correction.
@inline function rm_qp_energy(mat::LinearElastic, c_ms, κ, γ, A_metric, A₁, A₂, G₃)
    N, _, D, Cs = shell_stress_and_stiffness(mat, c_ms, A_metric)
    return 0.5*(N ⊡ membrane_strain(c_ms, A_metric)) + 0.5*(κ ⊡ D ⊡ κ) + 0.5*(γ ⋅ Cs ⋅ γ)
end

# Hyperelastic through-thickness quadrature of W(C(ξ₃)) by `mat.qr`.
@inline function rm_qp_energy(mat::Hyperelastic, c_ms::SymmetricTensor{2,2,T},
                              κ, γ, A_metric, A₁, A₂, G₃) where T
    det_A, Jinv = reference_frame(A_metric, A₁, A₂, G₃)
    W = zero(T)
    for (ξ3, w3) in quad_points(mat)
        c_ξ = c_ms + 2*ξ3*κ
        W  += W_phys(mat, c_ξ, γ, det_A, Jinv) * w3
    end
    return W
end

"""
    energy_RM(u_flat, scv::ShellCellValues, mat)

Total Reissner–Mindlin strain energy (membrane + bending + transverse shear) per element.
`u_flat = u[celldofs(cell)]`, with the displacement and rotation dofs at `scv.ru` and `scv.rθ`.
Material dispatch happens at the per-QP level via `rm_qp_energy`.
"""
function energy_RM(u_flat, scv::ShellCellValues, mat)
    T    = eltype(u_flat)
    dirs = nodal_directors(scv, u_flat)
    γ_k  = element_tying_strains(scv, u_flat, dirs)
    mtie = membrane_tying_state(scv, u_flat)
    W = zero(T)
    for qp in 1:getnquadpoints(scv)
        a₁, a₂, _, _, _, κ, γ = rm_kinematics(scv, qp, u_flat, dirs, γ_k)
        W += rm_qp_energy(mat, membrane_metric(scv, qp, a₁, a₂, mtie), κ, γ, scv.A_metric[qp],
                          scv.A₁[qp], scv.A₂[qp], scv.G₃[qp]) * scv.detJdV[qp]
    end
    return W
end

"""
    residuals_RM_FD!(re, scv, u_e, mat)

Reissner–Mindlin total residual (membrane + bending + shear) via ForwardDiff.gradient of `energy_RM`.
`u_e = u[celldofs(cell)]`, with the displacement and rotation dofs at `scv.ru` and `scv.rθ`.
"""
function residuals_RM_FD!(re, scv, u_e, mat)
    re .+= ForwardDiff.gradient(u -> energy_RM(u, scv, mat), u_e)
end

"""
    tangent_RM_FD!(ke, scv, u_e, mat)

Reissner–Mindlin total tangent (membrane + bending + shear) via ForwardDiff.hessian of `energy_RM`.
`u_e = u[celldofs(cell)]`, with the displacement and rotation dofs at `scv.ru` and `scv.rθ`.
"""
function tangent_RM_FD!(ke, scv, u_e, mat)
    ke .+= ForwardDiff.hessian(u -> energy_RM(u, scv, mat), u_e)
end

# Positions in u_e of node I's five dofs (u₁,u₂,u₃,φ₁,φ₂).
@inline node_dofs(ru, rθ, I) = (ru[3I-2], ru[3I-1], ru[3I], rθ[2I-1], rθ[2I])

# Shear-strain operators at qp: for every node J, the sensitivities ∂γ_α/∂(u_J, φ_J) as
# 5-tuples (u₁,u₂,u₃,φ₁,φ₂), one per component α; `node_dofs` gives their positions in u_e.
#
# With `FullShear`, γ_α = a_α·d at the quadrature point, so ∂γ_α/∂u_J = ∂_αN_J d and
# ∂γ_α/∂φ_J = N_J a_α·∂d_J/∂φ. With `TiedShear`, γ_α is the tying interpolation Σ_k h^α_k a_{α_k}·d at
# the tying points, and the same derivatives are taken there and interpolated. The nodal
# frames of the shear treatment are those of `scv`, so both share the nodal Rodrigues data `rot`.
@inline function shear_operators(scv, qp, kin, rot, ::Nothing)
    a₁, a₂, d = kin
    ntuple(Val(length(rot))) do J
        ∂NJ1, ∂NJ2 = scv.dNdξ[J, qp]; NJ = scv.N[J, qp]
        dd1 = rot[J].dd₁; dd2 = rot[J].dd₂
        u1 = ∂NJ1*d; u2 = ∂NJ2*d
        ((u1[1], u1[2], u1[3], NJ*dot(a₁, dd1), NJ*dot(a₁, dd2)),
         (u2[1], u2[2], u2[3], NJ*dot(a₂, dd1), NJ*dot(a₂, dd2)))
    end
end
@inline function shear_operators(scv, qp, kin, rot, tie::Tuple)
    shear = scv.shear
    T = eltype(kin[1])
    ntuple(Val(length(rot))) do J
        dd1 = rot[J].dd₁; dd2 = rot[J].dd₂
        b1u = zero(Vec{3,T}); b2u = zero(Vec{3,T})
        b1φ1 = zero(T); b1φ2 = zero(T); b2φ1 = zero(T); b2φ2 = zero(T)
        @inbounds for k in eachindex(tie)
            h = shear.h_tie[qp,k]
            iszero(h) && continue     # off-component entry of a quad scheme
            h1, h2 = h
            at, dt = tie[k]
            Bu  = shear.dN_tie[J,k] * dt
            Bφ1 = shear.N_tie[J,k] * dot(at, dd1)
            Bφ2 = shear.N_tie[J,k] * dot(at, dd2)
            b1u += h1 * Bu;  b1φ1 += h1 * Bφ1;  b1φ2 += h1 * Bφ2
            b2u += h2 * Bu;  b2φ1 += h2 * Bφ1;  b2φ2 += h2 * Bφ2
        end
        ((b1u[1], b1u[2], b1u[3], b1φ1, b1φ2), (b2u[1], b2u[2], b2u[3], b2φ1, b2φ2))
    end
end

# Coefficients g::Vec{2} with ∂²γ_α/∂u_I∂φ_{J,l} = g_α ∂d_J/∂φ_l.
@inline shear_coupling(scv, qp, ::Nothing, I, J) = scv.dNdξ[I, qp] * scv.N[J, qp]
@inline function shear_coupling(scv, qp, tie::Tuple, I, J)
    shear = scv.shear
    g = zero(Vec{2,Float64})
    @inbounds for k in eachindex(tie)
        g += shear.h_tie[qp,k] * (shear.dN_tie[I,k] * shear.N_tie[J,k])
    end
    g
end

# Vectors (W₁, W₂) with ∂²γ_α/∂φ_{I,k}∂φ_{I,l} = W_α·∂²d_I/∂φ_k∂φ_l.
@inline shear_director_weight(scv, qp, kin, ::Nothing, I) = (NI = scv.N[I, qp]; (NI*kin[1], NI*kin[2]))
@inline function shear_director_weight(scv, qp, kin, tie::Tuple, I)
    shear = scv.shear
    T = eltype(kin[1])
    W₁ = zero(Vec{3,T}); W₂ = zero(Vec{3,T})
    @inbounds for k in eachindex(tie)
        w = shear.N_tie[I,k] * tie[k][1]
        h  = shear.h_tie[qp,k]
        W₁ += h[1] * w
        W₂ += h[2] * w
    end
    W₁, W₂
end

"""
    bending_residuals_RM!(re, scv, u_e, mat)

RM bending + transverse shear residual, explicit index-notation form.

Displacement DOFs: ``r_I^u = (\\partial_1 N_I P^1 + \\partial_2 N_I P^2) \\, d\\Omega``
where ``P^\\alpha = M^{\\alpha\\beta} d_{,\\beta}``, ``M = D : \\kappa`` (bending moment).

Rotation DOFs: ``r_{I,k}^\\varphi = F_I \\cdot (\\partial d_I/\\partial \\varphi_k) \\, d\\Omega``
where ``F_I = \\partial_1 N_I S^1 + \\partial_2 N_I S^2``, ``S^\\alpha = M^{\\alpha\\beta} a_\\beta``.

Transverse shear adds ``Q^\\alpha \\, \\partial\\gamma_\\alpha/\\partial u`` to every DOF, with
``Q^\\alpha = \\kappa_s G t A^{\\alpha\\beta} \\gamma_\\beta``. With `FullShear`,
``\\partial\\gamma_\\alpha/\\partial u_I = \\partial_\\alpha N_I d`` and
``\\partial\\gamma_\\alpha/\\partial\\varphi_{I,k} = N_I a_\\alpha \\cdot \\partial d_I/\\partial\\varphi_k``; with `TiedShear` they are
taken through the tying interpolation (see [`bending_tangent_RM!`](@ref)), so the residual is
the exact gradient of `energy_RM`.
"""
bending_residuals_RM!(re, scv::ShellCellValues, u_e, mat) = rm_element!(nothing, re, scv, u_e, mat, Val(:bending))

function bending_residual_qp!(re, scv, qp, kin, sec, rot, tie)
    a₁, a₂, _, d₁, d₂ = kin
    M, Q = sec.M, sec.Q
    P¹  = M[1,1]*d₁ + M[1,2]*d₂
    P²  = M[2,1]*d₁ + M[2,2]*d₂
    S¹  = M[1,1]*a₁ + M[1,2]*a₂
    S²  = M[2,1]*a₁ + M[2,2]*a₂
    dΩ  = scv.detJdV[qp]
    Bγ  = shear_operators(scv, qp, kin, rot, tie)
    ru, rθ = scv.ru, scv.rθ
    for I in eachindex(rot)
        ∂NI1, ∂NI2 = scv.dNdξ[I, qp]
        @views re[ru[3I-2:3I]] .+= (∂NI1*P¹ + ∂NI2*P²) * dΩ
        F_I = ∂NI1*S¹ + ∂NI2*S²
        re[rθ[2I-1]] += dot(F_I, rot[I].dd₁) * dΩ
        re[rθ[2I]  ] += dot(F_I, rot[I].dd₂) * dΩ
        b1, b2 = Bγ[I]
        dI = node_dofs(ru, rθ, I)
        for p in 1:5
            re[dI[p]] += (Q[1]*b1[p] + Q[2]*b2[p]) * dΩ
        end
    end
end

"""
    bending_tangent_RM!(ke, scv, u_e, mat)

RM bending and transverse shear tangent, explicit index-notation form.

Bending, per (I,J) pair:

- **uu** (3×3): ``\\partial_\\alpha N_I \\partial_\\gamma N_J (D^{\\alpha\\beta\\gamma\\delta} d_{,\\beta} \\otimes d_{,\\delta})`` — stiffness block with ``d_1, d_2``.
- **uφ** (3×2): ``\\partial_\\alpha N_I \\delta M^{\\alpha\\beta} d_{,\\beta} + g_{IJ} \\mathrm{dd}_{Jl}``, ``g_{IJ} = \\partial_\\alpha N_I M^{\\alpha\\beta} \\partial_\\beta N_J``; **φu** is its transpose.
- **φφ** (2×2): material part ``\\partial F_I/\\partial\\varphi_{l,J} \\cdot \\mathrm{dd}_{Ik}`` + geometric part ``F_I \\cdot \\partial^2 d_I/\\partial\\varphi_k\\partial\\varphi_l`` (J=I only).

Transverse shear: material part ``C_s^{\\alpha\\beta} B^\\gamma_\\alpha(I) \\otimes B^\\gamma_\\beta(J)`` over all five DOFs of
each node, with ``B^\\gamma_\\alpha = \\partial\\gamma_\\alpha/\\partial(u, \\varphi)``, plus the geometric part
``Q^\\alpha \\partial^2\\gamma_\\alpha``. With `TiedShear` the shear sensitivities are obtained by differentiating
through the tying interpolation:

```math
\\frac{\\partial\\gamma_\\alpha(q)}{\\partial u_J}
  = \\sum_k h^\\alpha_{qk} \\frac{\\partial N_J}{\\partial\\xi_\\alpha}(\\xi_k)\\cdot d(\\xi_k)
```
```math
\\frac{\\partial\\gamma_\\alpha(q)}{\\partial\\varphi_{J,l}}
  = \\sum_k h^\\alpha_{qk}\\, N_J(\\xi_k)\\left(a_\\alpha(\\xi_k)\\cdot\\frac{\\partial d_J}{\\partial\\varphi_l}\\right)
```

which keeps the tangent consistent with [`bending_residuals_RM!`](@ref), so Newton converges
quadratically. With `FullShear` the tying point is the quadrature point itself (``h = 1``).
"""
bending_tangent_RM!(ke, scv::ShellCellValues, u_e, mat) = rm_element!(ke, nothing, scv, u_e, mat, Val(:bending))

function bending_tangent_qp!(ke, scv, qp, kin, sec, rot, tie)
    a₁, a₂, _, d₁, d₂ = kin
    M, Q, D, Cs = sec.M, sec.Q, sec.Cᴹᴹ, sec.Cᵞᵞ
    S¹  = M[1,1]*a₁ + M[1,2]*a₂
    S²  = M[2,1]*a₁ + M[2,2]*a₂
    L₁₁, L₁₂, L₂₂ = stiffness_block(D, d₁, d₂)
    dΩ  = scv.detJdV[qp]
    Bγ  = shear_operators(scv, qp, kin, rot, tie)
    ru, rθ = scv.ru, scv.rθ
    for I in eachindex(rot)
        dNI = scv.dNdξ[I, qp]; ∂NI1, ∂NI2 = dNI
        F_I = ∂NI1*S¹ + ∂NI2*S²                  # bending traction at I
        dd_I1, dd_I2 = rot[I].dd₁, rot[I].dd₂
        b1I, b2I = Bγ[I]
        dI = node_dofs(ru, rθ, I)
        for J in eachindex(rot)
            dNJ = scv.dNdξ[J, qp]; ∂NJ1, ∂NJ2 = dNJ
            # uu bending: stiffness block with d₁,d₂
            K_uu = ∂NI1*∂NJ1*L₁₁ + ∂NI1*∂NJ2*L₁₂ + ∂NI2*∂NJ1*transpose(L₁₂) + ∂NI2*∂NJ2*L₂₂
            @views ke[ru[3I-2:3I], ru[3J-2:3J]] .+= K_uu * dΩ
            # shear material: 5×5 outer product over all DOFs of (I,J)
            b1J, b2J = Bγ[J]
            dJ = node_dofs(ru, rθ, J)
            for p in 1:5, q in 1:5
                cbq = b1I[p]*(Cs[1,1]*b1J[q] + Cs[1,2]*b2J[q]) +
                      b2I[p]*(Cs[2,1]*b1J[q] + Cs[2,2]*b2J[q])
                ke[dI[p], dJ[q]] += cbq * dΩ
            end
            # uφ/φu: bending material + bending and shear geometric; φφ: bending material
            g_IJ = dNI ⋅ M ⋅ dNJ + Q ⋅ shear_coupling(scv, qp, tie, I, J)
            for (l, dd_Jl) in ((1, rot[J].dd₁), (2, rot[J].dd₂))
                δκ = symmetric(dNJ ⊗ Vec{2}((dot(a₁, dd_Jl), dot(a₂, dd_Jl))))
                δM = D ⊡ δκ
                col = rθ[2J-2+l]
                Kuφ = ∂NI1*(δM[1,1]*d₁+δM[1,2]*d₂) + ∂NI2*(δM[2,1]*d₁+δM[2,2]*d₂) + g_IJ*dd_Jl
                @views ke[ru[3I-2:3I], col] .+= Kuφ * dΩ
                @views ke[col, ru[3I-2:3I]] .+= Kuφ * dΩ
                δF_I = ∂NI1*(δM[1,1]*a₁ + δM[1,2]*a₂) + ∂NI2*(δM[2,1]*a₁ + δM[2,2]*a₂)
                ke[rθ[2I-1], col] += dot(δF_I, dd_I1) * dΩ
                ke[rθ[2I],   col] += dot(δF_I, dd_I2) * dΩ
            end
        end
        # φφ geometric (J = I): (F_I + Q^α W_α)·∂²d_I/∂φ_k∂φ_l
        d2_11, d2_12, d2_22 = rot[I].d²₁₁, rot[I].d²₁₂, rot[I].d²₂₂
        W₁, W₂ = shear_director_weight(scv, qp, kin, tie, I)
        V_I = F_I + Q[1]*W₁ + Q[2]*W₂
        ke[rθ[2I-1], rθ[2I-1]] += dot(V_I, d2_11) * dΩ
        ke[rθ[2I-1], rθ[2I]  ] += dot(V_I, d2_12) * dΩ
        ke[rθ[2I],   rθ[2I-1]] += dot(V_I, d2_12) * dΩ
        ke[rθ[2I],   rθ[2I]  ] += dot(V_I, d2_22) * dΩ
    end
end

"""
    residuals_RM!(re, scv, u_e, mat)

Complete RM element residual (membrane + bending + transverse shear): the sum of
[`membrane_residuals!`](@ref) and [`bending_residuals_RM!`](@ref) in a single quadrature
loop that evaluates the material once per point.
"""
residuals_RM!(re, scv::ShellCellValues, u_e, mat) = rm_element!(nothing, re, scv, u_e, mat, Val(:all))

"""
    tangent_RM!(ke, scv, u_e, mat)

Complete RM element tangent: the sum of [`membrane_tangent!`](@ref) and
[`bending_tangent_RM!`](@ref) in a single quadrature loop that evaluates the material once
per point.
"""
tangent_RM!(ke, scv::ShellCellValues, u_e, mat) = rm_element!(ke, nothing, scv, u_e, mat, Val(:all))

"""
    residuals_and_tangent_RM!(ke, re, scv, u_e, mat)

[`residuals_RM!`](@ref) and [`tangent_RM!`](@ref) together, sharing the kinematics and the
material evaluation at each quadrature point — the per-element call of a Newton iteration.
Prefer it over the split membrane/bending kernels unless the two parts need different
treatment (e.g. a membrane-only problem or different quadrature rules).
"""
residuals_and_tangent_RM!(ke, re, scv::ShellCellValues, u_e, mat) = rm_element!(ke, re, scv, u_e, mat, Val(:all))

# Variations of E along the three displacement components of node I, direct or tied.
@inline function membrane_variations(scv, qp, δ, a₁, a₂, I, ::Nothing)
    e₁, e₂, e₃ = basevec(Vec{3,eltype(a₁)})
    δ(a₁, a₂, e₁), δ(a₁, a₂, e₂), δ(a₁, a₂, e₃)
end
@inline function membrane_variations(scv, qp, δ, a₁, a₂, I, mtie::Tuple)
    b₁₁, b₁₂, b₂₂ = membrane_operator(scv, qp, mtie, I)
    ntuple(i -> SymmetricTensor{2,2}((b₁₁[i], b₁₂[i], b₂₂[i])), Val(3))
end

# First variations of (E, κ) w.r.t. the five dofs (u₁,u₂,u₃,φ₁,φ₂) of node I at qp, as
# 5-tuples of SymmetricTensor{2,2}: δE = sym(a_α·δa_β), δκ = sym(d_,α·δa_β + a_α·δd_,β).
@inline function strain_variations(scv, qp, kin, rot_I, I, mtie)
    a₁, a₂, _, d₁, d₂ = kin
    ∂N1, ∂N2 = scv.dNdξ[I, qp]
    δ(p₁, p₂, v) = SymmetricTensor{2,2}((∂N1*(p₁⋅v), (∂N1*(p₂⋅v) + ∂N2*(p₁⋅v))/2, ∂N2*(p₂⋅v)))
    e₁, e₂, e₃ = basevec(Vec{3,eltype(a₁)})
    z = zero(δ(a₁, a₂, e₁))
    E₁, E₂, E₃ = membrane_variations(scv, qp, δ, a₁, a₂, I, mtie)
    (E₁, E₂, E₃, z, z),
    (δ(d₁, d₂, e₁), δ(d₁, d₂, e₂), δ(d₁, d₂, e₃), δ(a₁, a₂, rot_I.dd₁), δ(a₁, a₂, rot_I.dd₂))
end

# Membrane–bending–shear coupling blocks of the section tangent (Cᴺᴹ, Cᴺᵞ, Cᴹᵞ), nonzero for a
# material integrated through the thickness (`is_coupled`). The blocks Cᴺᴺ, Cᴹᴹ, Cᵞᵞ and every
# geometric term are already in the membrane and bending tangents.
function coupling_tangent_qp!(ke, scv, qp, kin, sec, rot, tie, mtie)
    Bγ  = shear_operators(scv, qp, kin, rot, tie)
    var = ntuple(I -> strain_variations(scv, qp, kin, rot[I], I, mtie), Val(length(rot)))
    dΩ  = scv.detJdV[qp]
    for I in eachindex(rot), J in eachindex(rot)
        (Eᴵ, Kᴵ), Γᴵ = var[I], Bγ[I]
        (Eᴶ, Kᴶ), Γᴶ = var[J], Bγ[J]
        dI = node_dofs(scv.ru, scv.rθ, I); dJ = node_dofs(scv.ru, scv.rθ, J)
        for p in 1:5, q in 1:5
            k = Eᴵ[p] ⊡ sec.Cᴺᴹ ⊡ Kᴶ[q] + Kᴵ[p] ⊡ sec.Cᴺᴹ ⊡ Eᴶ[q]
            for r in 1:2
                k += (Eᴵ[p] ⊡ sec.Cᴺᵞ[r] + Kᴵ[p] ⊡ sec.Cᴹᵞ[r]) * Γᴶ[r][q] +
                     Γᴵ[r][p] * (sec.Cᴺᵞ[r] ⊡ Eᴶ[q] + sec.Cᴹᵞ[r] ⊡ Kᴶ[q])
            end
            ke[dI[p], dJ[q]] += k * dΩ
        end
    end
end

# Material response for the requested parts: membrane resultants (N, C) and section response.
# Membrane-only uses the midsurface N = t ∂W/∂E, shared with Kirchhoff–Love. The full element
# uses the section's N. The bending part alone carries the remainder N_section − N_midsurface,
# so that membrane + bending equals the full element for every material.
@inline qp_material(mat, ::Val{:membrane}, c_ms, kin, A...) = (membrane_stress_and_tangent(mat, c_ms, A...)..., nothing)
@inline function qp_material(mat, ::Val{:all}, c_ms, kin, A...)
    sec = section_response(mat, c_ms, kin[6], kin[7], A...)
    sec.N, sec.Cᴺᴺ, sec
end
@inline function qp_material(mat, ::Val{:bending}, c_ms, kin, A...)
    sec = section_response(mat, c_ms, kin[6], kin[7], A...)
    is_coupled(mat) || return nothing, nothing, sec
    N, C = membrane_stress_and_tangent(mat, c_ms, A...)
    sec.N - N, sec.Cᴺᴺ - C, sec
end

# Element kernel shared by all explicit entry points
function rm_element!(ke, re, scv::ShellCellValues, u_e::AbstractVector, mat, parts::Val{P}) where P
    bend = P !== :membrane
    rot  = bend ? nodal_rotations(scv, u_e) : nothing
    dirs = bend ? map(r -> r.d, rot) : nothing
    tie  = bend ? shear_tying_state(scv.shear, u_e, scv.ru, dirs) : nothing
    γ_k  = bend ? tying_strains(scv.shear, tie) : nothing
    mtie = membrane_tying_state(scv, u_e)
    for qp in 1:getnquadpoints(scv)
        kin = bend ? rm_kinematics(scv, qp, u_e, dirs, γ_k) : covariant_basis(scv, qp, u_e)
        a₁, a₂ = kin
        N, C, sec = qp_material(mat, parts, membrane_metric(scv, qp, a₁, a₂, mtie), kin, scv.A_metric[qp], scv.A₁[qp], scv.A₂[qp], scv.G₃[qp])
        if re !== nothing
            N !== nothing && membrane_residual_qp!(re, scv, qp, a₁, a₂, N, mtie)
            bend && bending_residual_qp!(re, scv, qp, kin, sec, rot, tie)
        end
        if ke !== nothing
            N !== nothing && membrane_tangent_qp!(ke, scv, qp, a₁, a₂, N, C, mtie)
            bend && bending_tangent_qp!(ke, scv, qp, kin, sec, rot, tie)
            bend && is_coupled(mat) && coupling_tangent_qp!(ke, scv, qp, kin, sec, rot, tie, mtie)
        end
    end
end
