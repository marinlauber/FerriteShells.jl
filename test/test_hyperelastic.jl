
# Standard element coordinates (mapped from [-1,1]² to [0,1]²).
# The frame transformation in rm_qp_energy / bending_kl_qp_energy converts the
# covariant C tensor to physical Cartesian before calling W, so A_metric ≠ I
# is fully supported.
const X_Q4_SQ = X_Q4_UNIT
const X_Q9_SQ = X_Q9_UNIT

# Material definitions
const μ_HE = 80.0e3          # shear modulus [Pa]
const t_HE = 1.0e-3          # shell thickness [m]

# Neo-Hookean incompressible: W = μ/2*(I₁-3)
const mat_NH = Hyperelastic(C -> μ_HE/2 * (tr(C) - 3), t_HE)

# Mooney-Rivlin: W = c₁*(I₁-3) + c₂*(I₂-3),  I₂ = ½((trC)²-C⊡C)
const c₁_MR = 50.0e3
const c₂_MR = 30.0e3
const mat_MR = Hyperelastic(C -> c₁_MR*(tr(C)-3) + c₂_MR*((tr(C)^2 - C⊡C)/2 - 3), t_HE)

# Near-incompressible LinearElastic (E=3μ, ν→0.5)
const mat_LE_HE = LinearElastic(3*μ_HE, 0.4999, t_HE)

# Saint-Venant-Kirchhoff: compressible, so it needs the plane-stress condensation.
# W = λ/2 tr(E)² + μ E⊡E with E = (C-I)/2.  Plane-stress SVK ≡ LinearElastic(E,ν,t).
const E_SVK = 1.0e6
const ν_SVK = 0.3
const λ_SVK = E_SVK*ν_SVK/((1 + ν_SVK)*(1 - 2ν_SVK))
const μ_SVK = E_SVK/(2*(1 + ν_SVK))
W_SVK(C) = (Eg = (C - one(C))/2; λ_SVK/2 * tr(Eg)^2 + μ_SVK * (Eg ⊡ Eg))
const mat_SVK_ps  = Hyperelastic(W_SVK, t_HE; incompressible=false)
const mat_SVK_inc = Hyperelastic(W_SVK, t_HE)
const mat_LE_SVK  = LinearElastic(E_SVK, ν_SVK, t_HE)

function _cook_assemble_rm!(K, f, dh, scv, mat)
    n_el = ndofs_per_cell(dh)
    fill!(K.nzval, 0); fill!(f, 0)
    ke = zeros(n_el, n_el); re = zeros(n_el)
    asm = start_assemble(K, f)
    for cell in CellIterator(dh)
        fill!(ke, 0); fill!(re, 0)
        reinit!(scv, cell)
        sd  = celldofs(cell)
        u_e = zeros(n_el)
        membrane_residuals!(re, scv, u_e, mat)
        bending_residuals_RM!(re, scv, u_e, mat)
        membrane_tangent!(ke, scv, u_e, mat)
        bending_tangent_RM!(ke, scv, u_e, mat)
        assemble!(asm, sd, ke, re)
    end
end

function _cook_tip_y(grid, dh, u_sol)
    tip_id = 0; dist = Inf
    for (id, node) in enumerate(grid.nodes)
        d = norm(node.x - Vec{3}((48.0, 60.0, 0.0)))
        if d < dist; dist = d; tip_id = id; end
    end
    for cell in CellIterator(dh)
        for (I, gid) in enumerate(getnodes(cell))
            gid == tip_id && return u_sol[celldofs(cell)[3I-1]]
        end
    end
    error("tip node not found")
end

function _cook_rm_solve(mat, n_mesh)
    corners = [Vec{2}((0.,0.)), Vec{2}((48.,44.)), Vec{2}((48.,60.)), Vec{2}((0.,44.))]
    grid    = generate_grid(Quadrilateral, (n_mesh, n_mesh), corners) |> shell_grid
    addfacetset!(grid, "clamped",  x -> norm(x[1]) ≈ 0.0)
    addfacetset!(grid, "traction", x -> norm(x[1]) ≈ 48.0)
    ip  = Lagrange{RefQuadrilateral,1}()
    qr  = QuadratureRule{RefQuadrilateral}(2)
    fqr = FacetQuadratureRule{RefQuadrilateral}(2)
    scv = ShellCellValues(qr, ip, ip)
    dh  = DofHandler(grid)
    add!(dh, :u, ip^3); add!(dh, :θ, ip^2); close!(dh)
    K = allocate_matrix(dh); f = zeros(ndofs(dh))
    _cook_assemble_rm!(K, f, dh, scv, mat)
    assemble_traction!(f, dh, getfacetset(grid,"traction"), ip, fqr, Vec{3}((0., 1/16, 0.)))
    dbc = ConstraintHandler(dh)
    add!(dbc, Dirichlet(:u, getfacetset(grid,"clamped"), x -> zeros(3), [1,2,3]))
    add!(dbc, Dirichlet(:θ, getfacetset(grid,"clamped"), x -> zeros(2), [1,2]))
    close!(dbc); apply!(K, f, dbc)
    _cook_tip_y(grid, dh, K \ f)
end

@testset "Hyperelastic" begin

    scv = make_q4_scv()
    reinit!(scv, X_Q4_SQ)
    n = 20   # 4 nodes × 5 DOFs

    # zero energy and residual at reference
    @test FerriteShells.energy_RM(zeros(n), scv, mat_NH) == 0.0
    @test norm(rm_residual(scv, zeros(n), mat_NH)) < 1e-12

    # stress-free reference and correct stiffness ratios
    A  = scv.A_metric[1]
    A₁ = Vec{3}(Tuple(scv.A₁[1])); A₂ = Vec{3}(Tuple(scv.A₂[1])); G₃ = scv.G₃_elem[1]
    N, C = membrane_stress_and_tangent(mat_NH, A, A, A₁, A₂, G₃)
    @test norm(Array(N)) < 1e-10                               # stress-free reference
    @test C[1,1,1,1] > 0                                       # positive stiffness
    # Natural-frame tangent scales as A_up[α,β]²; frame-independent ratio = 4 for NH.
    @test isapprox(C[1,1,1,1] / C[1,2,1,2], 4.0, rtol=1e-6)  # C^{1111}/C^{1212} = 4μ/μ = 4

    # small-strain match with near-incompressible LinearElastic
    ε = 1e-5
    u_m = zeros(n)
    u_m[3*2-2] = ε; u_m[3*3-2] = ε    # stretch nodes 2,3 in x (ε₁₁ ≈ ε/2)
    re_NH = zeros(n); membrane_residuals!(re_NH, scv, u_m, mat_NH)
    re_LE = zeros(n); membrane_residuals!(re_LE, scv, u_m, mat_LE_HE)
    @test maximum(abs, re_NH .- re_LE) / (maximum(abs, re_LE) + 1e-20) < 1e-3

    # Explicit membrane residual ≈ FD (same energy, should be exact)
    re_ex = zeros(n); membrane_residuals!(re_ex, scv, u_m, mat_NH)
    re_fd = zeros(n); residuals_RM_FD!(re_fd, scv, u_m, mat_NH)
    @test maximum(abs, re_ex .- re_fd) / (maximum(abs, re_fd) + 1e-20) < 1e-8

    # Rigid-body translation: energy unchanged
    u_trans = zeros(n)
    for I in 1:4; u_trans[3I-2]=3.14; u_trans[3I-1]=2.72; u_trans[3I]=1.41; end
    @test FerriteShells.energy_RM(u_trans, scv, mat_NH) ≈ FerriteShells.energy_RM(zeros(n), scv, mat_NH) rtol=1e-10

    # tangent symmetry
    u_pert = zeros(n)
    for (I, X) in enumerate(X_Q4_SQ)
        u_pert[3I-2] = 1e-4 * sin(π/2 * X[1])
        u_pert[3I] = 2e-4 * cos(π/2 * X[2])
        u_pert[iφ(u_pert,I,1)] = 5e-5; u_pert[iφ(u_pert,I,2)] = -3e-5
    end
    ke = rm_tangent(scv, u_pert, mat_NH)
    @test norm(ke .- ke') / (norm(ke) + 1e-14) < 1e-10

    # tangent FD consistency
    ke_fd = rm_fd_tangent(scv, u_pert, mat_NH)
    @test norm(ke .- ke_fd) / (norm(ke_fd) + 1e-14) < 1e-5

    scv = make_q9_scv()
    reinit!(scv, X_Q9_SQ)
    n = 45   # 9 nodes × 5 DOFs

    # zero energy and residual at reference
    @test FerriteShells.energy_RM(zeros(n), scv, mat_NH) ≈ 0.0 atol=1e-12
    @test norm(rm_residual(scv, zeros(n), mat_NH)) < 1e-10

    # tangent symmetry
    u_pert = zeros(n)
    for (I, X) in enumerate(X_Q9_SQ)
        u_pert[3I] = 1e-3 * sin(π/2 * X[1]) * sin(π/2 * X[2])
        u_pert[iφ(u_pert,I,1)] = 5e-5 * X[1]; u_pert[iφ(u_pert,I,2)] = 5e-5 * X[2]
    end
    ke = rm_tangent(scv, u_pert, mat_NH)
    @test norm(ke .- ke') / (norm(ke) + 1e-14) < 1e-10

    # tangent FD consistency
    ke_fd = rm_fd_tangent(scv, u_pert, mat_NH)
    @test norm(ke .- ke_fd) / (norm(ke_fd) + 1e-14) < 1e-5

    # rigid-body rotation: energy unchanged
    θ = 0.3
    u_rot = zeros(n)
    for (I, X) in enumerate(X_Q9_SQ)
        X_rot = R(θ) ⋅ X - X
        u_rot[3I-2] = X_rot[1]; u_rot[3I-1] = X_rot[2]; u_rot[3I] = X_rot[3]
    end
    @test FerriteShells.energy_RM(u_rot,   scv, mat_NH) ≈ FerriteShells.energy_RM(zeros(n), scv, mat_NH) rtol=1e-6

    # bending residuals agree with FD at small rotation
    u_b = zeros(n); for I in 1:9; u_b[iφ(u_b,I,1)] = 1e-6; end
    rb_ex = zeros(n); bending_residuals_RM!(rb_ex, scv, u_b, mat_NH)
    rb_fd = zeros(n); residuals_RM_FD!(rb_fd, scv, u_b, mat_NH)
    @test maximum(abs, rb_ex .- rb_fd) / (maximum(abs, rb_fd) + 1e-20) < 5e-6

    # Verify det(C_cart) = 1 at every QP under a non-trivial deformation.
    scv = make_q4_scv()
    reinit!(scv, X_Q4_SQ)
    n = 20
    u = zeros(n)
    for (I, X) in enumerate(X_Q4_SQ)
        u[3I-2] = 0.05 * (X[1] + 1)/2   # ~5% uniaxial stretch, linear in x
    end
    for qp in 1:getnquadpoints(scv)
        a₁, a₂ = FerriteShells.covariant_basis(scv, qp, u)
        a_metric = SymmetricTensor{2,2}((dot(a₁,a₁), dot(a₁,a₂), dot(a₂,a₂)))
        det_A = det(scv.A_metric[qp])
        C33 = FerriteShells.get_C33(a_metric, 0.0, 0.0, det_A)
        A₁q = Vec{3}(Tuple(scv.A₁[qp])); A₂q = Vec{3}(Tuple(scv.A₂[qp]))
        G₃q = scv.G₃_elem[1]
        Jinv = inv(FerriteShells.J_ref(A₁q, A₂q, G₃q))
        C_nat  = FerriteShells.build_C3D(a_metric, 0.0, 0.0, C33)
        C_cart = FerriteShells.to_C_cart(C_nat, Jinv)
        @test det(C_cart) ≈ 1.0 atol=1e-12   # det(C_cart)=1: incompressible
        @test mat_NH.W(C_cart) > 0.0           # energy positive for non-trivial deformation
    end

    scv = make_q4_scv()
    reinit!(scv, X_Q4_SQ)
    n = 20

    # zero energy at reference
    @test FerriteShells.energy_RM(zeros(n), scv, mat_MR) == 0.0

    # stress-free reference and correct stiffness ratios
    A  = scv.A_metric[1]
    A₁ = Vec{3}(Tuple(scv.A₁[1])); A₂ = Vec{3}(Tuple(scv.A₂[1])); G₃ = scv.G₃_elem[1]
    N, C = membrane_stress_and_tangent(mat_MR, A, A, A₁, A₂, G₃)
    @test norm(Array(N)) < 1e-10
    @test C[1,1,1,1] > 0
    # Frame-independent ratio: for MR G_3D=2(c₁+c₂), ratio = 4G/G = 4 (same as NH).
    @test isapprox(C[1,1,1,1] / C[1,2,1,2], 4.0, rtol=1e-6)
    # MR has twice the shear stiffness of NH (G_MR = 2(c₁+c₂) = 2*80e3 = 2*μ_NH).
    # Build NH tangent for comparison using same element.
    scv_mr = scv; A_mr = A; A₁_mr = A₁; A₂_mr = A₂; G₃_mr = G₃
    _, C_NH = membrane_stress_and_tangent(mat_NH, A_mr, A_mr, A₁_mr, A₂_mr, G₃_mr)
    @test isapprox(C[1,2,1,2] / C_NH[1,2,1,2], 2.0, rtol=1e-6)  # G_MR = 2*G_NH

    # tangent symmetry and FD consistency
    u_pert = zeros(n)
    for I in 1:4; u_pert[3I-2]=1e-4; u_pert[3I]=5e-5; u_pert[iφ(u_pert,I,1)]=3e-5; u_pert[iφ(u_pert,I,2)]=-2e-5; end
    ke    = rm_tangent(scv, u_pert, mat_MR)
    ke_fd = rm_fd_tangent(scv, u_pert, mat_MR)
    @test norm(ke .- ke') / (norm(ke) + 1e-14) < 1e-10
    @test norm(ke .- ke_fd) / (norm(ke_fd) + 1e-14) < 1e-5

    # MR is stiffer than NH at finite strain when c₁+c₂ > μ_NH
    u_stretch = zeros(n)
    for (I, X) in enumerate(X_Q4_SQ); u_stretch[3I-2] = 0.1*(X[1]+1)/2; end
    # Initial shear modulus: NH=μ_HE=80e3, MR=c₁+c₂=80e3 → equal initially
    # but MR has extra c₂*I₂ term that increases energy faster
    @test FerriteShells.energy_RM(u_stretch, scv, mat_MR) > FerriteShells.energy_RM(u_stretch, scv, mat_NH)

    scv9 = make_q9_scv()
    reinit!(scv9, X_Q9_SQ)
    n = 27   # 9 nodes × 3 DOFs

    # zero bending energy at reference
    @test FerriteShells.bending_energy_KL(zeros(n), scv9, mat_NH) == 0.0

    # pure in-plane stretch: bending energy remains zero
    u_mem = zeros(n)
    for (I, X) in enumerate(X_Q9_SQ); u_mem[3I-2] = 0.05*(X[1]+1)/2; end
    @test FerriteShells.bending_energy_KL(u_mem, scv9, mat_NH) ≈ 0.0 atol=1e-12

    # bending residual FD consistency
    u_b = zeros(n)
    for (I, X) in enumerate(X_Q9_SQ); u_b[3I-2] = 1e-3 * X[1]^2; end
    rb_ex = bending_residual(scv9, u_b, mat_NH)
    rb_fd = ForwardDiff.gradient(u -> FerriteShells.bending_energy_KL(u, scv9, mat_NH), u_b)
    @test norm(rb_ex .- rb_fd) / (norm(rb_fd) + 1e-20) < 1e-8

    # bending tangent symmetry and FD consistency
    kt_ex = bending_tangent(scv9, u_b, mat_NH)
    kt_fd = bending_fd_tangent(scv9, u_b, mat_NH)
    @test norm(kt_ex .- kt_ex') / (norm(kt_ex) + 1e-14) < 1e-10
    @test norm(kt_ex .- kt_fd) / (norm(kt_fd) + 1e-14) < 1e-5

    # bending energy scales linearly with μ
    mat_2μ = Hyperelastic(C -> μ_HE*(tr(C) - 3), t_HE)   # 2×μ
    @test FerriteShells.bending_energy_KL(u_b, scv9, mat_2μ) ≈ 2FerriteShells.bending_energy_KL(u_b, scv9, mat_NH) rtol=1e-8

    # Near-incompressible LE: E=3μ, ν=0.499.  Incompressible NH: same linearised G.
    μ = 1.0; t = 1.0
    mat_LE      = LinearElastic(3μ, 0.499, t)
    mat_NH_cook = Hyperelastic(C -> μ/2 * (tr(C) - 3), t)
    n_mesh = 16

    tip_LE = _cook_rm_solve(mat_LE, n_mesh)
    tip_NH = _cook_rm_solve(mat_NH_cook, n_mesh)

    @test tip_LE > 0
    @test tip_NH > 0
    @test isapprox(tip_NH, tip_LE, rtol=0.01)
    # KL reference (32×32, E=1, ν=1/3) ≈ 24.84; E=3μ=3 scales deflection by 1/3.
    @test isapprox(tip_LE, 24.84 / (3μ), rtol=0.10)

    tip_LE_fine = _cook_rm_solve(mat_LE, 24)
    tip_NH_fine = _cook_rm_solve(mat_NH_cook, 24)
    @test isapprox(tip_NH_fine, tip_LE_fine, rtol=0.005)
    @test tip_LE_fine > tip_LE

    scv_mitc = ShellCellValues(QuadratureRule{RefQuadrilateral}(3),
                               Lagrange{RefQuadrilateral,2}(), Lagrange{RefQuadrilateral,2}();
                               mitc=MITC9)
    reinit!(scv_mitc, X_Q9_SQ)
    n = 45

    # zero energy at reference
    @test FerriteShells.energy_RM(zeros(n), scv_mitc, mat_NH) ≈ 0.0 atol=1e-12

    # tangent symmetry
    u_pert = zeros(n)
    for (I, X) in enumerate(X_Q9_SQ)
        u_pert[3I] = 1e-3 * X[1] * X[2]
        u_pert[iφ(u_pert,I,1)] = 2e-4 * X[1]
    end
    ke = rm_tangent(scv_mitc, u_pert, mat_NH)
    @test norm(ke .- ke') / (norm(ke) + 1e-14) < 1e-10

    # tangent FD consistency
    ke_fd = rm_fd_tangent(scv_mitc, u_pert, mat_NH)
    @test norm(ke .- ke_fd) / (norm(ke_fd) + 1e-14) < 1e-5

    # Kirchhoff mode: w = x*y (bilinear), compatible rotations φ ≈ -∂w
    scv_ref = make_q9_scv(); reinit!(scv_ref, X_Q9_SQ)
    u_kl = zeros(n)
    for (I, X) in enumerate(X_Q9_SQ)
        u_kl[3I] = 1e-3 * X[1] * X[2]
        u_kl[iφ(u_kl,I,1)] = -1e-3 * X[2]    # φ₁ ≈ -∂w/∂x
        u_kl[iφ(u_kl,I,2)] = -1e-3 * X[1]    # φ₂ ≈ -∂w/∂y
    end
    W_mitc   = FerriteShells.energy_RM(u_kl, scv_mitc, mat_NH)
    W_nomitc = FerriteShells.energy_RM(u_kl, scv_ref,  mat_NH)
    @test W_mitc > 0.0
    @test W_mitc ≈ W_nomitc rtol=0.05   # should be close for smooth KL mode

    e₁ = Vec{3}((1.,0.,0.)); e₂ = Vec{3}((0.,1.,0.)); e₃ = Vec{3}((0.,0.,1.))
    A_I  = SymmetricTensor{2,2}((1.,0.,1.))
    Jinv_I = inv(FerriteShells.J_ref(e₁, e₂, e₃))   # natural frame ≡ Cartesian

    # SVK through the plane-stress condensation reproduces LinearElastic exactly
    N_ps, C_ps = membrane_stress_and_tangent(mat_SVK_ps, A_I, A_I, e₁, e₂, e₃)
    N_le, C_le = membrane_stress_and_tangent(mat_LE_SVK, A_I, A_I, e₁, e₂, e₃)
    @test norm(Array(N_ps)) < 1e-8 * E_SVK * t_HE          # stress-free reference
    @test norm(Array(C_ps - C_le)) / norm(Array(C_le)) < 1e-12
    @test isapprox(C_ps[1,1,2,2] / C_ps[1,1,1,1], ν_SVK, rtol=1e-10)   # ν recovered

    # the incompressible condensation of the same W is pinned at ν = 0.5
    _, C_inc = membrane_stress_and_tangent(mat_SVK_inc, A_I, A_I, e₁, e₂, e₃)
    @test isapprox(C_inc[1,1,2,2] / C_inc[1,1,1,1], 0.5, rtol=1e-10)
    @test isapprox(C_inc[1,1,1,1], 4μ_SVK*t_HE, rtol=1e-10)

    # finite deformation: plane-stress SVK is exactly linear in E, so it must still
    # match LinearElastic to machine precision (membrane stress and bending stiffness)
    c_def = SymmetricTensor{2,2}((1.44, 0.05, 1.10))
    N_ps, C_ps = membrane_stress_and_tangent(mat_SVK_ps, c_def, A_I, e₁, e₂, e₃)
    N_le, C_le = membrane_stress_and_tangent(mat_LE_SVK, c_def, A_I, e₁, e₂, e₃)
    @test norm(Array(N_ps - N_le)) / norm(Array(N_le)) < 1e-12
    @test norm(Array(C_ps - C_le)) / norm(Array(C_le)) < 1e-12
    D_ps, Cs_ps = bending_and_shear_stiffness(mat_SVK_ps, c_def, A_I, e₁, e₂, e₃)
    D_le, Cs_le = bending_and_shear_stiffness(mat_LE_SVK, c_def, A_I, e₁, e₂, e₃)
    @test norm(Array(D_ps - D_le)) / norm(Array(D_le)) < 1e-12
    # transverse shear carries κ_s = 5/6 in both materials
    @test norm(Array(Cs_ps - Cs_le)) / norm(Array(Cs_le)) < 1e-12
    _, Cs_nh = bending_and_shear_stiffness(mat_NH, A_I, A_I, e₁, e₂, e₃)
    @test isapprox(Cs_nh[1,1], (5/6)*μ_HE*t_HE, rtol=1e-10)

    # the condensed C₃₃ satisfies S³³ = 0, the incompressible one does not
    S33(x) = 2*Tensors.gradient(W_SVK, FerriteShells.build_C3D(c_def, 0.0, 0.0, x))[3,3]
    C33_ps  = FerriteShells.get_C33(mat_SVK_ps, c_def, 0.0, 0.0, 1.0, Jinv_I)
    C33_inc = FerriteShells.get_C33(c_def, 0.0, 0.0, 1.0)
    @test abs(S33(C33_ps)) < 1e-10 * E_SVK
    @test abs(S33(C33_inc)) > 1e-3 * E_SVK
    # analytic SVK condensation: E₃₃ = -ν/(1-ν)(E₁₁+E₂₂), C₃₃ = 1 + 2E₃₃
    E11 = (c_def[1,1] - 1)/2; E22 = (c_def[2,2] - 1)/2
    @test isapprox(C33_ps, 1 - 2ν_SVK/(1 - ν_SVK)*(E11 + E22), rtol=1e-10)
    # with shear the condensation is unchanged for SVK (no E_α3 coupling)
    @test isapprox(FerriteShells.get_C33(mat_SVK_ps, c_def, 0.02, -0.01, 1.0, Jinv_I),
                   C33_ps, rtol=1e-10)

    # derivatives propagate through the Newton iteration: element tangent vs FD
    scv_ps = make_q4_scv(); reinit!(scv_ps, X_Q4_SQ)
    n = 20
    u_pert = zeros(n)
    for (I, X) in enumerate(X_Q4_SQ)
        u_pert[3I-2] = 2e-3*X[1]; u_pert[3I-1] = -1e-3*X[2]; u_pert[3I] = 3e-3*X[1]*X[2]
        u_pert[iφ(u_pert,I,1)] = 4e-4; u_pert[iφ(u_pert,I,2)] = -2e-4
    end
    ke    = rm_tangent(scv_ps, u_pert, mat_SVK_ps)
    ke_fd = rm_fd_tangent(scv_ps, u_pert, mat_SVK_ps)
    @test norm(ke .- ke') / (norm(ke) + 1e-14) < 1e-10
    @test norm(ke .- ke_fd) / (norm(ke_fd) + 1e-14) < 1e-5

    # explicit and FD-energy paths agree: in-plane stretch only, so κ = γ = 0 and
    # both reduce to the membrane response of the condensed material
    u_mem = zeros(n)
    for (I, X) in enumerate(X_Q4_SQ)
        u_mem[3I-2] = 2e-3*X[1]; u_mem[3I-1] = -1e-3*X[2]
    end
    re_ex = zeros(n)
    membrane_residuals!(re_ex, scv_ps, u_mem, mat_SVK_ps)
    bending_residuals_RM!(re_ex, scv_ps, u_mem, mat_SVK_ps)
    re_fd = zeros(n)
    residuals_RM_FD!(re_fd, scv_ps, u_mem, mat_SVK_ps)
    @test maximum(abs, re_ex .- re_fd) / maximum(abs, re_fd) < 1e-8
    # and against LinearElastic, which the condensed SVK must reproduce
    re_le = zeros(n)
    membrane_residuals!(re_le, scv_ps, u_mem, mat_LE_SVK)
    bending_residuals_RM!(re_le, scv_ps, u_mem, mat_LE_SVK)
    @test maximum(abs, re_ex .- re_le) / maximum(abs, re_le) < 1e-10

    # a volumetric term is inert under incompressibility, active under plane stress
    W_vol(C) = W_SVK(C) + 1e5*(sqrt(det(C)) - 1)^2
    mat_vol_inc = Hyperelastic(W_vol, t_HE)
    mat_vol_ps  = Hyperelastic(W_vol, t_HE; incompressible=false)
    N_vi, _ = membrane_stress_and_tangent(mat_vol_inc, c_def, A_I, e₁, e₂, e₃)
    N_si, _ = membrane_stress_and_tangent(mat_SVK_inc, c_def, A_I, e₁, e₂, e₃)
    N_vp, _ = membrane_stress_and_tangent(mat_vol_ps,  c_def, A_I, e₁, e₂, e₃)
    @test norm(Array(N_vi - N_si)) < 1e-10 * norm(Array(N_si))   # U(J) ignored: J ≡ 1
    @test norm(Array(N_vp - N_ps)) > 1e-2  * norm(Array(N_ps))   # U(J) felt
end

@testset "Hyperelastic reference frame on curved elements" begin
    # The material maps the natural-frame C to Cartesian through J_ref = [A₁ A₂ G₃], so
    # its third column must be the unit normal at the QP. Neither G₃_elem[1] (the
    # centroid normal, or node 1's normal with NodeFrames) nor the interpolated director
    # d₀ is orthonormal to A_α on a curved element: the former made the KL kernels
    # depend on the director frame (which KL does not have), the latter left a
    # reference stress in the RM kernels driven with NodeFrames (|r(0)| ≈ 48 here).
    mat = Hyperelastic(C -> μ_HE/2 * (tr(C) - 3), 1e-2)
    for (cell_t, order, qr_order) in ((Quadrilateral, 1, 2), (QuadraticQuadrilateral, 2, 3))
        ip   = Lagrange{RefQuadrilateral, order}()
        grid = shell_grid(generate_grid(cell_t, (3, 3)); map = n -> (n.x[1], n.x[2], 0.25 * n.x[1]^2 - 0.15 * n.x[2]^2))
        nf   = NodeFrames(grid, ip)
        qr   = QuadratureRule{RefQuadrilateral}(qr_order)
        scv_n = ShellCellValues(qr, ip, ip)   # NodeFrames
        scv_c = ShellCellValues(qr, ip, ip)   # centroid frames
        nn = getnbasefunctions(ip)
        for cellid in 1:getncells(grid)
            ids = collect(getcells(grid, cellid).nodes)
            x   = [grid.nodes[i].x for i in ids]
            reinit!(scv_n, x, nf, ids); reinit!(scv_c, x)

            # RM: stress-free reference, and explicit kernels ≈ FD of energy_RM
            u0 = zeros(5nn)
            r0 = zeros(5nn); residuals_RM_FD!(r0, scv_n, u0, mat)
            @test norm(r0) < 1e-10
            r0 = zeros(5nn); membrane_residuals!(r0, scv_n, u0, mat); bending_residuals_RM!(r0, scv_n, u0, mat)
            @test norm(r0) < 1e-10
            u = zeros(5nn)
            for I in 1:nn; u[3I-2] = 1e-6 * x[I][1]; u[3I-1] = -4e-7 * x[I][2]; end
            re = zeros(5nn); membrane_residuals!(re, scv_n, u, mat); bending_residuals_RM!(re, scv_n, u, mat)
            rf = zeros(5nn); residuals_RM_FD!(rf, scv_n, u, mat)
            @test norm(re - rf) / norm(rf) < 1e-6

            # KL: no director, so the response must not depend on the frame choice
            uk = zeros(3nn)
            for I in 1:nn; uk[3I-2] = 1e-3 * x[I][1]; uk[3I-1] = -4e-4 * x[I][2]; uk[3I] = 2e-3 * x[I][1] * x[I][2]; end
            rn = zeros(3nn); membrane_residuals!(rn, scv_n, uk, mat)
            rc = zeros(3nn); membrane_residuals!(rc, scv_c, uk, mat)
            @test rn ≈ rc rtol=1e-12
            kn = zeros(3nn, 3nn); membrane_tangent!(kn, scv_n, uk, mat)
            kc = zeros(3nn, 3nn); membrane_tangent!(kc, scv_c, uk, mat)
            @test kn ≈ kc rtol=1e-12
            @test FerriteShells.bending_energy_KL(uk, scv_n, mat) ≈ FerriteShells.bending_energy_KL(uk, scv_c, mat) rtol=1e-12
        end
    end
end

@testset "Hyperelastic through-thickness integration in the explicit RM kernels" begin
    # The explicit kernels integrate W through the thickness by the same rule (`thickness_qr`)
    # as energy_RM, so at finite curvature and shear (t·κ not small) they must be its exact
    # gradient and Hessian, fused or split into membrane + bending, for any rule. A midsurface
    # D = t²/12·C misses this by ~5-10% for Neo-Hookean here.
    X9  = [Vec{3}((x[1], x[2], 0.1x[1]*x[2])) for x in X_Q9_UNIT]
    for qr_t in (QuadratureRule{RefLine}(3), QuadratureRule{RefLine}(5), QuadratureRule{RefLine}(:lobatto, 4))
        mat = Hyperelastic(C -> μ_HE/2 * (tr(C) - 3), 0.1; thickness_qr=qr_t)
        for (scv, X) in ((make_q4_scv(qr_order=2), X9[1:4]),
                         (ShellCellValues(QuadratureRule{RefQuadrilateral}(3), Lagrange{RefQuadrilateral,2}(),
                                          Lagrange{RefQuadrilateral,2}(); mitc=MITC9), X9))
            reinit!(scv, X); nn = length(X); n = 5nn
            u = 0.05 .* randn(MersenneTwister(1), n); u[3nn+1:end] .*= 4
            re = zeros(n); ke = zeros(n, n); residuals_and_tangent_RM!(ke, re, scv, u, mat)
            rf = zeros(n); residuals_RM_FD!(rf, scv, u, mat)
            kf = zeros(n, n); tangent_RM_FD!(kf, scv, u, mat)
            @test re ≈ rf rtol=1e-10
            @test ke ≈ kf rtol=1e-10
            rs = zeros(n); membrane_residuals!(rs, scv, u, mat); bending_residuals_RM!(rs, scv, u, mat)
            ks = zeros(n, n); membrane_tangent!(ks, scv, u, mat); bending_tangent_RM!(ks, scv, u, mat)
            @test rs ≈ rf rtol=1e-10
            @test ks ≈ kf rtol=1e-10
        end
    end
    # The rule is a genuine parameter: a 1-point midsurface rule drops the bending stiffness.
    mat1 = Hyperelastic(C -> μ_HE/2 * (tr(C) - 3), 0.1; thickness_qr=QuadratureRule{RefLine}(1))
    scv = make_q4_scv(qr_order=2); reinit!(scv, X9[1:4])
    u = 0.05 .* randn(MersenneTwister(1), 20)
    @test FerriteShells.energy_RM(u, scv, mat1) != FerriteShells.energy_RM(u, scv, Hyperelastic(C -> μ_HE/2 * (tr(C) - 3), 0.1))
end
