
@testset "quadrilateral MITC assumed-strain interpolation" begin
    # Same contract as the triangular schemes: sampling a field of the assumed space at the
    # tying entries and interpolating back to the quadrature points returns the field itself.
    for (mitc_ctor, refshape, qro, M) in ((MITC4, RefQuadrilateral, 2, 4),
                                          (MITC9, RefQuadrilateral, 3, 12))
        qr = QuadratureRule{refshape}(qro)
        conds, basis = FerriteShells.tying_conditions(mitc_ctor)
        ξ_tie, α_tie, h₁, h₂ = FerriteShells.tying_weights(qr, conds, basis)
        @test length(ξ_tie) == M
        for P in basis
            γ = [P(ξ_tie[k])[α_tie[k]] for k in eachindex(ξ_tie)]
            for q in eachindex(qr.weights)
                @test sum(h₁[q,:] .* γ) ≈ P(qr.points[q])[1] atol=1e-12
                @test sum(h₂[q,:] .* γ) ≈ P(qr.points[q])[2] atol=1e-12
            end
        end
        # Unlike the triangles, no quadrilateral condition couples the two components, so
        # the off-component columns must come out exactly zero.
        @test all(iszero, h₁[:, α_tie .== 2])
        @test all(iszero, h₂[:, α_tie .== 1])
    end

    # Pin the weights to the closed forms the hand-written constructors used to ship, in
    # their tying-entry order: bilinear edge interpolation for MITC4, and the tensor-product
    # Lagrange interpolation on the 2×3 / 3×2 Gauss grids for MITC9.
    let qr = QuadratureRule{RefQuadrilateral}(2)
        _, _, h₁, h₂ = FerriteShells.tying_weights(qr, FerriteShells.tying_conditions(MITC4)...)
        for q in eachindex(qr.weights)
            ξ, η = qr.points[q][1], qr.points[q][2]
            @test h₁[q,:] ≈ [(1-η)/2, (1+η)/2, 0, 0] atol=1e-14
            @test h₂[q,:] ≈ [0, 0, (1-ξ)/2, (1+ξ)/2] atol=1e-14
        end
    end
    let qr = QuadratureRule{RefQuadrilateral}(3)
        _, _, h₁, h₂ = FerriteShells.tying_weights(qr, FerriteShells.tying_conditions(MITC9)...)
        for q in eachindex(qr.weights)
            ξ, η = qr.points[q][1], qr.points[q][2]
            g₁ = (1 - sqrt(3)*ξ)/2;  g₂ = (1 + sqrt(3)*ξ)/2
            L₁ = η*(η-1)/2;  L₂ = 1 - η^2;  L₃ = η*(η+1)/2
            @test h₁[q,:] ≈ [g₁*L₁, g₂*L₁, g₁*L₂, g₂*L₂, g₁*L₃, g₂*L₃, 0, 0, 0, 0, 0, 0] atol=1e-14
            l₁ = ξ*(ξ-1)/2;  l₂ = 1 - ξ^2;  l₃ = ξ*(ξ+1)/2
            f₁ = (1 - sqrt(3)*η)/2;  f₂ = (1 + sqrt(3)*η)/2
            @test h₂[q,:] ≈ [0, 0, 0, 0, 0, 0, l₁*f₁, l₂*f₁, l₃*f₁, l₁*f₂, l₂*f₂, l₃*f₂] atol=1e-14
        end
    end
end

@testset "MITC9 unit element" begin
    mat = LinearElastic(1.0e6, 0.3, 0.01)
    ip  = Lagrange{RefQuadrilateral, 2}()
    qr  = QuadratureRule{RefQuadrilateral}(3)
    scv_mitc   = ShellCellValues(qr, ip, ip; mitc=MITC9)
    scv_nomitc = ShellCellValues(qr, ip, ip)
    reinit!(scv_mitc,   X_Q9_UNIT)
    reinit!(scv_nomitc, X_Q9_UNIT)
    n_dof = 45

    # 1. All tying-point shear strains are zero at the reference state.
    γ_k = FerriteShells.tying_shear_strains(scv_mitc.mitc, zeros(n_dof))
    @test all(v -> abs(v) ≤ 1e-14, γ_k)

    # 2. Explicit residual matches ForwardDiff gradient (no-MITC path, exact to rounding).
    #    The no-MITC explicit formula is exact; MITC introduces a ~0.03% approximation
    #    in the shear-force variation (QP-direct δγ instead of MITC-interpolated δγ).
    Random.seed!(42)
    u_pert = zeros(n_dof)
    for I in 1:9
        u_pert[3I] = 1e-2 * sin(π * X_Q9_UNIT[I][1]) * sin(π * X_Q9_UNIT[I][2])
        u_pert[iφ(u_pert,I,1)] = 1e-3 * randn()
        u_pert[iφ(u_pert,I,2)] = 1e-3 * randn()
    end
    re_ex_nm = zeros(n_dof); bending_residuals_RM!(re_ex_nm, scv_nomitc, u_pert, mat)
    re_fd_nm = zeros(n_dof); residuals_RM_FD!(re_fd_nm, scv_nomitc, u_pert, mat)
    re_mem_nm = zeros(n_dof); membrane_residuals_RM!(re_mem_nm, scv_nomitc, u_pert, mat)
    @test norm(re_ex_nm .- (re_fd_nm .- re_mem_nm)) / norm(re_ex_nm) < 1e-10

    # MITC explicit residual agrees with MITC ForwardDiff gradient to within the
    # approximation level (~0.1%); difference is the MITC-δγ consistency error.
    re_ex = zeros(n_dof); bending_residuals_RM!(re_ex, scv_mitc, u_pert, mat)
    re_fd = zeros(n_dof); residuals_RM_FD!(re_fd, scv_mitc, u_pert, mat)
    re_mem = zeros(n_dof); membrane_residuals_RM!(re_mem, scv_mitc, u_pert, mat)
    @test norm(re_ex .- (re_fd .- re_mem)) / norm(re_ex) < 1e-2

    # Zero state.
    re_ex0 = zeros(n_dof); bending_residuals_RM!(re_ex0, scv_mitc, zeros(n_dof), mat)
    @test norm(re_ex0) ≤ 1e-14

    # Large rotations (~10°): same FD consistency checks.
    u_large = zeros(n_dof)
    α = deg2rad(10.0)
    for I in 1:9; u_large[iφ(u_large,I,1)] = α*0.3; u_large[iφ(u_large,I,2)] = α*0.7; end
    re_ex_lg_nm = zeros(n_dof); bending_residuals_RM!(re_ex_lg_nm, scv_nomitc, u_large, mat)
    re_fd_lg_nm = zeros(n_dof); residuals_RM_FD!(re_fd_lg_nm, scv_nomitc, u_large, mat)
    re_mem_lg_nm = zeros(n_dof); membrane_residuals_RM!(re_mem_lg_nm, scv_nomitc, u_large, mat)
    @test norm(re_ex_lg_nm .- (re_fd_lg_nm .- re_mem_lg_nm)) / norm(re_ex_lg_nm) < 1e-10
    re_ex_lg = zeros(n_dof); bending_residuals_RM!(re_ex_lg, scv_mitc, u_large, mat)
    re_fd_lg = zeros(n_dof); residuals_RM_FD!(re_fd_lg, scv_mitc, u_large, mat)
    re_mem_lg = zeros(n_dof); membrane_residuals_RM!(re_mem_lg, scv_mitc, u_large, mat)
    @test norm(re_ex_lg .- (re_fd_lg .- re_mem_lg)) / norm(re_ex_lg) < 1e-10

    # 2b. Consistent MITC9 tangent: the explicit MITC residual is the exact gradient of
    #     energy_RM (it varies the tying-interpolated shear strain via the MITC B-operators),
    #     so bending_tangent_RM! (MITC dispatch) equals both its ForwardDiff Jacobian and the
    #     energy Hessian, and is symmetric — on curved elements too.
    ke_ex  = zeros(n_dof, n_dof)
    bending_tangent_RM!(ke_ex, scv_mitc, u_pert, mat)
    ke_jac = ForwardDiff.jacobian(u -> begin
        re = zeros(eltype(u), n_dof)
        bending_residuals_RM!(re, scv_mitc, u, mat)
        re
    end, u_pert)
    @test norm(ke_ex .- ke_jac) / norm(ke_jac) < 1e-8
    @test norm(ke_ex .- ke_ex') / norm(ke_ex) < 1e-10   # symmetric (conservative residual)

    # At zero state: tangent matches Jacobian of residual to near-machine precision.
    ke_ex0  = zeros(n_dof, n_dof)
    bending_tangent_RM!(ke_ex0, scv_mitc, zeros(n_dof), mat)
    ke_jac0 = ForwardDiff.jacobian(u -> begin
        re = zeros(eltype(u), n_dof)
        bending_residuals_RM!(re, scv_mitc, u, mat)
        re
    end, zeros(n_dof))
    @test norm(ke_ex0 .- ke_jac0) / norm(ke_jac0) < 1e-8

    # 3. Pure in-plane displacement on a flat element: d = G₃ = ẑ everywhere, so
    #    γ_α = a_α · ẑ = 0 — MITC and NoMITC must produce identical bending residuals.
    u_inplane = zeros(n_dof)
    for I in 1:9
        u_inplane[3I-2] = 1e-3 * X_Q9_UNIT[I][1]
        u_inplane[3I-1] = 2e-3 * X_Q9_UNIT[I][2]
    end
    re_mitc_ip   = zeros(n_dof); bending_residuals_RM!(re_mitc_ip,   scv_mitc,   u_inplane, mat)
    re_nomitc_ip = zeros(n_dof); bending_residuals_RM!(re_nomitc_ip, scv_nomitc, u_inplane, mat)
    @test re_mitc_ip ≈ re_nomitc_ip atol=1e-14

    # 4. MITC and NoMITC agree on the bending energy for the Kirchhoff mode
    #    u₃ = α·x·y, φ₁ = -α·y, φ₂ = -α·x  (zero transverse shear by construction).
    α_kl = 1e-4
    u_kl = zeros(n_dof)
    for I in 1:9
        xI, yI = X_Q9_UNIT[I][1], X_Q9_UNIT[I][2]
        u_kl[3I] = α_kl * xI * yI
        u_kl[iφ(u_kl,I,1)] = -α_kl * yI
        u_kl[iφ(u_kl,I,2)] = -α_kl * xI
    end
    W_mitc   = FerriteShells.energy_RM(u_kl, scv_mitc,   mat)
    W_nomitc = FerriteShells.energy_RM(u_kl, scv_nomitc, mat)
    @test W_mitc ≈ W_nomitc rtol=1e-6
end

@testset "MITC9 curved-element reference state is stress-free (positive definite)" begin
    # On a doubly-curved element the MITC tying strains are already referenced, so the
    # QP reference subtraction `dot(A_α, d₀)` must NOT be applied again — doing so injects
    # a spurious reference shear (zero on flat elements, nonzero on curved) that pre-stresses
    # u=0 and makes the tangent indefinite. Regression guard for that double-subtraction.
    mat = LinearElastic(1.0e6, 0.3, 0.01)
    ip  = Lagrange{RefQuadrilateral, 2}()
    qr  = QuadratureRule{RefQuadrilateral}(3)
    # warp the flat unit Q9 onto a paraboloid z = 0.15(x²+y²)
    X_curv = [Vec{3}((p[1], p[2], 0.15*(p[1]^2 + p[2]^2))) for p in X_Q9_UNIT]

    scv_mitc   = ShellCellValues(qr, ip, ip; mitc=MITC9)
    scv_nomitc = ShellCellValues(qr, ip, ip)
    reinit!(scv_mitc,   X_curv)
    reinit!(scv_nomitc, X_curv)

    # reference (u=0) residual: MITC must not add spurious internal force beyond NoMITC
    re_m  = zeros(45); residuals_RM_FD!(re_m,  scv_mitc,   zeros(45), mat)
    re_nm = zeros(45); residuals_RM_FD!(re_nm, scv_nomitc, zeros(45), mat)
    @test norm(re_m) ≤ 2 * norm(re_nm) + 1e-6

    # tangent at u=0 must be positive semidefinite: exactly 6 zero modes, no negative ones
    ke = zeros(45, 45); tangent_RM_FD!(ke, scv_mitc, zeros(45), mat)
    λ  = eigvals(Symmetric(ke))
    tol = 1e-7 * maximum(abs, λ)
    @test count(<(-tol), λ) == 0
    @test count(v -> abs(v) ≤ tol, λ) == 6
end

@testset "MITC9 anti-locking: thin SS plate h-convergence" begin
    # Simply-supported square plate [0,1]² under sinusoidal load q₀·sin(πx)·sin(πy).
    # Same reference as the NoMITC h-convergence test in test_rm.jl.
    E, ν, t = 1e4, 0.3, 0.01
    D     = E * t^3 / (12 * (1 - ν^2))
    κ_s   = 5/6
    G_sh  = E / (2 * (1 + ν))
    q0    = 1.0
    w_nav = q0 / (4 * π^4 * D) + q0 / (2 * κ_s * G_sh * t * π^2)

    function ss_plate_center(n; use_mitc=false)
        ip  = Lagrange{RefQuadrilateral, 2}()
        qr  = QuadratureRule{RefQuadrilateral}(3)
        scv = ShellCellValues(qr, ip, ip; mitc = use_mitc ? MITC9 : nothing)
        mat_h = LinearElastic(E, ν, t)

        grid2d = generate_grid(QuadraticQuadrilateral, (n, n),
                               Vec{2}((0.0, 0.0)), Vec{2}((1.0, 1.0)))
        grid = shell_grid(grid2d)
        addnodeset!(grid, "boundary",
            x -> isapprox(x[1],0.0,atol=1e-10) || isapprox(x[1],1.0,atol=1e-10) ||
                 isapprox(x[2],0.0,atol=1e-10) || isapprox(x[2],1.0,atol=1e-10))

        dh = DofHandler(grid); add!(dh, :u, ip^3); add!(dh, :θ, ip^2); close!(dh)
        n_el   = ndofs_per_cell(dh)
        n_base = getnbasefunctions(ip)
        K = allocate_matrix(dh); f = zeros(ndofs(dh))
        asmb = start_assemble(K, zeros(ndofs(dh)))
        ke = zeros(n_el, n_el); re = zeros(n_el); fe = zeros(n_el)

        for cell in CellIterator(dh)
            fill!(ke, 0.0); fill!(re, 0.0); fill!(fe, 0.0)
            reinit!(scv, cell)
            x = getcoordinates(cell); u_e = zeros(n_el)
            tangent_RM_FD!(ke, scv, u_e, mat_h)
            assemble!(asmb, celldofs(cell), ke, re)
            for qp in 1:getnquadpoints(scv)
                ξ  = scv.qr.points[qp]; dΩ = scv.detJdV[qp]
                xp = sum(Ferrite.reference_shape_value(ip, ξ, I) * x[I] for I in 1:n_base)
                q  = q0 * sin(π*xp[1]) * sin(π*xp[2])
                for I in 1:n_base
                    fe[3I] += Ferrite.reference_shape_value(ip, ξ, I) * q * dΩ
                end
            end
            @views f[celldofs(cell)] .+= fe
        end

        dbc = ConstraintHandler(dh)
        add!(dbc, Dirichlet(:u, getnodeset(grid, "boundary"), x -> zeros(3), [1,2,3]))
        close!(dbc); Ferrite.update!(dbc, 0.0)
        apply!(K, f, dbc)
        u_sol = K \ f

        ph    = PointEvalHandler(grid, [Vec{3}((0.5, 0.5, 0.0))])
        return first(evaluate_at_points(ph, dh, u_sol, :u))[3]
    end

    # MITC9 convergence: use n=1,2,4 (solution essentially converges by n=4 for this
    # sinusoidal load; n=4→n=8 rates are not meaningful). Rates ≥ 1.5, <2% at n=4.
    ws_mitc = [ss_plate_center(n; use_mitc=true) for n in [1, 2, 4]]
    errors_mitc = abs.(ws_mitc .- w_nav)
    rates_mitc  = [log2(errors_mitc[i] / errors_mitc[i+1]) for i in 1:2]
    @test all(r -> r >= 1.5, rates_mitc)
    @test errors_mitc[end] / w_nav < 0.02

    # Anti-locking: at n=2, MITC9 must be strictly closer to the reference than
    # NoMITC, which suffers from shear locking.
    w_nomitc_2 = ss_plate_center(2; use_mitc=false)
    @test abs(ws_mitc[2] / w_nav - 1) < abs(w_nomitc_2 / w_nav - 1)
end


@testset "MITC4 unit element" begin
    mat = LinearElastic(1.0e6, 0.3, 0.01)
    ip  = Lagrange{RefQuadrilateral, 1}()
    qr  = QuadratureRule{RefQuadrilateral}(2)
    scv_mitc   = ShellCellValues(qr, ip, ip; mitc=MITC4)
    scv_nomitc = ShellCellValues(qr, ip, ip)
    reinit!(scv_mitc,   X_Q4_UNIT)
    reinit!(scv_nomitc, X_Q4_UNIT)
    n_dof = 20

    # 1. All tying-point shear strains are zero at the reference state.
    γ_k = FerriteShells.tying_shear_strains(scv_mitc.mitc, zeros(n_dof))
    @test all(v -> abs(v) ≤ 1e-14, γ_k)

    # 2. No-MITC explicit residual matches ForwardDiff gradient exactly.
    #    MITC4 explicit residual agrees to within the MITC-δγ approximation (~1%).
    Random.seed!(42)
    u_pert = zeros(n_dof)
    for I in 1:4
        u_pert[3I] = 1e-2 * sin(π * X_Q4_UNIT[I][1]) * sin(π * X_Q4_UNIT[I][2])
        u_pert[iφ(u_pert,I,1)] = 1e-3 * randn()
        u_pert[iφ(u_pert,I,2)] = 1e-3 * randn()
    end
    re_ex_nm = zeros(n_dof); bending_residuals_RM!(re_ex_nm, scv_nomitc, u_pert, mat)
    re_fd_nm = zeros(n_dof); residuals_RM_FD!(re_fd_nm, scv_nomitc, u_pert, mat)
    re_mem_nm = zeros(n_dof); membrane_residuals_RM!(re_mem_nm, scv_nomitc, u_pert, mat)
    @test norm(re_ex_nm .- (re_fd_nm .- re_mem_nm)) / norm(re_ex_nm) < 1e-10

    re_ex = zeros(n_dof); bending_residuals_RM!(re_ex, scv_mitc, u_pert, mat)
    re_fd = zeros(n_dof); residuals_RM_FD!(re_fd, scv_mitc, u_pert, mat)
    re_mem = zeros(n_dof); membrane_residuals_RM!(re_mem, scv_mitc, u_pert, mat)
    @test norm(re_ex .- (re_fd .- re_mem)) / norm(re_ex) < 1e-2

    # Zero state: residual is exactly zero.
    re_ex0 = zeros(n_dof); bending_residuals_RM!(re_ex0, scv_mitc, zeros(n_dof), mat)
    @test norm(re_ex0) ≤ 1e-14

    # 2b. Consistent MITC4 tangent: must match Jacobian of the explicit residual.
    ke_ex4  = zeros(n_dof, n_dof)
    bending_tangent_RM!(ke_ex4, scv_mitc, u_pert, mat)
    ke_jac4 = ForwardDiff.jacobian(u -> begin
        re = zeros(eltype(u), n_dof)
        bending_residuals_RM!(re, scv_mitc, u, mat)
        re
    end, u_pert)
    @test norm(ke_ex4 .- ke_jac4) / norm(ke_jac4) < 1e-3

    ke_ex40  = zeros(n_dof, n_dof)
    bending_tangent_RM!(ke_ex40, scv_mitc, zeros(n_dof), mat)
    ke_jac40 = ForwardDiff.jacobian(u -> begin
        re = zeros(eltype(u), n_dof)
        bending_residuals_RM!(re, scv_mitc, u, mat)
        re
    end, zeros(n_dof))
    @test norm(ke_ex40 .- ke_jac40) / norm(ke_jac40) < 1e-8

    # 3. Kirchhoff mode: u₃ = α·x·y, φ₁ = −α·y, φ₂ = −α·x (zero transverse shear).
    #    MITC4 and NoMITC must produce identical bending energy.
    α_kl = 1e-4
    u_kl = zeros(n_dof)
    for I in 1:4
        xI, yI = X_Q4_UNIT[I][1], X_Q4_UNIT[I][2]
        u_kl[3I] = α_kl * xI * yI
        u_kl[iφ(u_kl,I,1)] = -α_kl * yI
        u_kl[iφ(u_kl,I,2)] = -α_kl * xI
    end
    W_mitc   = FerriteShells.energy_RM(u_kl, scv_mitc,   mat)
    W_nomitc = FerriteShells.energy_RM(u_kl, scv_nomitc, mat)
    @test W_mitc ≈ W_nomitc rtol=1e-6
end

@testset "MITC4 anti-locking: thin SS plate h-convergence" begin
    E, ν, t = 1e4, 0.3, 0.01
    D     = E * t^3 / (12 * (1 - ν^2))
    κ_s   = 5/6
    G_sh  = E / (2 * (1 + ν))
    q0    = 1.0
    w_nav = q0 / (4 * π^4 * D) + q0 / (2 * κ_s * G_sh * t * π^2)

    function ss_plate_center_q4(n; use_mitc=false)
        ip  = Lagrange{RefQuadrilateral, 1}()
        qr  = QuadratureRule{RefQuadrilateral}(2)
        scv = ShellCellValues(qr, ip, ip; mitc = use_mitc ? MITC4 : nothing)
        mat_h = LinearElastic(E, ν, t)
        grid2d = generate_grid(Quadrilateral, (n, n),
                               Vec{2}((0.0, 0.0)), Vec{2}((1.0, 1.0)))
        grid = shell_grid(grid2d)
        addnodeset!(grid, "boundary",
            x -> isapprox(x[1],0.0,atol=1e-10) || isapprox(x[1],1.0,atol=1e-10) ||
                 isapprox(x[2],0.0,atol=1e-10) || isapprox(x[2],1.0,atol=1e-10))
        dh = DofHandler(grid); add!(dh, :u, ip^3); add!(dh, :θ, ip^2); close!(dh)
        n_el   = ndofs_per_cell(dh)
        n_base = getnbasefunctions(ip)
        K = allocate_matrix(dh); f = zeros(ndofs(dh))
        asmb = start_assemble(K, zeros(ndofs(dh)))
        ke = zeros(n_el, n_el); re = zeros(n_el); fe = zeros(n_el)
        for cell in CellIterator(dh)
            fill!(ke, 0.0); fill!(re, 0.0); fill!(fe, 0.0)
            reinit!(scv, cell)
            x = getcoordinates(cell); u_e = zeros(n_el)
            tangent_RM_FD!(ke, scv, u_e, mat_h)
            assemble!(asmb, celldofs(cell), ke, re)
            for qp in 1:getnquadpoints(scv)
                ξ  = scv.qr.points[qp]; dΩ = scv.detJdV[qp]
                xp = sum(Ferrite.reference_shape_value(ip, ξ, I) * x[I] for I in 1:n_base)
                q  = q0 * sin(π*xp[1]) * sin(π*xp[2])
                for I in 1:n_base
                    fe[3I] += Ferrite.reference_shape_value(ip, ξ, I) * q * dΩ
                end
            end
            @views f[celldofs(cell)] .+= fe
        end
        dbc = ConstraintHandler(dh)
        add!(dbc, Dirichlet(:u, getnodeset(grid, "boundary"), x -> zeros(3), [1,2,3]))
        close!(dbc); Ferrite.update!(dbc, 0.0)
        apply!(K, f, dbc)
        u_sol = K \ f
        ph = PointEvalHandler(grid, [Vec{3}((0.5, 0.5, 0.0))])
        return first(evaluate_at_points(ph, dh, u_sol, :u))[3]
    end

    # MITC4 convergence: n=2,4,8. Rates ≥ 1.5, error < 5% at n=8.
    ws_mitc = [ss_plate_center_q4(n; use_mitc=true) for n in [2, 4, 8]]
    errors_mitc = abs.(ws_mitc .- w_nav)
    rates_mitc  = [log2(errors_mitc[i] / errors_mitc[i+1]) for i in 1:2]
    @test all(r -> r >= 1.5, rates_mitc)
    @test errors_mitc[end] / w_nav < 0.05

    # Anti-locking: MITC4 at n=4 must be strictly closer to reference than no-MITC Q4.
    w_nomitc_4 = ss_plate_center_q4(4; use_mitc=false)
    @test abs(ws_mitc[2] / w_nav - 1) < abs(w_nomitc_4 / w_nav - 1)
end

@testset "MITC locking-free convergence: t/L sweep" begin
    # Simply-supported square plate [0,1]² under sinusoidal load q₀·sin(πx)·sin(πy).
    # Metric: L2 norm of the transverse displacement error against the Navier exact field
    #   w_exact(x,y) = W·sin(πx)·sin(πy),  W = q₀/(4π⁴D) + q₀/(2κGtπ²).
    # Using L2 rather than the center value avoids the super-convergence artefact (the
    # sinusoidal mode lies in the Q9 polynomial space, making the center deflection
    # converge to floating-point noise by n=8 for t/L=0.01).
    #
    # MITC9 convergence rates at t/L=0.001 (4 mesh levels, 3 rates): ≈ 3.0 (optimal for Q9).
    # MITC4 convergence rates at t/L=0.01 and 0.001 (4 mesh levels, 3 rates): ≈ 2.0 (optimal for Q4).
    # Without MITC, rates collapse to ≈ 0 for thin plates (locked stiffness, solution ≈ 0).
    E, ν, q0 = 1e4, 0.3, 1.0

    navier_ref(t) = let D = E*t^3 / (12*(1-ν^2)), G = E / (2*(1+ν))
        q0 / (4*π^4*D) + q0 / (2*(5/6)*G*t*π^2)
    end

    function ss_plate_l2err(n, t, ::Type{CT}, ip, qr; mitc_type=nothing) where CT
        W   = navier_ref(t)
        scv = ShellCellValues(qr, ip, ip; mitc=mitc_type)
        mat = LinearElastic(E, ν, t)
        n_base = getnbasefunctions(ip)
        grid = shell_grid(generate_grid(CT, (n, n), Vec{2}((0.,0.)), Vec{2}((1.,1.))))
        addnodeset!(grid, "boundary",
            x -> isapprox(x[1],0.,atol=1e-10) || isapprox(x[1],1.,atol=1e-10) ||
                 isapprox(x[2],0.,atol=1e-10) || isapprox(x[2],1.,atol=1e-10))
        dh = DofHandler(grid); add!(dh, :u, ip^3); add!(dh, :θ, ip^2); close!(dh)
        K = allocate_matrix(dh); f = zeros(ndofs(dh))
        asmb = start_assemble(K, zeros(ndofs(dh)))
        ke = zeros(5n_base, 5n_base); re = zeros(5n_base); fe = zeros(5n_base)
        for cell in CellIterator(dh)
            fill!(ke, 0.); fill!(re, 0.); fill!(fe, 0.)
            reinit!(scv, cell)
            x   = getcoordinates(cell); u_e = zeros(5n_base)
            tangent_RM_FD!(ke, scv, u_e, mat)
            assemble!(asmb, celldofs(cell), ke, re)
            for qp in 1:getnquadpoints(scv)
                ξ = scv.qr.points[qp]; dΩ = scv.detJdV[qp]
                xp = sum(Ferrite.reference_shape_value(ip, ξ, I) * x[I] for I in 1:n_base)
                q  = q0 * sin(π*xp[1]) * sin(π*xp[2])
                for I in 1:n_base
                    fe[3I] += Ferrite.reference_shape_value(ip, ξ, I) * q * dΩ
                end
            end
            @views f[celldofs(cell)] .+= fe
        end
        dbc = ConstraintHandler(dh)
        add!(dbc, Dirichlet(:u, getnodeset(grid, "boundary"), x -> zeros(3), [1,2,3]))
        close!(dbc); Ferrite.update!(dbc, 0.0); apply!(K, f, dbc)
        u_sol = K \ f
        err_sq = 0.0
        for cell in CellIterator(dh)
            reinit!(scv, cell)
            x   = getcoordinates(cell)
            u_e = u_sol[celldofs(cell)]
            for qp in 1:getnquadpoints(scv)
                dΩ  = scv.detJdV[qp]
                xp  = Ferrite.spatial_coordinate(scv, qp, x)
                w_h = Ferrite.function_value(scv, qp, u_e)[3]
                err_sq += (w_h - W * sin(π*xp[1]) * sin(π*xp[2]))^2 * dΩ
            end
        end
        sqrt(err_sq)
    end

    # MITC9 (Q9, n=2,4,8,16): rates ≥ 2.5 at t/L=0.001.
    # At t/L=0.01 MITC9 reaches near-machine-precision error by n=8 (the element is
    # that accurate), so only the anti-locking comparison is checked there.
    let ip9 = Lagrange{RefQuadrilateral,2}(), qr9 = QuadratureRule{RefQuadrilateral}(4)
        errs_mitc = [ss_plate_l2err(n, 0.001, QuadraticQuadrilateral, ip9, qr9; mitc_type=MITC9) for n in [2, 4, 8, 16]]
        rates_mitc = [log2(errs_mitc[i] / errs_mitc[i+1]) for i in 1:3]
        @test all(r -> r >= 2.5, rates_mitc)

        for t in [0.01, 0.001]
            err_mitc   = ss_plate_l2err(4, t, QuadraticQuadrilateral, ip9, qr9; mitc_type=MITC9)
            err_nomitc = ss_plate_l2err(4, t, QuadraticQuadrilateral, ip9, qr9)
            @test err_mitc < err_nomitc / 5    # MITC9 must be at least 5× more accurate
        end
    end

    # MITC4 (Q4, n=4,8,16,32): rates ≥ 1.5 for both t/L=0.01 and t/L=0.001.
    # No-MITC Q4 is almost entirely locked (error ≈ solution magnitude) for both thicknesses.
    let ip4 = Lagrange{RefQuadrilateral,1}(), qr4 = QuadratureRule{RefQuadrilateral}(3)
        for t in [0.01, 0.001]
            errs_mitc   = [ss_plate_l2err(n, t, Quadrilateral, ip4, qr4; mitc_type=MITC4) for n in [4, 8, 16, 32]]
            errs_nomitc = [ss_plate_l2err(n, t, Quadrilateral, ip4, qr4) for n in [4, 8, 16, 32]]
            rates_mitc  = [log2(errs_mitc[i] / errs_mitc[i+1]) for i in 1:3]
            @test all(r -> r >= 1.5, rates_mitc)
            @test errs_mitc[end] < errs_nomitc[end] / 5   # MITC4 at least 5× more accurate at finest mesh
        end
    end
end

@testset "MITC tying reference director: mixed geometry/shape interpolation" begin
    # `reinit!(mitc, ...)` gets the nodal frames sized to `ip_shape` (n_shape entries) but the
    # coordinates sized to `ip_geo` (n_geo entries). The reference director at the tying points
    # must therefore be interpolated with `ip_shape` over `1:N` (the frames), and the tangent
    # `A_α` with `ip_geo` over `1:n_geo` (the coordinates), which is exactly what
    # `tying_shear_strains` combines with the current director.
    mat  = LinearElastic(1.0e6, 0.3, 0.01)
    surf = n -> (n.x[1], n.x[2], 0.25 * n.x[1]^2 - 0.15 * n.x[2]^2)
    grid = shell_grid(generate_grid(QuadraticQuadrilateral, (2, 2)); map = surf)
    ip1  = Lagrange{RefQuadrilateral, 1}()
    ip2  = Lagrange{RefQuadrilateral, 2}()
    # subparametric (n_geo = 4 < n_shape = 9) and superparametric (n_geo = 9 > n_shape = 4)
    for (ip_geo, ip_shape, mitc) in ((ip1, ip2, MITC9), (ip2, ip1, MITC4))
        nf    = NodeFrames(grid, ip_geo)
        scv   = ShellCellValues(QuadratureRule{RefQuadrilateral}(3), ip_geo, ip_shape; mitc)
        n_dof = 5 * getnbasefunctions(ip_shape)
        u0    = zeros(n_dof)
        for cell in CellIterator(grid)
            reinit!(scv, cell, nf)
            x = getcoordinates(cell)
            for (k, ξ_k) in enumerate(scv.mitc.ξ_tie)
                α = scv.mitc.α_tie[k]
                A = sum(x[i] * Ferrite.reference_shape_gradient(ip_geo, ξ_k, i)[α] for i in 1:getnbasefunctions(ip_geo))
                @test FerriteShells.tying_tangent(scv.mitc, k) ≈ A rtol=1e-14
                d₀ = sum(Ferrite.reference_shape_value(ip_shape, ξ_k, I) * scv.G₃_elem[I] for I in 1:getnbasefunctions(ip_shape))
                @test FerriteShells.tying_reference_director(scv.mitc, k) ≈ d₀ rtol=1e-14
            end
            γ_k = FerriteShells.tying_shear_strains(scv.mitc, u0)
            @test all(v -> abs(v) ≤ 1e-14, γ_k)
            re = zeros(n_dof); bending_residuals_RM!(re, scv, u0, mat)
            @test norm(re) ≤ 1.0e-11
        end
    end

    # The node count of the tying scheme and of `ip_shape` must agree — `N_tie` is indexed
    # alongside the per-node frames, which are sized N.
    @test_throws ArgumentError MITC9(ip1, QuadratureRule{RefQuadrilateral}(3))
    @test_throws ArgumentError MITC3(Lagrange{RefTriangle, 2}(), QuadratureRule{RefTriangle}(3))
end

@testset "MITC tying reference director on curved elements" begin
    # The tying strain builds the current director at ξ_k by interpolating the nodal
    # Rodrigues directors, Σ N_I(ξ_k) d_I — which is not a unit vector. Its reference
    # must be the same field at u = 0, Σ N_I(ξ_k) G₃_I. Subtracting the *normalized*
    # director instead left γ_α(0) = (A_α·d₀)(1 − 1/‖d₀‖) at every tying point, nonzero
    # whenever the nodal frames are not all parallel — so centroid frames hid it and
    # `NodeFrames` on any curved mesh exposed it (measured ‖re(0)‖ ≈ 0.54).
    mat = LinearElastic(1.0e6, 0.3, 0.01)
    surf = n -> (n.x[1], n.x[2], 0.25 * n.x[1]^2 - 0.15 * n.x[2]^2)
    cases = ((Quadrilateral,          RefQuadrilateral, 1, MITC4),
             (QuadraticQuadrilateral, RefQuadrilateral, 2, MITC9))
    for (primitive, refshape, order, mitc) in cases
        grid = shell_grid(generate_grid(primitive, (3, 3)); map = surf)
        ip   = Lagrange{refshape, order}()
        nf   = NodeFrames(grid, ip)
        scv  = ShellCellValues(QuadratureRule{refshape}(order + 1), ip, ip; mitc)
        dh   = DofHandler(grid); add!(dh, :u, ip^3); add!(dh, :θ, ip^2); close!(dh)
        n_dof = 5 * getnbasefunctions(ip)
        u0    = zeros(n_dof)
        for cell in CellIterator(dh)
            # Per-node frames: the case the normalization error showed up in.
            reinit!(scv, cell, nf)
            γ_k = FerriteShells.tying_shear_strains(scv.mitc, u0)
            @test all(v -> abs(v) ≤ 1e-14, γ_k)
            re = zeros(n_dof); bending_residuals_RM!(re, scv, u0, mat)
            @test norm(re) ≤ 1.0e-11
            # Centroid frames stay zero too (all nodal frames parallel ⇒ ‖d₀‖ = 1).
            reinit!(scv, cell)
            γ_k = FerriteShells.tying_shear_strains(scv.mitc, u0)
            @test all(v -> abs(v) ≤ 1e-14, γ_k)
        end
    end

    # The corrected reference is still the exact gradient of the energy: residual and
    # consistent tangent must match ForwardDiff on a curved element with node frames.
    grid = shell_grid(generate_grid(Quadrilateral, (2, 2)); map = surf)
    ip   = Lagrange{RefQuadrilateral, 1}()
    nf   = NodeFrames(grid, ip)
    scv  = ShellCellValues(QuadratureRule{RefQuadrilateral}(2), ip, ip; mitc = MITC4)
    dh   = DofHandler(grid); add!(dh, :u, ip^3); add!(dh, :θ, ip^2); close!(dh)
    mat  = LinearElastic(1.0e6, 0.3, 0.01)
    Random.seed!(11)
    u_pert = 1e-2 .* randn(20)
    reinit!(scv, first(CellIterator(dh)), nf)
    re_ex  = zeros(20); bending_residuals_RM!(re_ex, scv, u_pert, mat)
    re_fd  = zeros(20); residuals_RM_FD!(re_fd, scv, u_pert, mat)
    re_mem = zeros(20); membrane_residuals_RM!(re_mem, scv, u_pert, mat)
    @test norm(re_ex .- (re_fd .- re_mem)) / norm(re_ex) < 1e-10
    ke_ex = zeros(20, 20); bending_tangent_RM!(ke_ex, scv, u_pert, mat)
    ke_jac = ForwardDiff.jacobian(u -> begin
        re = zeros(eltype(u), 20)
        bending_residuals_RM!(re, scv, u, mat)
        re
    end, u_pert)
    @test norm(ke_ex .- ke_jac) / norm(ke_jac) < 1e-8
end
