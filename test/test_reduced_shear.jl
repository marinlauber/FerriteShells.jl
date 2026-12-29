# Selective reduced integration of the transverse shear (ReducedShear)
const SRI_CASES = (
    # (ip, element rule, shear rule, MITC scheme, zero modes of one flat free element)
    (Lagrange{RefQuadrilateral,1}(), QuadratureRule{RefQuadrilateral}(2), QuadratureRule{RefQuadrilateral}(1), MITC4,  8),
    (Lagrange{RefQuadrilateral,2}(), QuadratureRule{RefQuadrilateral}(3), QuadratureRule{RefQuadrilateral}(2), MITC9,  7),
    (Lagrange{RefTriangle,2}(),      QuadratureRule{RefTriangle}(4),      QuadratureRule{RefTriangle}(2),      MITC6a, 6),
)
sri_affine(ξ) = Vec{3}((1.3ξ[1] + 0.3ξ[2], 0.9ξ[2], 0.0))
sri_curved(ξ) = Vec{3}((1.3ξ[1] + 0.3ξ[2] + 0.15ξ[1]*ξ[2], 0.9ξ[2], 0.2ξ[1]^2 + 0.1ξ[1]*ξ[2]))
sri_coords(ip, f) = [f(ξ) for ξ in Ferrite.reference_coordinates(ip)]

@testset "ReducedShear interpolation" begin
    for (_, qr, qs, _, _) in SRI_CASES
        conds, basis = FerriteShells.tying_conditions(ReducedShear(qs))
        ξ_tie, α_tie, h = FerriteShells.tying_weights(qr, conds, basis)
        @test length(ξ_tie) == 2length(qs.points)
        for P in basis
            γ = [P(ξ_tie[k])[α_tie[k]] for k in eachindex(ξ_tie)]
            for q in eachindex(qr.weights)
                @test sum(h[q,:] .* γ) ≈ P(qr.points[q]) atol=1e-12
            end
        end
        # the two components are never mixed
        @test all(iszero, getindex.(h[:, α_tie .== 2], 1))
        @test all(iszero, getindex.(h[:, α_tie .== 1], 2))
    end
    # no unisolvent polynomial space for these point counts
    ip = Lagrange{RefTriangle,2}()
    @test_throws ArgumentError ShellCellValues(QuadratureRule{RefTriangle}(4), ip, ip; shear=QuadratureRule{RefTriangle}(3))
    @test_throws ArgumentError FerriteShells.shear_monomials(QuadratureRule{RefQuadrilateral}(1), 3)
end

@testset "shear keyword" begin
    ip, qr, qs = SRI_CASES[2]
    a = ShellCellValues(qr, ip, ip; shear=qs)
    b = ShellCellValues(qr, ip, ip; shear=ReducedShear(qs))
    @test a.shear isa TiedShear{9,8}
    @test a.shear.h_tie == b.shear.h_tie
    @test ShellCellValues(qr, ip, ip).shear isa FullShear
    # deprecated spelling
    old = @test_deprecated ShellCellValues(qr, ip, ip; mitc=MITC9)
    @test old.shear.h_tie == ShellCellValues(qr, ip, ip; shear=MITC9).shear.h_tie
    @test_throws ArgumentError ShellCellValues(qr, ip, ip; shear=MITC9, mitc=MITC9)
end

@testset "ReducedShear equals selective reduced integration on affine elements" begin
    mat = LinearElastic(1e3, 0.3, 0.05)
    # transverse shear energy integrated with the rule of `scv`
    shear_energy(scv, u) = sum(1:getnquadpoints(scv)) do q
        _, _, γ = shell_strains(scv, q, u)
        Cs = FerriteShells.shear_stiffness(mat, scv.A_metric[q], scv.A_metric[q])
        0.5 * (γ ⋅ Cs ⋅ γ) * scv.detJdV[q]
    end
    for (ip, qr, qs, _, _) in SRI_CASES
        x = sri_coords(ip, sri_affine)
        projected = ShellCellValues(qr, ip, ip; shear=qs); reinit!(projected, x)
        classical = ShellCellValues(qs, ip, ip);           reinit!(classical, x)
        u = 0.05 .* randn(MersenneTwister(1), 5getnbasefunctions(ip))
        @test shear_energy(projected, u) ≈ shear_energy(classical, u) rtol=1e-12
    end
end

@testset "ReducedShear explicit kernels match ForwardDiff" begin
    # LinearElastic on every element, and the shear-coupled Hyperelastic section on the Q9
    le = LinearElastic(1e3, 0.3, 0.05); he = Hyperelastic(C -> 40.0 * (tr(C) - 3), 0.1)
    for ((ip, qr, qs, _, _), mat) in ((SRI_CASES[1], le), (SRI_CASES[2], le), (SRI_CASES[3], le), (SRI_CASES[2], he))
        scv = ShellCellValues(qr, ip, ip; shear=qs); reinit!(scv, sri_coords(ip, sri_curved))
        n = 5getnbasefunctions(ip)
        # stress-free curved reference
        r0 = zeros(n); residuals_RM!(r0, scv, zeros(n), mat)
        @test norm(r0) < 1e-10
        u  = 0.05 .* randn(MersenneTwister(1), n)
        re = zeros(n); ke = zeros(n, n); residuals_and_tangent_RM!(ke, re, scv, u, mat)
        @test re ≈ rm_residual(scv, u, mat) rtol=1e-10
        @test ke ≈ rm_tangent(scv, u, mat)  rtol=1e-10
        @test ke ≈ rm_fd_tangent(scv, u, mat) rtol=1e-5
    end
end

@testset "ReducedShear zero-energy modes" begin
    # Pins the documented hourglass modes: 6 rigid-body modes, plus the spurious ones.
    mat = LinearElastic(1e3, 0.3, 0.05)
    function zero_modes(ip, qr, shear)
        scv = ShellCellValues(qr, ip, ip; shear); reinit!(scv, sri_coords(ip, sri_affine))
        n = 5getnbasefunctions(ip); ke = zeros(n, n)
        tangent_RM!(ke, scv, zeros(n), mat)
        λ = eigvals(Symmetric(ke))
        count(<(1e-9 * maximum(λ)), abs.(λ))
    end
    for (ip, qr, qs, mitc, n_zero) in SRI_CASES
        @test zero_modes(ip, qr, qs)   == n_zero
        @test zero_modes(ip, qr, mitc) == 6
    end
end

@testset "ReducedShear anti-locking: thin clamped plate" begin
    # Clamped unit square plate under uniform pressure, w_c = 0.00126532 q L⁴/D (Kirchhoff,
    # Timoshenko & Woinowsky-Krieger). Clamping the edges removes the hourglass modes.
    E, ν, t = 1e4, 0.3, 1e-3
    w_ref = 0.00126532 * 12 * (1 - ν^2) / (E * t^3)
    function center_deflection(cell, ip, qr, shear, n)
        grid = shell_grid(generate_grid(cell, (n, n), Vec{2}((0.0, 0.0)), Vec{2}((1.0, 1.0))))
        dh = DofHandler(grid); add!(dh, :u, ip^3); add!(dh, :θ, ip^2); close!(dh)
        scv = ShellCellValues(qr, ip, ip; shear); mat = LinearElastic(E, ν, t)
        n_e = ndofs_per_cell(dh); ke = zeros(n_e, n_e); fe = zeros(n_e)
        K = allocate_matrix(dh); f = zeros(ndofs(dh)); asm = start_assemble(K, f)
        for c in CellIterator(dh)
            reinit!(scv, c); fill!(ke, 0.0); fill!(fe, 0.0)
            tangent_RM!(ke, scv, zeros(n_e), mat)
            for q in 1:getnquadpoints(scv), I in 1:getnbasefunctions(ip)
                fe[3I] += scv.N[I, q] * scv.detJdV[q]
            end
            assemble!(asm, celldofs(c), ke, fe)
        end
        ch = ConstraintHandler(dh)
        edges = union((getfacetset(grid, s) for s in ("left", "right", "top", "bottom"))...)
        add!(ch, Dirichlet(:u, edges, x -> zeros(3), [1, 2, 3]))
        add!(ch, Dirichlet(:θ, edges, x -> zeros(2), [1, 2]))
        close!(ch); apply!(K, f, ch)
        ph = PointEvalHandler(grid, [Vec{3}((0.5, 0.5, 0.0))])
        first(evaluate_at_points(ph, dh, K \ f, :u))[3]
    end
    cells = (Quadrilateral, QuadraticQuadrilateral, QuadraticTriangle)
    for (cell, (ip, qr, qs, mitc, _), n) in zip(cells, SRI_CASES, (16, 8, 8))
        err(shear) = abs(center_deflection(cell, ip, qr, shear, n) / w_ref - 1)
        e_red, e_mitc, e_full = err(qs), err(mitc), err(nothing)
        @test e_mitc < 0.02
        @test e_red < e_full
        # Q4 and Q9 are locking-free; the T6 with 3 shear points still locks, as documented
        cell === QuadraticTriangle ? (@test e_red > 0.1) : (@test e_red < 0.02)
    end
end
