# In-plane (membrane) strain tying of the 9-node quadrilateral: `membrane = MITC9`
const IP_MT = Lagrange{RefQuadrilateral,2}()
make_mt_scv(; kw...) = ShellCellValues(QuadratureRule{RefQuadrilateral}(3), IP_MT, IP_MT; shear=MITC9, membrane=MITC9, kw...)
mt_coords(f) = [f(ξ) for ξ in Ferrite.reference_coordinates(IP_MT)]
mt_curved(ξ) = Vec{3}((1.3ξ[1] + 0.3ξ[2] + 0.15ξ[1]*ξ[2], 0.9ξ[2], 0.2ξ[1]^2 + 0.1ξ[1]*ξ[2]))
mt_flat(ξ)   = Vec{3}((1.3ξ[1] + 0.3ξ[2] + 0.15ξ[1]*ξ[2], 0.9ξ[2] - 0.1ξ[1]*ξ[2], 0.0))   # straight-sided

@testset "membrane keyword" begin
    qr = QuadratureRule{RefQuadrilateral}(3)
    @test ShellCellValues(qr, IP_MT, IP_MT).membrane isa FullMembrane
    @test ShellCellValues(qr, IP_MT, IP_MT; shear=MITC9).membrane isa FullMembrane   # opt-in
    scv = make_mt_scv()
    @test scv.membrane isa TiedMembrane{9,16}
    ip4 = Lagrange{RefQuadrilateral,1}()
    @test_throws ArgumentError ShellCellValues(qr, ip4, ip4; membrane=MITC4)
    # a copy owns its reinit! buffers
    reinit!(scv, mt_coords(mt_curved)); A₁ = copy(scv.membrane.A₁_tie)
    reinit!(copy(scv), mt_coords(mt_flat))
    @test scv.membrane.A₁_tie == A₁
end

@testset "membrane assumed-strain interpolation" begin
    qr = QuadratureRule{RefQuadrilateral}(3)
    conds, basis = FerriteShells.membrane_tying_conditions(MITC9)
    ξ_tie, α_tie, h = FerriteShells.tying_weights(qr, conds, basis)
    @test [count(==(α), α_tie) for α in 1:3] == [6, 4, 6]
    for P in basis, q in eachindex(qr.weights)
        @test sum(h[q,k] * P(ξ_tie[k]).data[α_tie[k]] for k in eachindex(ξ_tie)) ≈ P(qr.points[q]) atol=1e-12
    end
end

@testset "tied membrane strain: constant strain and rigid motion" begin
    scv = make_mt_scv(); plain = ShellCellValues(scv.qr, IP_MT, IP_MT; shear=MITC9)
    # constant in-plane displacement gradient on a distorted straight-sided element: the
    # covariant strain lies in the assumed space, so tying must not change it (patch test)
    X = mt_coords(mt_flat); H = Tensor{2,3}((0.01, 0.004, 0., -0.003, 0.02, 0., 0., 0., 0.))
    u = zeros(45); for I in 1:9; u[3I-2:3I] .= H ⋅ X[I]; end
    reinit!(scv, X); reinit!(plain, X)
    for q in 1:getnquadpoints(scv)
        @test shell_strains(scv, q, u)[1] ≈ shell_strains(plain, q, u)[1] atol=1e-14
    end
    # finite rotation of a curved element
    X = mt_coords(mt_curved); reinit!(scv, X)
    for I in 1:9; u[3I-2:3I] .= R(0.7) ⋅ X[I] - X[I]; end
    for q in 1:getnquadpoints(scv)
        @test norm(shell_strains(scv, q, u)[1]) < 1e-14
    end
end

@testset "tied membrane kernels are the derivatives of the energy" begin
    le = LinearElastic(1e3, 0.3, 0.05); he = Hyperelastic(C -> 40.0 * (tr(C) - 3), 0.1)
    scv = make_mt_scv(); reinit!(scv, mt_coords(mt_curved))
    u = 0.05 .* randn(MersenneTwister(1), 45)
    for mat in (le, he)
        r0 = zeros(45); residuals_RM!(r0, scv, zeros(45), mat)
        @test norm(r0) < 1e-10
        re = zeros(45); ke = zeros(45, 45); residuals_and_tangent_RM!(ke, re, scv, u, mat)
        @test re ≈ rm_residual(scv, u, mat) rtol=1e-10
        @test ke ≈ rm_tangent(scv, u, mat)  rtol=1e-10
        @test ke ≈ rm_fd_tangent(scv, u, mat) rtol=1e-5
        # split kernels
        rs = zeros(45); membrane_residuals!(rs, scv, u, mat); bending_residuals_RM!(rs, scv, u, mat)
        ks = zeros(45, 45); membrane_tangent!(ks, scv, u, mat); bending_tangent_RM!(ks, scv, u, mat)
        @test rs ≈ re rtol=1e-10
        @test ks ≈ ke rtol=1e-10
        # membrane kernels alone, as Kirchhoff–Love uses them
        v = u[1:27]
        @test kl_tangent(scv, v, mat) ≈ kl_fd_tangent(scv, v, mat) rtol=1e-5
    end
    # different geometry and shape interpolations
    ip1 = Lagrange{RefQuadrilateral,1}()
    sub = ShellCellValues(QuadratureRule{RefQuadrilateral}(3), ip1, IP_MT; shear=MITC9, membrane=MITC9)
    reinit!(sub, mt_coords(mt_curved)[1:4])
    @test norm(shell_strains(sub, 1, zeros(45))[1]) < 1e-14
    ke = zeros(45, 45); tangent_RM!(ke, sub, u, le)
    @test ke ≈ rm_tangent(sub, u, le) rtol=1e-10
end

@testset "tied membrane adds no zero-energy modes" begin
    scv = make_mt_scv(); mat = LinearElastic(1e3, 0.3, 0.05)
    for f in (mt_flat, mt_curved, ξ -> Vec{3}((ξ[1], ξ[2], 0.0)))
        reinit!(scv, mt_coords(f)); ke = zeros(45, 45); tangent_RM!(ke, scv, zeros(45), mat)
        λ = eigvals(Symmetric(ke))
        @test count(<(1e-9 * maximum(λ)), abs.(λ)) == 6
    end
end
