using FerriteShells
using LinearAlgebra
using Random
using Test

@testset "function_value on ShellCellValues" begin
    ip  = Lagrange{RefQuadrilateral, 2}()
    qr  = QuadratureRule{RefQuadrilateral}(3)
    scv = ShellCellValues(qr, ip, ip)
    x   = [Vec{3}((0.0,0.0,0.0)), Vec{3}((1.0,0.0,0.0)), Vec{3}((1.0,1.0,0.0)),
           Vec{3}((0.0,1.0,0.0)), Vec{3}((0.5,0.0,0.0)), Vec{3}((1.0,0.5,0.0)),
           Vec{3}((0.5,1.0,0.0)), Vec{3}((0.0,0.5,0.0)), Vec{3}((0.5,0.5,0.0))]
    reinit!(scv, x)
    n = getnbasefunctions(scv.ip_shape)

    # zero displacement → zero function value (all DOF layouts)
    for stride in (3, 5)
        u_zero = zeros(stride * n)
        for qp in 1:getnquadpoints(scv)
            @test norm(Ferrite.function_value(scv, qp, u_zero)) == 0.0
        end
    end

    # KL layout: result matches manual sum N_I * u_I
    Random.seed!(42)
    u_kl = randn(3n)
    for qp in 1:getnquadpoints(scv)
        v_manual = sum(scv.N[I,qp] * Vec{3}((u_kl[3I-2], u_kl[3I-1], u_kl[3I])) for I in 1:n)
        @test norm(Ferrite.function_value(scv, qp, u_kl) - v_manual) < 1e-14
    end

    # RM layout: rotation DOFs (4th and 5th) are ignored, displacements match
    u_rm = randn(5n)
    for qp in 1:getnquadpoints(scv)
        v_manual = sum(scv.N[I,qp] * Vec{3}((u_rm[3I-2], u_rm[3I-1], u_rm[3I])) for I in 1:n)
        @test norm(Ferrite.function_value(scv, qp, u_rm) - v_manual) < 1e-14
    end

    # RM: perturbing rotation DOFs alone must not change function_value
    u_rm2 = copy(u_rm)
    for I in 1:n; u_rm2[iφ(u_rm2,I,1)] += 1.0; u_rm2[iφ(u_rm2,I,2)] -= 1.0; end
    for qp in 1:getnquadpoints(scv)
        @test norm(Ferrite.function_value(scv, qp, u_rm) - Ferrite.function_value(scv, qp, u_rm2)) < 1e-14
    end

    # `:θ` added first puts `:u` at 2n+1:5n; a ShellCellValues built with `dofs = sdh` reads it there
    grid_sw = shell_grid(generate_grid(QuadraticQuadrilateral, (1, 1)))
    dh_sw   = DofHandler(grid_sw); add!(dh_sw, :θ, ip^2); add!(dh_sw, :u, ip^3); close!(dh_sw)
    scv_sw  = ShellCellValues(qr, ip, ip; dofs = dh_sw)
    @test scv_sw.ru == 2n+1:5n && scv_sw.rθ == 1:2n
    reinit!(scv_sw, x)
    u_sw = vcat(randn(2n), u_rm[1:3n])
    for qp in 1:getnquadpoints(scv)
        @test Ferrite.function_value(scv_sw, qp, u_sw) ≈ Ferrite.function_value(scv, qp, u_rm)
        @test Ferrite.function_gradient(scv_sw, qp, u_sw) ≈ Ferrite.function_gradient(scv, qp, u_rm)
    end

    # Partition of unity: interpolating node coords recovers position (KL layout)
    u_pos = vcat([collect(Tuple(xi)) for xi in x]...)
    for qp in 1:getnquadpoints(scv)
        x_interp = Ferrite.function_value(scv, qp, u_pos)
        x_manual = sum(scv.N[I,qp] * x[I] for I in 1:n)
        @test norm(x_interp - x_manual) < 1e-14
    end
end

@testset "function_gradient on ShellCellValues" begin
    ip  = Lagrange{RefQuadrilateral, 2}()
    qr  = QuadratureRule{RefQuadrilateral}(3)
    scv = ShellCellValues(qr, ip, ip)
    x9  = [Vec{3}((0.0,0.0,0.0)), Vec{3}((1.0,0.0,0.0)), Vec{3}((1.0,1.0,0.0)),
           Vec{3}((0.0,1.0,0.0)), Vec{3}((0.5,0.0,0.0)), Vec{3}((1.0,0.5,0.0)),
           Vec{3}((0.5,1.0,0.0)), Vec{3}((0.0,0.5,0.0)), Vec{3}((0.5,0.5,0.0))]
    reinit!(scv, x9)
    n = getnbasefunctions(scv.ip_shape)

    # zero displacement → zero gradient (KL and RM)
    for stride in (3, 5)
        u_zero = zeros(stride * n)
        for qp in 1:getnquadpoints(scv)
            @test norm(Ferrite.function_gradient(scv, qp, u_zero)) == 0.0
        end
    end

    # pure translation (u = const) → zero gradient (partition of unity: Σ ∂N_I/∂ξ = 0)
    # (KL: 3n dofs; RM: 5n dofs with `:u` first, so the displacement of node I is at 3I-2:3I
    # either way; the rotation block is filled too, it must not contribute)
    for ndof_node in (3, 5)
        u_trans = ndof_node == 5 ? [zeros(3n); randn(2n)] : zeros(3n)
        for I in 1:n; u_trans[3I-2:3I] .= [1.3, -0.7, 2.1]; end
        for qp in 1:getnquadpoints(scv)
            @test norm(Ferrite.function_gradient(scv, qp, u_trans)) < 1e-13
        end
    end

    # matches manual sum Σ u_I ⊗ [∂N_I/∂ξ₁, ∂N_I/∂ξ₂, 0]
    # Note: this is the parametric gradient (∂u/∂ξ), not the physical gradient (∂u/∂X).
    # For computing the surface deformation gradient F = I + ∂u/∂ξ, this is the intended quantity.
    Random.seed!(7)
    u_kl = randn(3n)
    for qp in 1:getnquadpoints(scv)
        ∇u_manual = sum(Vec{3}((u_kl[3I-2], u_kl[3I-1], u_kl[3I])) ⊗
                        Vec{3}((scv.dNdξ[I,qp][1], scv.dNdξ[I,qp][2], 0.0)) for I in 1:n)
        @test norm(Ferrite.function_gradient(scv, qp, u_kl) - ∇u_manual) < 1e-14
    end

    # RM: rotation DOFs have no effect on the displacement gradient
    u_rm  = randn(5n); u_rm2 = copy(u_rm)
    for I in 1:n; u_rm2[iφ(u_rm2,I,1)] += 1.0; u_rm2[iφ(u_rm2,I,2)] -= 1.0; end
    for qp in 1:getnquadpoints(scv)
        @test norm(Ferrite.function_gradient(scv, qp, u_rm) -
                   Ferrite.function_gradient(scv, qp, u_rm2)) < 1e-14
    end

    # F = I + ∇u is identity at zero displacement: det(F) = 1, F = I₃
    u_zero5 = zeros(5n)
    for qp in 1:getnquadpoints(scv)
        ∇u = Ferrite.function_gradient(scv, qp, u_zero5)
        F  = one(∇u) + ∇u
        @test det(F) ≈ 1.0
        @test norm(F - one(Tensor{2,3})) < 1e-14
    end
end

@testset "compute_volume" begin
    corners = [Vec{2}((0.0,0.0)), Vec{2}((1.0,0.0)), Vec{2}((1.0,1.0)), Vec{2}((0.0,1.0))]
    grid = shell_grid(generate_grid(QuadraticQuadrilateral, (1,1), corners))
    ip   = Lagrange{RefQuadrilateral, 2}()
    qr   = QuadratureRule{RefQuadrilateral}(3)
    scv  = ShellCellValues(qr, ip, ip)
    dh   = DofHandler(grid); add!(dh, :u, ip^3); add!(dh, :θ, ip^2); close!(dh)

    # Helper: set u_z = f(x) for all nodes via cell iteration
    function set_uz!(u, dh, f)
        for cell in CellIterator(dh)
            cd = celldofs(cell); coords = getcoordinates(cell); n_c = length(coords)
            for I in 1:n_c; u[cd[3I]] = f(coords[I]); end
        end
    end

    # compute_volume returns −V_physical (volume_residual sign convention: return -val).
    # Physical enclosed volume = −compute_volume.

    # Zero displacement, explicit b_z=-0.1: enclosed height = 0.1 over unit area → physical = 0.1.
    @test compute_volume(dh, scv, zeros(ndofs(dh)); b=Vec((0.0,0.0,-0.1))) ≈ -0.1 atol=1e-10

    # Default b=(0,0,0): zero displacement at z=0 → zero volume.
    @test compute_volume(dh, scv, zeros(ndofs(dh))) ≈ 0.0 atol=1e-10

    # Uniform z-translation by Δz: F=I, physical volume = Δz → compute_volume = -Δz.
    Δz = 0.3
    u_inf = zeros(ndofs(dh))
    set_uz!(u_inf, dh, _ -> Δz)
    @test compute_volume(dh, scv, u_inf) ≈ -Δz atol=1e-10

    # Linearly varying u_z = α*x: ∫₀¹∫₀¹ α*x dx dy = α/2 → compute_volume = -α/2.
    α = 0.2
    u_shear = zeros(ndofs(dh))
    set_uz!(u_shear, dh, x -> α * x[1])
    @test compute_volume(dh, scv, u_shear) ≈ -α/2 atol=1e-8
end

@testset "compute_volume: closed surface (divergence theorem)" begin
    # Unit cube [0,1]³ as 6 Q4 shell faces with outward normals.
    # By the divergence theorem: ∮(z+0.1)n̂_z dA = ∫∫∫ 1 dV = V.
    # The `volume -= ...` convention with outward normals returns -V.
    #
    # Winding order chosen so G₃ = A₁×A₂ points outward for each face:
    #   top  (z=1): (0,0,1)→(1,0,1)→(1,1,1)→(0,1,1)  A₁=ê_x, A₂=ê_y → G₃=+ê_z ✓
    #   bot  (z=0): (0,0,0)→(0,1,0)→(1,1,0)→(1,0,0)  A₁=ê_y, A₂=ê_x → G₃=-ê_z ✓
    #   right(x=1): (1,0,0)→(1,1,0)→(1,1,1)→(1,0,1)  A₁=ê_y, A₂=ê_z → G₃=+ê_x ✓
    #   left (x=0): (0,0,0)→(0,0,1)→(0,1,1)→(0,1,0)  A₁=ê_z, A₂=ê_y → G₃=-ê_x ✓
    #   back (y=1): (0,1,0)→(0,1,1)→(1,1,1)→(1,1,0)  A₁=ê_z, A₂=ê_x → G₃=+ê_y ✓
    #   front(y=0): (0,0,0)→(1,0,0)→(1,0,1)→(0,0,1)  A₁=ê_x, A₂=ê_z → G₃=-ê_y ✓
    function make_cube_grid(L=1.0, W=1.0, H=1.0)
        nodes = Node.([
            Vec{3}((0.,0.,H)), Vec{3}((L,0.,H)), Vec{3}((L,W,H)), Vec{3}((0.,W,H)),
            Vec{3}((0.,0.,0.)), Vec{3}((0.,W,0.)), Vec{3}((L,W,0.)), Vec{3}((L,0.,0.)),
            Vec{3}((L,0.,0.)), Vec{3}((L,W,0.)), Vec{3}((L,W,H)), Vec{3}((L,0.,H)),
            Vec{3}((0.,0.,0.)), Vec{3}((0.,0.,H)), Vec{3}((0.,W,H)), Vec{3}((0.,W,0.)),
            Vec{3}((0.,W,0.)), Vec{3}((0.,W,H)), Vec{3}((L,W,H)), Vec{3}((L,W,0.)),
            Vec{3}((0.,0.,0.)), Vec{3}((L,0.,0.)), Vec{3}((L,0.,H)), Vec{3}((0.,0.,H)),
        ])
        cells = Quadrilateral.([(1,2,3,4),(5,6,7,8),(9,10,11,12),
                                 (13,14,15,16),(17,18,19,20),(21,22,23,24)])
        Grid(cells, nodes)
    end

    ip  = Lagrange{RefQuadrilateral, 1}()
    qr  = QuadratureRule{RefQuadrilateral}(2)
    scv = ShellCellValues(qr, ip, ip)

    for (L, W, H) in ((1.0, 1.0, 1.0), (2.0, 3.0, 4.0))
        grid = make_cube_grid(L, W, H)
        dh   = DofHandler(grid); add!(dh, :u, ip^3); add!(dh, :θ, ip^2); close!(dh)
        @test compute_volume(dh, scv, zeros(ndofs(dh))) ≈ -L * W * H atol=1e-10
    end
end

@testset "compute_volume: in-plane stretch and curved shell" begin
    ip = Lagrange{RefQuadrilateral, 2}()
    qr = QuadratureRule{RefQuadrilateral}(3)

    # Set every node's displacement to f(X).
    function set_u!(u, dh, f)
        for cell in CellIterator(dh)
            cd = celldofs(cell); coords = getcoordinates(cell)
            for I in eachindex(coords)
                v = f(coords[I])
                u[cd[3I-2]] = v[1]; u[cd[3I-1]] = v[2]; u[cd[3I]] = v[3]
            end
        end
    end

    # Flat unit square at z = 0, b = (0,0,-c), uniform in-plane stretch u = ε (x, y, 0):
    # the current area is (1+ε)², so the physical volume is c (1+ε)².
    corners = [Vec{2}((0.0,0.0)), Vec{2}((1.0,0.0)), Vec{2}((1.0,1.0)), Vec{2}((0.0,1.0))]
    for n in (1, 3)
        grid = shell_grid(generate_grid(QuadraticQuadrilateral, (n, n), corners))
        scv  = ShellCellValues(qr, ip, ip)
        dh   = DofHandler(grid); add!(dh, :u, ip^3); add!(dh, :θ, ip^2); close!(dh)
        c, ε = 0.1, 0.2
        u = zeros(ndofs(dh)); set_u!(u, dh, X -> Vec{3}((ε * X[1], ε * X[2], 0.0)))
        @test compute_volume(dh, scv, u; b=Vec((0.0,0.0,-c))) ≈ -c * (1 + ε)^2 atol=1e-12
    end

    # Quarter cylinder (radius R, length ℓ, axis z) under a uniform radial displacement δ.
    # With h = ê_x, the end planes (normal ±ê_z) and the symmetry planes x = 0 and y = 0
    # carry no flux, so −4·compute_volume is the full lumen volume π (R+δ)² ℓ, up to the
    # geometric error of the Q9 circle (the same at δ = 0, so compare volume changes).
    R, ℓ, δ = 1.0, 2.0, 0.1
    grid = shell_grid(generate_grid(QuadraticQuadrilateral, (4, 4), Vec{2}((0.0, 0.0)), Vec{2}((π/2, ℓ)));
                      map = n -> (R * cos(n.x[1]), R * sin(n.x[1]), n.x[2]))
    scv  = ShellCellValues(qr, ip, ip)
    dh   = DofHandler(grid); add!(dh, :u, ip^3); add!(dh, :θ, ip^2); close!(dh)
    hx, b0 = Vec((1.0, 0.0, 0.0)), Vec((0.0, 0.0, 0.0))
    V(u) = -4 * compute_volume(dh, scv, u; h=hx, b=b0)
    u = zeros(ndofs(dh)); set_u!(u, dh, X -> δ * Vec{3}((X[1], X[2], 0.0)) / hypot(X[1], X[2]))
    @test V(zeros(ndofs(dh))) ≈ π * R^2 * ℓ rtol=1e-4
    @test V(u) - V(zeros(ndofs(dh))) ≈ π * ((R + δ)^2 - R^2) * ℓ rtol=1e-4

    # volume_gradient! is the derivative of compute_volume (directional finite difference).
    g = zeros(ndofs(dh)); volume_gradient!(g, dh, scv, u; h=hx, b=b0)
    du = randn(MersenneTwister(1), ndofs(dh)) * 1e-6
    fd = compute_volume(dh, scv, u + du; h=hx, b=b0) - compute_volume(dh, scv, u - du; h=hx, b=b0)
    @test dot(g, 2du) ≈ fd rtol=1e-6
end

@testset "default dof ranges match Ferrite's two-field layout" begin
    # Without `dofs`, ShellCellValues defaults to `ru = 1:3n` and `rθ = 3n+1:5n`, which must be
    # exactly what Ferrite produces for `add!(dh, :u, ip^3); add!(dh, :θ, ip^2)`, so that
    # `u[celldofs(cell)]` can be passed to the kernels without any reordering.
    for (C, ip, qr) in ((Quadrilateral,          Lagrange{RefQuadrilateral,1}(), QuadratureRule{RefQuadrilateral}(2)),
                        (QuadraticQuadrilateral, Lagrange{RefQuadrilateral,2}(), QuadratureRule{RefQuadrilateral}(3)),
                        (Triangle,               Lagrange{RefTriangle,1}(),      QuadratureRule{RefTriangle}(2)),
                        (QuadraticTriangle,      Lagrange{RefTriangle,2}(),      QuadratureRule{RefTriangle}(3)))
        grid = shell_grid(generate_grid(C, (2, 2)))
        dh   = DofHandler(grid); add!(dh, :u, ip^3); add!(dh, :θ, ip^2); close!(dh)
        sdh  = only(dh.subdofhandlers)
        scv  = ShellCellValues(qr, ip, ip)
        @test scv.ru == Ferrite.dof_range(sdh, :u)
        @test scv.rθ == Ferrite.dof_range(sdh, :θ)
        # passing the DofHandler gives the same ranges
        scv_dh = ShellCellValues(qr, ip, ip; dofs = dh)
        @test (scv_dh.ru, scv_dh.rθ) == (scv.ru, scv.rθ)
        # a KL DofHandler (`:u` only) has the same `:u` range and no rotations
        dh_kl  = DofHandler(grid); add!(dh_kl, :u, ip^3); close!(dh_kl)
        scv_kl = ShellCellValues(qr, ip, ip; dofs = dh_kl)
        @test scv_kl.ru == scv.ru && isempty(scv_kl.rθ)
        # a field that does not match the shape interpolation is rejected
        dh_bad = DofHandler(grid); add!(dh_bad, :u, ip^3); add!(dh_bad, :θ, ip^3); close!(dh_bad)
        @test_throws ArgumentError ShellCellValues(qr, ip, ip; dofs = dh_bad)
        dh_nou = DofHandler(grid); add!(dh_nou, :w, ip^3); close!(dh_nou)
        @test_throws ArgumentError ShellCellValues(qr, ip, ip; dofs = dh_nou)
    end
end

@testset "director_field" begin
    # Flat Q9 plate in the x-y plane: G₃ = ê_z at all nodes.
    grid = shell_grid(generate_grid(QuadraticQuadrilateral, (2, 2),
                                    Vec{2}((0.0, 0.0)), Vec{2}((1.0, 1.0))))
    ip  = Lagrange{RefQuadrilateral, 2}()
    qr  = QuadratureRule{RefQuadrilateral}(3)
    scv = ShellCellValues(qr, ip, ip)
    dh  = DofHandler(grid); add!(dh, :u, ip^3); add!(dh, :θ, ip^2); close!(dh)
    n_nodes = getnnodes(grid)

    # Zero displacement: director must equal G₃ everywhere, both unit vectors.
    d, G3 = director_field(dh, scv, zeros(ndofs(dh)))
    @test size(d)  == (3, n_nodes)
    @test size(G3) == (3, n_nodes)
    @test all(norm(G3[:, i]) ≈ 1.0 for i in 1:n_nodes)
    @test all(d[:, i] ≈ G3[:, i] for i in 1:n_nodes)   # no rotation → d = G₃
    @test all(G3[3, i] ≈ 1.0 for i in 1:n_nodes)        # flat plate → G₃ = ê_z

    # Known rotation: set φ₁ = angle for all nodes; director must rotate by angle about T₁.
    # For a flat x-y plate: T₁ ≈ ê_x, T₂ ≈ ê_y, G₃ = ê_z.
    # Rodrigues: d = cos(angle)·ê_z + sin(angle)·ê_x
    angle = π / 6
    u_rot = zeros(ndofs(dh))
    for cell in CellIterator(dh)
        cd = celldofs(cell); n_loc = length(cell.nodes)
        for I in 1:n_loc; u_rot[cd[3n_loc + 2I-1]] = angle; end  # φ₁ = angle
    end
    d2, _ = director_field(dh, scv, u_rot)
    for i in 1:n_nodes
        @test norm(d2[:, i]) ≈ 1.0 atol=1e-12          # unit length (Rodrigues exact)
        @test d2[1, i] ≈ sin(angle) atol=1e-12          # T₁ component
        @test d2[3, i] ≈ cos(angle) atol=1e-12          # G₃ component
    end
end

@testset "director_field follows the assembly frame" begin
    # Curved mesh: the per-QP geometric normal (what the old director_field averaged)
    # differs from the element node frame the kernels actually rotate about. At u = 0 the
    # reported G₃ must equal that node frame — so with `frames = NodeFrames` it reproduces
    # `nf.G₃` node-for-node, not the QP-average.
    grid = shell_grid(generate_grid(Quadrilateral, (4, 4)); map = n -> (n.x[1], n.x[2], 0.3 * n.x[1]^2))
    ip   = Lagrange{RefQuadrilateral, 1}()
    qr   = QuadratureRule{RefQuadrilateral}(2)
    nf   = NodeFrames(grid, ip)
    dh   = DofHandler(grid); add!(dh, :u, ip^3); add!(dh, :θ, ip^2); close!(dh)
    n_nodes = getnnodes(grid)
    u0   = zeros(ndofs(dh))

    scv_nf = ShellCellValues(qr, ip, ip; frames = nf)
    d, G3  = director_field(dh, scv_nf, u0)
    for i in 1:n_nodes
        @test G3[:, i] ≈ collect(nf.G₃[i])   # reported normal is the NodeFrames normal
        @test d[:, i]  ≈ G3[:, i]            # u = 0 ⇒ director = frame normal
    end

    # Centroid frames (no NodeFrames) generally give a different node normal on this
    # curved mesh — confirms the frame actually feeds through post-processing.
    scv_c   = ShellCellValues(qr, ip, ip)
    _, G3_c = director_field(dh, scv_c, u0)
    @test any(!isapprox(G3_c[:, i], collect(nf.G₃[i]); atol = 1e-8) for i in 1:n_nodes)
end

@testset "assemble_traction! regression: two-field DofHandler" begin
    # Regression for the bug where assemble_traction! used the interleaved 5-DOF
    # block (5I-4:5I-2) for a two-field DofHandler, scattering force into θ-DOFs.
    # Fix: detect two-field layout and use the 3-DOF block (3I-2:3I) for u only.
    grid = shell_grid(generate_grid(Quadrilateral, (1, 1),
                                   Vec{2}((0.0, 0.0)), Vec{2}((1.0, 1.0))))

    ip  = Lagrange{RefQuadrilateral, 1}()
    fqr = FacetQuadratureRule{RefQuadrilateral}(2)
    t_z = Vec{3}((0.0, 0.0, 1.0))   # unit z-traction; right edge length = 1

    # Single-field reference (3 DOFs/node).
    dh1 = DofHandler(grid); add!(dh1, :u, ip^3); close!(dh1)
    f1  = zeros(ndofs(dh1))
    assemble_traction!(f1, dh1, getfacetset(grid, "right"), ip, fqr, t_z)

    # Two-field (5 DOFs/node).
    dh2 = DofHandler(grid); add!(dh2, :u, ip^3); add!(dh2, :θ, ip^2); close!(dh2)
    f2  = zeros(ndofs(dh2))
    assemble_traction!(f2, dh2, getfacetset(grid, "right"), ip, fqr, t_z)

    # Total z-force must equal traction × edge_length = 1 × 1 = 1 in both cases.
    @test sum(f1) ≈ 1.0 atol=1e-10
    @test sum(f2) ≈ 1.0 atol=1e-10

    # θ-DOFs (last 2*n_nodes entries in the global vector) must receive no force.
    n_nodes = getnnodes(grid)
    @test iszero(f2[3n_nodes+1:end])

    # Functional regression: solve a clamped RM beam, check positive z-tip deflection.
    # If traction landed on θ-DOFs instead of u₃-DOFs, the tip would not deflect.
    grid2 = shell_grid(generate_grid(Quadrilateral, (4, 1),
                                    Vec{2}((0.0, 0.0)), Vec{2}((4.0, 1.0))))

    ip2  = Lagrange{RefQuadrilateral, 1}()
    fqr2 = FacetQuadratureRule{RefQuadrilateral}(2)
    dh3  = DofHandler(grid2); add!(dh3, :u, ip2^3); add!(dh3, :θ, ip2^2); close!(dh3)
    f3   = zeros(ndofs(dh3))
    assemble_traction!(f3, dh3, getfacetset(grid2, "right"), ip2, fqr2, t_z)

    mat3  = LinearElastic(1e3, 0.3, 0.1)
    scv3  = ShellCellValues(QuadratureRule{RefQuadrilateral}(2), ip2, ip2)
    n_el  = ndofs_per_cell(dh3)
    K3    = allocate_matrix(dh3)
    asmb3 = start_assemble(K3, zeros(ndofs(dh3)))
    ke3   = zeros(n_el, n_el); re3 = zeros(n_el)
    for cell in CellIterator(dh3)
        fill!(ke3, 0.0); fill!(re3, 0.0)
        reinit!(scv3, cell)
        x = getcoordinates(cell); u_e = zeros(n_el)
        tangent_RM_FD!(ke3, scv3, u_e, mat3)
        assemble!(asmb3, celldofs(cell), ke3, re3)
    end
    dbc3 = ConstraintHandler(dh3)
    add!(dbc3, Dirichlet(:u, getfacetset(grid2, "left"), x -> zeros(3), [1,2,3]))
    add!(dbc3, Dirichlet(:θ, getfacetset(grid2, "left"), x -> zeros(2), [1,2]))
    close!(dbc3); Ferrite.update!(dbc3, 0.0)
    apply!(K3, f3, dbc3)
    u3 = K3 \ f3

    ph3    = PointEvalHandler(grid2, [Vec{3}((4.0, 0.5, 0.0))])
    u_tip3 = first(evaluate_at_points(ph3, dh3, u3, :u))
    @test u_tip3[3] > 0.0   # positive z-deflection under +z traction
end

@testset "assemble_traction! regression: RefTriangle facets" begin
    # Regression for a bug where `facet_dxi` for RefTriangle hardcoded the wrong vertex
    # order and the wrong facet parametrization scale (t∈[-1,1], like RefQuadrilateral,
    # instead of Ferrite's actual t∈[0,1] for triangle facets). This silently under-
    # integrated boundary tractions on any Triangle/QuadraticTriangle mesh (Cook's
    # membrane tip deflection converged to ~76% of the correct value). Check that the
    # total applied force always equals traction × boundary length, regardless of how
    # the boundary is triangulated or which local facet number lands on the boundary.
    corners = [Vec{2}((0.0, 0.0)), Vec{2}((4.0, 1.0)), Vec{2}((4.0, 3.0)), Vec{2}((0.0, 2.0))]
    t_y = Vec{3}((0.0, 1.0, 0.0))   # right edge (from (4,1) to (4,3)) has length 2

    for (primitive, order, refshape) in ((Triangle, 1, RefTriangle), (QuadraticTriangle, 2, RefTriangle))
        for n in (1, 2, 3)
            grid = shell_grid(generate_grid(primitive, (2n, n), corners))
            addfacetset!(grid, "traction", x -> isapprox(x[1], 4.0, atol=1e-10))

            ip  = Lagrange{refshape, order}()
            fqr = FacetQuadratureRule{refshape}(order + 1)
            dh  = DofHandler(grid); add!(dh, :u, ip^3); close!(dh)
            f   = zeros(ndofs(dh))
            assemble_traction!(f, dh, getfacetset(grid, "traction"), ip, fqr, t_y)

            @test sum(f) ≈ 2.0 atol=1e-10
        end
    end
end

@testset "utils.jl" begin
    # test embeding
    Cαβ = SymmetricTensor{2,2}(rand(3))
    C = FerriteShells.embed23(Cαβ)
    @test all(C[1:2,1:2] .≈ Cαβ) # correct embedding for output
    # NodeFrames
    for (P,E,O) in zip([Quadrilateral, QuadraticQuadrilateral, Triangle, QuadraticTriangle],
                        [RefQuadrilateral, RefQuadrilateral, RefTriangle, RefTriangle],
                        [1,2,1,2])
        corners = [Vec{2}((0.0,0.0)), Vec{2}((1.0,0.0)), Vec{2}((1.0,1.0)), Vec{2}((0.0,1.0))]
        grid = shell_grid(generate_grid(P, (1,1), corners))
        ip   = Lagrange{E, O}()
        nf  = NodeFrames(grid, ip)
        @test all([all(Gᵢ .≈ nf.G₃[1]) for Gᵢ in nf.G₃])
        @test all([all(Gᵢ .≈ Vec{3}((0.0, 0.0, 1.0))) for Gᵢ in nf.G₃])
        @test all([all(T₁ .≈ nf.T₁[1]) for T₁ in nf.T₁])
        @test all([all(T₂ .≈ nf.T₂[1]) for T₂ in nf.T₂])
        # try reinit
        qr  = QuadratureRule{E}(O+1)
        scv = ShellCellValues(qr, ip, ip)
        dh = DofHandler(grid); add!(dh, :u, ip^3); add!(dh, :θ, ip^2); close!(dh)
        cell = first(CellIterator(dh))
        reinit!(scv, cell, nf)
        node_ids = getnodes(cell)
        @test all([all(scv.G₃_elem[I] .≈ nf.G₃[node_ids[I]]) for I in 1:getnbasefunctions(scv.ip_geo)])
        @test all([all(scv.T₁_elem[I] .≈ nf.T₁[node_ids[I]]) for I in 1:getnbasefunctions(scv.ip_geo)])
        @test all([all(scv.T₂_elem[I] .≈ nf.T₂[node_ids[I]]) for I in 1:getnbasefunctions(scv.ip_geo)])
        # test the shell_strain output, should all be zero
        uₑ = zero(celldofs(cell))
        @test all(shell_strains(scv, 1, uₑ) .≈ ([0.0 0.0; 0.0 0.0], [0.0 0.0; 0.0 0.0], [0.0; 0.0]))
    end
end


@testset "dof lookup is layout independent" begin
    # Positional dof arithmetic (`:u` at `3I-2:3I`, `:θ` after it) holds only for the
    # canonical two-field order. These four layouts all describe the same shell; the
    # loaders must agree on every one of them. The oracle for "the `:u` dofs of these
    # nodes" is a ConstraintHandler, which resolves the field by name independently of
    # anything under test.
    ip   = Lagrange{RefQuadrilateral, 1}()
    fqr  = FacetQuadratureRule{RefQuadrilateral}(2)
    grid = shell_grid(generate_grid(Quadrilateral, (2, 2)))
    # every node, so the loaders are exercised at local indices beyond 1 — at I = 1 the
    # positional and by-name offsets coincide for every layout, hiding the defect.
    addnodeset!(grid, "all", x -> true)

    layouts = (
        ("two-field",   dh -> (add!(dh, :u, ip^3); add!(dh, :θ, ip^2))),
        ("θ first",     dh -> (add!(dh, :θ, ip^2); add!(dh, :u, ip^3))),
        ("extra field", dh -> (add!(dh, :p, ip); add!(dh, :u, ip^3); add!(dh, :θ, ip^2))),
    )

    u_dofs_of(dh, set) = begin
        ch = ConstraintHandler(dh)
        add!(ch, Dirichlet(:u, set, (x, t) -> zeros(3), 1:3))
        close!(ch)
        Set(ch.prescribed_dofs)
    end

    for (name, build!) in layouts
        dh = DofHandler(grid); build!(dh); close!(dh)

        f = zeros(ndofs(dh))
        apply_pointload!(f, dh, "all", Vec{3}((1.0, 2.0, 3.0)))
        @test Set(findall(!iszero, f)) == u_dofs_of(dh, getnodeset(grid, "all"))
        @test sort(f[findall(!iszero, f)]) == repeat([1.0, 2.0, 3.0], inner = getnnodes(grid))
        @test sum(f) ≈ 6.0 * getnnodes(grid)   # each node loaded exactly once

        f = zeros(ndofs(dh))
        fs = getfacetset(grid, "left")
        assemble_traction!(f, dh, fs, ip, fqr, Vec{3}((0.0, 0.0, 5.0)))
        @test issubset(Set(findall(!iszero, f)), u_dofs_of(dh, fs))
        @test sum(f) ≈ 5.0 * 2.0   # edge length 2, uniform pressure 5
    end

    # A ShellCellValues built with `dofs = dh` reads the kernels' dofs through `dof_range`, so
    # the assembled global residual and tangent must be the same physical operator for every
    # layout, whatever the field order or extra fields. Compare against the canonical layout
    # through the dof permutation mapping each layout's (node, field, component) to it.
    mat = LinearElastic(1.0e3, 0.3, 0.05)
    qr  = QuadratureRule{RefQuadrilateral}(2)
    gridc = shell_grid(generate_grid(Quadrilateral, (2, 2)); map = n -> (n.x[1], n.x[2], 0.1 * n.x[1] * n.x[2]))
    function assemble_all(dh, scv, u)
        K = allocate_matrix(dh); r = zeros(ndofs(dh))
        asm = start_assemble(K, r)
        n = ndofs_per_cell(dh); ke = zeros(n, n); re = zeros(n)
        for cell in CellIterator(dh)
            fill!(ke, 0.0); fill!(re, 0.0)
            reinit!(scv, cell)
            u_e = u[celldofs(cell)]
            membrane_tangent!(ke, scv, u_e, mat); bending_tangent_RM!(ke, scv, u_e, mat)
            membrane_residuals!(re, scv, u_e, mat); bending_residuals_RM!(re, scv, u_e, mat)
            assemble!(asm, celldofs(cell), ke, re)
        end
        K, r
    end
    # global dof of (node, field, comp) for a DofHandler, read by name
    function dofmap(dh)
        m = Dict{Tuple{Int,Symbol,Int},Int}()
        for sdh in dh.subdofhandlers, cell in CellIterator(sdh)
            cd = celldofs(cell)
            for (f, nc) in ((:u, 3), (:θ, 2))
                r = Ferrite.dof_range(sdh, f)
                for (I, nid) in enumerate(getnodes(cell)), c in 1:nc
                    m[(nid, f, c)] = cd[r[nc*(I-1)+c]]
                end
            end
        end
        m
    end
    for mitc in (nothing, MITC4)
        scv  = ShellCellValues(qr, ip, ip; mitc)   # default layout = dh0's
        dh0  = DofHandler(gridc); add!(dh0, :u, ip^3); add!(dh0, :θ, ip^2); close!(dh0)
        m0   = dofmap(dh0)
        u0   = [1.0e-2 * sin(0.7i) for i in 1:ndofs(dh0)]
        K0, r0 = assemble_all(dh0, scv, u0)
        for (name, build!) in layouts[2:end]
            dh = DofHandler(gridc); build!(dh); close!(dh)
            m  = dofmap(dh)
            p  = zeros(Int, ndofs(dh0))       # p[canonical dof] = this layout's dof
            for (k, d0) in m0; p[d0] = m[k]; end
            u  = zeros(ndofs(dh)); u[p] = u0
            K, r = assemble_all(dh, ShellCellValues(qr, ip, ip; mitc, dofs = dh), u)
            @test r[p] ≈ r0 rtol = 1e-12
            @test Matrix(K)[p, p] ≈ Matrix(K0) rtol = 1e-12
        end
    end
end

@testset "reference director curvature B₀" begin
    # The bending measure is κ = ½(a_α·d,β + a_β·d,α) − B₀, with B₀ built from the
    # *interpolated initial director* d₀ = Σ N_I G₃_elem[I] — the field the kernels
    # rotate — not from the geometric patch curvature B = A_{α,β}·G₃. The two coincide
    # in the continuum but not discretely, so subtracting B leaves a reference bending
    # strain κ(0) = B₀ − B ≠ 0 on curved or warped elements: a pre-moment in the
    # undeformed configuration. On bilinear panels of a doubly-curved surface the twist
    # part of that error persists under refinement, so it never converges away.
    ref9 = [Vec{2}((x, y)) for (x, y) in
        ((0.0,0.0),(1.0,0.0),(1.0,1.0),(0.0,1.0),(0.5,0.0),(1.0,0.5),(0.5,1.0),(0.0,0.5),(0.5,0.5))]
    curved9    = [Vec{3}((p[1], p[2], 0.3 * (p[1]^2 - p[2]^2 / 2))) for p in ref9]
    nonplanar4 = [Vec{3}((0.0,0.0,0.0)), Vec{3}((1.0,0.0,0.1)), Vec{3}((1.0,1.0,0.0)), Vec{3}((0.0,1.0,0.1))]
    mat = LinearElastic(1.0e6, 0.3, 0.01)

    cases = ((Lagrange{RefQuadrilateral,2}(), QuadratureRule{RefQuadrilateral}(3), MITC9,   curved9),
             (Lagrange{RefQuadrilateral,2}(), QuadratureRule{RefQuadrilateral}(3), nothing, curved9),
             (Lagrange{RefQuadrilateral,1}(), QuadratureRule{RefQuadrilateral}(2), MITC4,   nonplanar4),
             (Lagrange{RefQuadrilateral,1}(), QuadratureRule{RefQuadrilateral}(2), nothing, nonplanar4))
    for (ip, qr, mitc, x) in cases
        scv = ShellCellValues(qr, ip, ip; mitc)
        reinit!(scv, x)
        n_dof = 5 * getnbasefunctions(ip)
        u0 = zeros(n_dof)
        for qp in 1:getnquadpoints(scv)
            E, κ, _ = shell_strains(scv, qp, u0)
            @test norm(E) ≤ 1.0e-14
            @test norm(κ) ≤ 1.0e-13      # was ‖B₀ − B‖ ≠ 0 when B was subtracted
        end
        # ... and the user-visible consequence: no internal bending force at u = 0
        re = zeros(n_dof); bending_residuals_RM!(re, scv, u0, mat)
        @test norm(re) ≤ 1.0e-11      # was O(0.1) on these geometries
        ke = zeros(n_dof, n_dof); bending_tangent_RM!(ke, scv, u0, mat)
        @test norm(ke - ke') ≤ 1.0e-10 * norm(ke)
    end

    # The same holds through the NodeFrames entry point, on a mesh where the per-node
    # frames genuinely differ from each element's centroid frame.
    grid = shell_grid(generate_grid(Quadrilateral, (3, 3)); map = n -> (n.x[1], n.x[2], 0.25 * n.x[1]^2 - 0.15 * n.x[2]^2))
    ip   = Lagrange{RefQuadrilateral, 1}()
    nf   = NodeFrames(grid, ip)
    dh   = DofHandler(grid); add!(dh, :u, ip^3); add!(dh, :θ, ip^2); close!(dh)
    u0   = zeros(20)
    for mitc in (MITC4, nothing)
        scv = ShellCellValues(QuadratureRule{RefQuadrilateral}(2), ip, ip; mitc)
        for cell in CellIterator(dh)
            reinit!(scv, cell, nf)
            for qp in 1:getnquadpoints(scv)
                _, κ, _ = shell_strains(scv, qp, u0)
                @test norm(κ) ≤ 1.0e-13
            end
            re = zeros(20); bending_residuals_RM!(re, scv, u0, mat)
            @test norm(re) ≤ 1.0e-11
        end
    end

    # Flat elements with centroid frames are untouched: B₀ = B = 0 exactly.
    scv_flat = ShellCellValues(QuadratureRule{RefQuadrilateral}(3),
                               Lagrange{RefQuadrilateral,2}(), Lagrange{RefQuadrilateral,2}())
    reinit!(scv_flat, [Vec{3}((p[1], p[2], 0.0)) for p in ref9])
    @test all(iszero, scv_flat.B₀)
    @test all(iszero, scv_flat.B)
end

@testset "shell_strains shear reference" begin
    # The MITC tying strains already subtract their own per-tying-point reference, so
    # the interpolated γ is measured from the reference state; subtracting dot(A_α, d₀)
    # on top of that double-counts. Zero on flat elements (A_α ⟂ d₀), a spurious O(0.1)
    # reference shear on curved ones. The assembly kernels dispatch through
    # `reference_shear_offset`; shell_strains must do the same or it reports strains
    # that disagree with the ones the residual is built from.
    ip   = Lagrange{RefQuadrilateral, 2}()
    qr   = QuadratureRule{RefQuadrilateral}(3)
    grid = shell_grid(generate_grid(QuadraticQuadrilateral, (2, 2));
                      map = n -> (n.x[1], n.x[2], 0.25 * n.x[1]^2 - 0.15 * n.x[2]^2))
    dh = DofHandler(grid); add!(dh, :u, ip^3); add!(dh, :θ, ip^2); close!(dh)
    nf = NodeFrames(grid, ip)
    u0 = zeros(5 * getnbasefunctions(ip))
    for mitc in (MITC9, nothing), use_nf in (false, true)
        scv = ShellCellValues(qr, ip, ip; mitc)
        for cell in CellIterator(dh)
            use_nf ? reinit!(scv, cell, nf) : reinit!(scv, cell)
            for qp in 1:getnquadpoints(scv)
                _, _, γ = shell_strains(scv, qp, u0)
                @test norm(γ) ≤ 1.0e-13   # was ≈ 0.09 for MITC9 on this geometry
            end
        end
    end
end

@testset "NodeFrames directors match the surface normal" begin
    # Quarter cylinder of radius 1, parametrised by (x, θ) so that A₁ × A₂ points inward:
    # the nodal director must converge to the exact normal -(0, y, z) at every node, including the mesh boundary, where only one side of
    # neighbouring elements contributes. Centroid-normal averaging misses it there by half
    # an element's turning angle (≈ 0.2 rad on the coarse mesh), converging only at O(h).
    ip = Lagrange{RefQuadrilateral, 2}()
    errs = map((4, 8)) do n
        g2 = generate_grid(QuadraticQuadrilateral, (n, n), Vec((0.0, 0.0)), Vec((1.0, π/2)))
        g  = shell_grid(g2; map = nd -> (nd.x[1], cos(nd.x[2]), sin(nd.x[2])))
        nf = NodeFrames(g, ip)
        maximum(norm(nf.G₃[i] + Vec{3}((0.0, nd.x[2], nd.x[3]))) for (i, nd) in enumerate(g.nodes))
    end
    @test errs[1] < 5e-3
    @test errs[1] / errs[2] > 6   # third order: ratio 8 under halving h
end

@testset "NodeFrames reinit! requires a frame per shape node" begin
    # `nf` is indexed by grid node id but the frames are consumed on `ip_shape` nodes,
    # so the two only line up when every shape node is a grid node. Driving the copy
    # loop by `ip_geo` instead either overran `G₃_elem` or silently left the tail of it
    # at the centroid frame.
    ip1  = Lagrange{RefQuadrilateral, 1}()
    ip2  = Lagrange{RefQuadrilateral, 2}()
    grid = shell_grid(generate_grid(Quadrilateral, (2, 2)); map = n -> (n.x[1], n.x[2], 0.2 * n.x[1]^2))
    nf   = NodeFrames(grid, ip1)
    cell = first(CellIterator(grid))
    x, ids = getcoordinates(cell), collect(getnodes(cell))

    scv_mixed = ShellCellValues(QuadratureRule{RefQuadrilateral}(2), ip1, ip2)
    @test_throws ArgumentError reinit!(scv_mixed, x, nf, ids)

    # the matching case still works and writes every frame
    scv = ShellCellValues(QuadratureRule{RefQuadrilateral}(2), ip1, ip1)
    reinit!(scv, x, nf, ids)
    @test all(I -> scv.G₃_elem[I] ≈ nf.G₃[ids[I]], 1:getnbasefunctions(ip1))
end

@testset "ShellCellValues carries frames" begin
    # Folded two-quad strip: the shared-edge node frames (area-weighted averages)
    # differ from either element's centroid frame, so frame routing is observable.
    nodes = [Node(Vec((0.0, 0.0, 0.0))), Node(Vec((1.0, 0.0, 0.0))),
             Node(Vec((1.0, 1.0, 0.0))), Node(Vec((0.0, 1.0, 0.0))),
             Node(Vec((2.0, 0.0, 0.5))), Node(Vec((2.0, 1.0, 0.5)))]
    cells = [Quadrilateral((1, 2, 3, 4)), Quadrilateral((2, 5, 6, 3))]
    grid  = Grid(cells, nodes)
    ip    = Lagrange{RefQuadrilateral, 1}()
    nf    = NodeFrames(grid, ip)
    qr    = QuadratureRule{RefQuadrilateral}(2)
    scv_plain  = ShellCellValues(qr, ip, ip)
    scv_frames = ShellCellValues(qr, ip, ip; frames = nf)
    @test scv_frames.frames === nf

    dh = DofHandler(grid)
    add!(dh, :u, ip^3); add!(dh, :θ, ip^2)
    close!(dh)
    for cell in CellIterator(dh)
        reinit!(scv_frames, cell)          # stored frames applied automatically
        G3_auto = copy(scv_frames.G₃_elem)
        reinit!(scv_plain, cell, nf)       # explicit-frames path
        @test G3_auto == scv_plain.G₃_elem
        reinit!(scv_plain, cell)           # frameless: centroid frame
        @test G3_auto != scv_plain.G₃_elem # differs at the shared fold edge
    end
end

@testset "copy(::ShellCellValues) independence" begin
    scv = ShellCellValues(QuadratureRule{RefQuadrilateral}(3),
                          Lagrange{RefQuadrilateral, 2}(), Lagrange{RefQuadrilateral, 2}();
                          mitc = MITC9)
    reinit!(scv, X_Q9_UNIT)
    scv2 = copy(scv)
    @test scv2.detJdV == scv.detJdV && scv2.G₃ == scv.G₃
    @test scv2.mitc.A_tie == scv.mitc.A_tie
    @test scv2.qr === scv.qr && scv2.N !== scv.N   # shares immutables, owns buffers

    # reinit! on the copy must not touch the original (incl. the MITC tie data)
    orig_detJ = copy(scv.detJdV)
    orig_tie  = copy(scv.mitc.A_tie)
    reinit!(scv2, [2v for v in X_Q9_UNIT])
    @test scv.detJdV == orig_detJ && scv.mitc.A_tie == orig_tie
    @test scv2.detJdV ≈ 4 .* orig_detJ

    @test copy(NoMITC()) isa NoMITC
end

@testset "threaded assembly matches serial (copy thread-safety)" begin
    # A per-thread `copy(scv)` is the sanctioned way to assemble in parallel. This checks
    # the guarantee that matters: element tangents computed concurrently on independent
    # copies are bit-identical to the serial ones. MITC4 + `bending_tangent_RM!` is the
    # sharp case — that kernel overwrites the MITC scratch (`*_s` fields) every call, so a
    # shared `scv.mitc` would corrupt across threads; `copy` must give each thread its own.
    grid = shell_grid(generate_grid(Quadrilateral, (12, 8)); map = n -> (n.x[1], n.x[2], 0.15 * n.x[1]^2))
    ip   = Lagrange{RefQuadrilateral, 1}()
    qr   = QuadratureRule{RefQuadrilateral}(2)
    dh   = DofHandler(grid); add!(dh, :u, ip^3); add!(dh, :θ, ip^2); close!(dh)
    mat  = LinearElastic(1.0, 0.3, 0.1)
    ncell = getncells(grid)
    n     = ndofs_per_cell(dh)
    u     = [1.0e-3 * sinpi(i / ndofs(dh)) for i in 1:ndofs(dh)]   # deterministic nonzero state

    function element_tangent!(ke, scv, cc, u, mat)
        fill!(ke, 0.0)
        reinit!(scv, cc)
        u_e = u[celldofs(cc)]
        membrane_tangent!(ke, scv, u_e, mat)
        bending_tangent_RM!(ke, scv, u_e, mat)   # writes the MITC scratch
        return ke
    end

    # serial reference: one element tangent per cell
    scv  = ShellCellValues(qr, ip, ip; mitc = MITC4)
    cc0  = CellCache(dh)
    Kref = [(reinit!(cc0, c); element_tangent!(zeros(n, n), scv, cc0, u, mat)) for c in 1:ncell]

    # threaded: chunk the cells and give each chunk its own copy(scv) + CellCache. Indexing
    # scratch by the chunk (never `threadid()`, which is unsafe under task migration) keeps
    # every scratch owned by exactly one running task.
    nchunks = min(Threads.nthreads(), ncell)
    chunks  = collect(Iterators.partition(1:ncell, cld(ncell, nchunks)))
    scvs    = [copy(scv) for _ in eachindex(chunks)]
    ccs     = [CellCache(dh) for _ in eachindex(chunks)]
    Kpar    = Vector{Matrix{Float64}}(undef, ncell)
    Threads.@threads :static for k in eachindex(chunks)
        scvk, cck = scvs[k], ccs[k]
        for c in chunks[k]
            reinit!(cck, c)
            Kpar[c] = element_tangent!(zeros(n, n), scvk, cck, u, mat)
        end
    end

    @test all(Kpar[c] == Kref[c] for c in 1:ncell)
end

@testset "add_director_symmetry!" begin
    # Cylinder patch spanning φ ∈ [-π/4, π/4] about the z axis. Nodes on the φ = 0
    # meridian are interior, so their area-averaged normal is exactly radial (ê_x) and
    # therefore lies exactly in the y = 0 symmetry plane — d·n = 0 must hold exactly.
    R, H = 3.0, 2.0
    grid = shell_grid(generate_grid(Quadrilateral, (4, 3), Vec{2}((-π/4, 0.0)), Vec{2}((π/4, H)));
                      map = nd -> (R*cos(nd.x[1]), R*sin(nd.x[1]), nd.x[2]))
    addnodeset!(grid, "sym_y", x -> abs(x[2]) < 1e-9)
    ip  = Lagrange{RefQuadrilateral, 1}()
    nf  = NodeFrames(grid, ip)
    dh  = DofHandler(grid); add!(dh, :u, ip^3); add!(dh, :θ, ip^2); close!(dh)
    nset = getnodeset(grid, "sym_y")
    @test !isempty(nset)
    n̂ = Vec{3}((0.0, 1.0, 0.0))
    for nid in nset
        @test abs(nf.G₃[nid] ⋅ n̂) ≤ 1e-12      # two-sided average ⇒ exactly in-plane
    end

    ch = ConstraintHandler(dh)
    add_director_symmetry!(ch, dh, nf, "sym_y", n̂)
    close!(ch); Ferrite.update!(ch, 0.0)

    # Arbitrary free rotations: after apply!, every constrained node's director lies in
    # the plane. This is what makes the condition frame-independent — it holds whichever
    # way the `ref = |G₃_x| < 0.9 ? ê_x : ê_y` heuristic happened to orient T₁/T₂.
    u = zeros(ndofs(dh))
    Random.seed!(5)
    sdh = only(dh.subdofhandlers); rθ = Ferrite.dof_range(sdh, :θ)
    for cell in CellIterator(dh), k in rθ
        u[celldofs(cell)[k]] = 0.3 * randn()
    end
    apply!(u, ch)
    dofmap = FerriteShells._theta_dofmap(dh)
    tilted = false
    for nid in nset
        φ₁, φ₂ = u[dofmap[nid][1]], u[dofmap[nid][2]]
        d = FerriteShells.rodrigues_director(φ₁, φ₂, nf.G₃[nid], nf.T₁[nid], nf.T₂[nid])
        @test abs(d ⋅ n̂) ≤ 1e-12
        hypot(φ₁, φ₂) > 1e-6 && (tilted = true)
    end
    @test tilted                                # the constraint did not just zero everything
    @test any(nid -> abs(nf.T₂[nid] ⋅ n̂) < 0.9, nset)   # "fix φ₂" would have been wrong here

    # A plane that does not contain the shell normal is not a symmetry plane
    ch2 = ConstraintHandler(dh)
    @test_throws ArgumentError add_director_symmetry!(ch2, dh, nf, "sym_y", Vec{3}((1.0, 0.0, 0.0)))
end
