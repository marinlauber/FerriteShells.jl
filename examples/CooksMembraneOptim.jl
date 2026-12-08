using FerriteShells, ForwardDiff, SparseArrays, LinearAlgebra
using ForwardDiff: Dual, value, partials

# Sparse direct solvers only take Float64, so for K(p) u = f(p) solve the primal with one factorisation
# and reuse it for each tangent: K₀ u̇ = ḟ − K̇ u₀.
dual_solve(K::SparseMatrixCSC{<:AbstractFloat}, f::AbstractVector{<:AbstractFloat}) = K \ f
function dual_solve(K::SparseMatrixCSC{Dual{Tg,V,N}}, f::AbstractVector{Dual{Tg,V,N}}) where {Tg,V,N}
    K₀ = SparseMatrixCSC(K.m, K.n, K.colptr, K.rowval, value.(K.nzval))
    F = lu(K₀)
    u₀ = F \ value.(f)
    u̇ = ntuple(N) do i
        K̇ = SparseMatrixCSC(K.m, K.n, K.colptr, K.rowval, partials.(K.nzval, i))
        F \ (partials.(f, i) .- K̇ * u₀)
    end
    map((u, du...) -> Dual{Tg}(u, du...), u₀, u̇...)
end

eval_dual(ph, dh, u::AbstractVector{<:AbstractFloat}) = first(evaluate_at_points(ph, dh, u, :u))
function eval_dual(ph, dh, u::AbstractVector{Dual{Tg,V,N}}) where {Tg,V,N}
    u₀ = eval_dual(ph, dh, value.(u))
    u̇ = ntuple(i -> eval_dual(ph, dh, partials.(u, i)), N)
    Vec{3}(k -> Dual{Tg}(u₀[k], ntuple(i -> u̇[i][k], N)...))
end

function create_cook_grid(nx, ny; primitive=Quadrilateral)
    corners = [Vec{2}(( 0.0,  0.0)), Vec{2}((48.0, 44.0)),
               Vec{2}((48.0, 60.0)), Vec{2}(( 0.0, 44.0))]
    return generate_grid(primitive, (nx, ny), corners) |> shell_grid # embed in into a 3D space
end

function assemble_membrane!(K, r, dh, scv, u, mat)
    n = ndofs_per_cell(dh)
    ke = zeros(eltype(K), n, n)
    re = zeros(eltype(r), n)
    assembler = start_assemble(K, r)
    for cell in CellIterator(dh)
        fill!(ke, 0); fill!(re, 0)
        reinit!(scv, cell) # prepares reference geometry
        u_e = u[celldofs(cell)]
        residuals_and_tangent_RM!(ke, re, scv, u_e, mat)
        assemble!(assembler, celldofs(cell), ke, re)
    end
end

# helper to compute the membrane, bending, and shear strains at quadrature points for postprocessing
function compute_strains(dh, scv, u)
    n_qp    = getnquadpoints(scv)
    n_cells = getncells(dh.grid)
    E_mem     = [Vector{SymmetricTensor{2,3,Float64,6}}(undef, n_qp) for _ in 1:n_cells]
    kappa     = [Vector{SymmetricTensor{2,3,Float64,6}}(undef, n_qp) for _ in 1:n_cells]
    gamma     = [Vector{Vec{3,Float64}}(undef, n_qp) for _ in 1:n_cells]
    for cell in CellIterator(dh)
        reinit!(scv, cell)
        u_e = u[celldofs(cell)]
        id  = cellid(cell)
        @inbounds for qp in 1:n_qp
            E, κ, γ = shell_strains(scv, qp, u_e)
            E_mem[id][qp]  = embed23(E)
            kappa[id][qp]  = embed23(κ)
            gamma[id][qp]  = Vec{3}((γ[1], γ[2], 0.0))
        end
    end
    E_mem, kappa, gamma
end

function solve_cook_membrane(; E=1.0)
    # number of cells
    grid = create_cook_grid(32, 16; primitive=Quadrilateral)

    # facesets for boundary conditions
    addfacetset!(grid,  "clamped", x -> norm(x[1]) ≈ 0.0)
    addfacetset!(grid, "traction", x -> norm(x[1]) ≈ 48.0)

    # interpolation order
    ip = Lagrange{RefQuadrilateral, 1}() # Q4
    qr = QuadratureRule{RefQuadrilateral}(2)

    # cell (shell) values
    scv = ShellCellValues(qr, ip, ip)
    fqr = FacetQuadratureRule{RefQuadrilateral}(2)

    # degrees of freedom for displacements and rotations
    dh = DofHandler(grid)
    add!(dh, :u, ip^3)
    add!(dh, :θ, ip^2)
    close!(dh)

    # linear material model
    # mat = LinearElastic(E, 1/3, 1.0)
    # hyperelastic material
    mat = let μ = E/3.0
        Hyperelastic(C->μ/2*(tr(C)-3), 1.0)
    end

    # boundary conditions
    dbc = ConstraintHandler(dh)
    add!(dbc, Dirichlet(:u, getfacetset(dh.grid, "clamped"), x -> zero(x), [1,2,3]))
    add!(dbc, Dirichlet(:θ, getfacetset(dh.grid, "clamped"), x -> [0.0,0.0], [1,2]))
    close!(dbc)

    # stiffness matrix and residuals vector construction and assembly
    Te = typeof(E)
    Ke = allocate_matrix(SparseMatrixCSC{Te,Int}, dh)
    f = zeros(Te, ndofs(dh))
    assemble_membrane!(Ke, f, dh, scv, zeros(Te, ndofs(dh)), mat)

    # traction force assembly, force of 1N on the face, split into 16 units (length of face)
    assemble_traction!(f, dh, getfacetset(grid, "traction"), ip, fqr, (0.0, 1/16, 0.0))

    # apply BCs and solve (\) figures out the best linear solver to use
    apply!(Ke, f, dbc)
    ue = dual_solve(Ke, f)

    # extract solution at point (Ferrite's evaluation assumes Float64 dof values, so evaluate the
    # primal and each partial separately and rebuild the Dual)
    ph = PointEvalHandler(grid, [Vec{3}((48.0, 52.0, 0.0))])
    return eval_dual(ph, dh, ue)
end

u_eval = solve_cook_membrane(E=1.0)
@show u_eval # ref is 23.95

du_dE = ForwardDiff.derivative(E -> solve_cook_membrane(E=E), 1.0)
@show du_dE # linear elasticity: u ∝ 1/E, so du/dE = -u at E = 1
