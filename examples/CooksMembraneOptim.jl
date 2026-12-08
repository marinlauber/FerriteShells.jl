using FerriteShells, ForwardDiff, SparseArrays, LinearAlgebra
using LinearSolve: LinearProblem, solve, UMFPACKFactorization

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

    # apply BCs and solve, (\) doesn't support Dual numbers (ForwardDiff)
    apply!(Ke, f, dbc)
    ue = solve(LinearProblem(Ke, f), UMFPACKFactorization()).u

    # extract solution at point
    ph = PointEvalHandler(grid, [Vec{3}((48.0, 52.0, 0.0))])
    return first(evaluate_at_points(ph, dh, ue, :u))
end

u_eval = solve_cook_membrane(E=1.0)
@show u_eval # ref is 23.95

du_dE = ForwardDiff.derivative(dE -> solve_cook_membrane(E=dE), 1.0)
@show du_dE # linear elasticity: u ∝ 1/E, so du/dE = -u at E = 1
