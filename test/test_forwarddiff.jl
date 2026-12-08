using ForwardDiff, SparseArrays
using LinearSolve: LinearProblem, solve, UMFPACKFactorization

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

function solve_shell(; E=1.0)
    # Define the corners of the shell domain and generate the grid
    corners = [Vec{2}(( 0.0,  0.0)), Vec{2}((48.0, 44.0)),
               Vec{2}((48.0, 60.0)), Vec{2}(( 0.0, 44.0))]
    grid = generate_grid(Quadrilateral, (8, 8), corners) |> shell_grid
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

@testset "ForwardDiff Tests" begin
    # solve the shell for E=1.0 and compute the sensitivity with respect to E
    u = solve_shell(E=1.0)
    # linear elastic should give du/de=-u
    dudE = ForwardDiff.derivative(dE -> solve_shell(E=dE), 1.0)
    @test dudE ≈ -u
end