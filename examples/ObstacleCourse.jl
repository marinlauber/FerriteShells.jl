using FerriteShells, CairoMakie, LinearAlgebra

# Axis label "<words> uᵢ<suffix>" in the default font, with the displacement symbol set as math.
_ulabel(words, i, suffix...) = rich(words, rich("u", font=:italic), subscript(string(i)), suffix...)

const IMG_DIR = joinpath(@__DIR__, "..", "docs", "src", "images")

configs = [
    (Triangle,               1, RefTriangle,      L"\mathbb{P}_1"),
    (Quadrilateral,          1, RefQuadrilateral, L"\mathbb{Q}_1"),
    (QuadraticTriangle,      2, RefTriangle,      L"\mathbb{P}_2"),
    (QuadraticQuadrilateral, 2, RefQuadrilateral, L"\mathbb{Q}_2"),
]

# RM/MITC shear treatment: MITC4/MITC9 for the quadrilateral family, MITC3/MITC6a for
# the triangle family (Lee & Bathe assumed-shear tying), selected by (element, order).
mitc_for(::Type{RefQuadrilateral}, order) = order == 1 ? MITC4 : MITC9
mitc_for(::Type{RefTriangle},      order) = order == 1 ? MITC3 : MITC6a

# Element quadrature: Gauss (order + 1)² on quads; on triangles degree 2·order, because
# Ferrite's degree-3 triangle rule has a negative centroid weight, which makes the ℙ₂ element
# stiffness indefinite.
shell_qr(::Type{RefQuadrilateral}, order) = QuadratureRule{RefQuadrilateral}(order + 1)
shell_qr(::Type{RefTriangle},      order) = QuadratureRule{RefTriangle}(2order)

# Reference-space bilinear patches tiling each cell, and whether a reference point lies on
# the cell boundary. Triangles are split into three quads around the centroid.
_patches(::Type{RefQuadrilateral}) = ((Ferrite.Vec{2}((-1.0, -1.0)), Ferrite.Vec{2}((1.0, -1.0)), Ferrite.Vec{2}((1.0, 1.0)), Ferrite.Vec{2}((-1.0, 1.0))),)
function _patches(::Type{RefTriangle})
    A, B, C, G = Ferrite.Vec{2}((1.0, 0.0)), Ferrite.Vec{2}((0.0, 1.0)), Ferrite.Vec{2}((0.0, 0.0)), Ferrite.Vec{2}((1/3, 1/3))
    ((A, (A+B)/2, G, (C+A)/2), (B, (B+C)/2, G, (A+B)/2), (C, (C+A)/2, G, (B+C)/2))
end
_on_boundary(::Type{RefQuadrilateral}, ξ) = max(abs(ξ[1]), abs(ξ[2])) > 1 - 1e-9
_on_boundary(::Type{RefTriangle}, ξ)      = min(ξ[1], ξ[2], 1 - ξ[1] - ξ[2]) < 1e-9

# Cyclic permutation of the coordinates that puts axis `up` on Makie's vertical axis.
_lift(x, up) = up == 3 ? Point3f(x[1], x[2], x[3]) : up == 2 ? Point3f(x[3], x[1], x[2]) : Point3f(x[2], x[3], x[1])

"""
    deformed_mesh!(ax, grid, dh, u, quantity; scale=nothing, up=3, nsub=4, edgewidth=0.04) -> (limits, scale)

Draw into `ax` the reference configuration (semi-transparent grey) and the deformed
configuration coloured by `quantity(uₙ)` (viridis), both with dark element edges. Axis
`up` is put on Makie's vertical axis. Displacements are amplified by `scale`; `nothing`
picks the factor that makes the largest displacement 15% of the model's largest extent.
Returns the colour limits and the scale factor used.

Both surfaces form a single mesh whose element edges are painted into the vertex colours:
CairoMakie depth-sorts the triangles within one mesh but not across plots, so this is what
keeps back faces and hidden edges correctly occluded.
"""
function deformed_mesh!(ax, grid, dh, u, quantity; scale=nothing, up=3, nsub=4, edgewidth=0.04)
    X = [n.x for n in getnodes(grid)]
    U = evaluate_at_grid_nodes(dh, u, :u)
    if scale === nothing
        L = maximum(maximum(x[i] for x in X) - minimum(x[i] for x in X) for i in 1:3)
        scale = 0.15L / maximum(norm, U)
    end

    # Sub-grid on each patch, with an extra row `edgewidth` in from the patch boundary so
    # the dark boundary colour fades out over a thin band.
    ticks = [0.0; edgewidth; range(0, 1, nsub + 1)[2:end-1]; 1 - edgewidth; 1.0]
    m = length(ticks)
    X₀, Xd, q, edge = Point3f[], Point3f[], Float64[], Bool[]
    faces = Int[]
    for c in getcells(grid)
        ip = Ferrite.geometric_interpolation(typeof(c))
        shape = Ferrite.getrefshape(ip)
        nodes = Ferrite.get_node_ids(c)
        for (P₁, P₂, P₃, P₄) in _patches(shape)
            offset = length(X₀)
            for t in ticks, s in ticks
                ξ = (1-s)*(1-t)*P₁ + s*(1-t)*P₂ + s*t*P₃ + (1-s)*t*P₄
                N = [Ferrite.reference_shape_value(ip, ξ, i) for i in eachindex(nodes)]
                x = sum(N[i] * X[nodes[i]] for i in eachindex(nodes))
                uₓ = sum(N[i] * U[nodes[i]] for i in eachindex(nodes))
                push!(X₀, _lift(x, up)); push!(Xd, _lift(x + scale * uₓ, up))
                push!(q, quantity(uₓ)); push!(edge, _on_boundary(shape, ξ))
            end
            for j in 1:m-1, i in 1:m-1
                k = offset + (j - 1) * m + i
                append!(faces, (k, k + 1, k + m + 1, k, k + m + 1, k + m))
            end
        end
    end
    faces = permutedims(reshape(faces, 3, :))
    nv = length(X₀)

    lo, hi = extrema(q)
    hi > lo || (hi = lo + 1)
    cmap = Makie.to_colormap(:viridis)
    c_ref = [e ? RGBAf(0.3, 0.3, 0.3, 0.6) : RGBAf(0.75, 0.75, 0.75, 0.3) for e in edge]
    c_def = [e ? RGBAf(0.15, 0.15, 0.15, 1.0) : Makie.interpolated_getindex(cmap, (qᵢ - lo) / (hi - lo))
             for (qᵢ, e) in zip(q, edge)]

    # Reference first: in a 2D axis faces are painted in order, so the deformed shape stays on top.
    mesh!(ax, vcat(X₀, Xd), vcat(faces, faces .+ nv); color=vcat(c_ref, c_def), shading=NoShading)
    (lo, hi), scale
end

# Undecorated axis for a deformed-mesh drawing: flat `Axis` for planar models, else `Axis3`.
function mesh_axis(gp; planar=false, azimuth=1.275π, elevation=π/8, kwargs...)
    ax = planar ? Axis(gp; aspect=DataAspect(), kwargs...) :
                  Axis3(gp; aspect=:data, azimuth, elevation,
                        xypanelvisible=false, xzpanelvisible=false, yzpanelvisible=false, kwargs...)
    hidedecorations!(ax); hidespines!(ax)
    ax
end

# LaTeX for a displacement magnification factor, in powers of ten when large.
function _scale_tex(scale)
    s = round(scale, sigdigits=2)
    e = floor(Int, log10(s))
    abs(e) < 3 ? string(s) : "$(round(s / 10.0^e, digits=1)) \\times 10^{$e}"
end

"""
    plot_deformed!(gp, grid, dh, u, quantity; planar=false, title="", label="", azimuth, elevation, kwargs...)

[`deformed_mesh!`](@ref) in its own axis at layout position `gp`, with a horizontal colorbar
labelled `label` below it. `title` is LaTeX math-mode source (without `\$`); the scale factor is
appended to it.
"""
function plot_deformed!(gp, grid, dh, u, quantity; planar=false, title="", label="",
                        azimuth=1.275π, elevation=π/8, kwargs...)
    ax = mesh_axis(gp[1, 1]; planar, azimuth, elevation)
    limits, scale = deformed_mesh!(ax, grid, dh, u, quantity; kwargs...)
    ax.title = Makie.latexstring(title, "\\;({\\times}$(_scale_tex(scale)))")
    Colorbar(gp[2, 1]; colormap=:viridis, limits, label, vertical=false, flipaxis=false)
    ax
end

# Total strain energy U = ½uᵀKu = ½fᵀu of a linear solve. Every constraint here is
# homogeneous (zero Dirichlet or φ_a = c·φ_b), so the reactions do no work and the identity
# holds with the `f` that `apply!` has condensed: its zeroed entries meet zero displacements.
# U - U_h = ½‖u - u_h‖²_E, a global measure converging at twice the energy-norm rate.
strain_energy(f, u) = dot(f, u) / 2

# Place the edge and face nodes of a Lagrange cell at the midpoints of its straight edges and
# its vertex centroid, so higher-order cells keep an affine edge parametrisation after the
# vertices are moved. Edge k joins vertices k and k+1, Ferrite's node order for ℙ₂ and ℚ₂.
function straighten_cell!(x, ids, nv)
    length(ids) > nv || return x
    for k in 1:nv
        x[ids[nv+k]] = (x[ids[k]] + x[ids[mod1(k + 1, nv)]]) / 2
    end
    length(ids) > 2nv && (x[ids[2nv+1]] = sum(x[ids[k]] for k in 1:nv) / nv)
    x
end

# Map of [0, 1] onto itself clustering points at both ends: s ↦ s^β / (s^β + (1-s)^β).
# Cells near an end shrink like s^(β-1); the midpoint stays at 1/2. β = 1 is the identity.
_grade(s, β) = s^β / (s^β + (1 - s)^β)

"""
    graded_unit_grid(primitive, (nx, ny), β)

`nx × ny` grid of `primitive` cells on the unit square, graded toward all four sides with
[`_grade`](@ref). Higher-order nodes sit at the midpoints of the graded edges, so a benchmark
that maps the square onto its geometry with a map affine along each parameter direction keeps
straight, affinely parametrised cell edges. Uniform refinement of a benchmark with corner
singularities (clamped–free corners, traction jumps) converges at a reduced rate whatever the
element order; the grading restores the optimal one.
"""
function graded_unit_grid(primitive, (nx, ny), β)
    unit = [Ferrite.Vec{2}((0.0, 0.0)), Ferrite.Vec{2}((1.0, 0.0)), Ferrite.Vec{2}((1.0, 1.0)), Ferrite.Vec{2}((0.0, 1.0))]
    g = generate_grid(primitive, (nx, ny), unit)
    x = [Ferrite.Vec{2}((_grade(n.x[1], β), _grade(n.x[2], β))) for n in getnodes(g)]
    for c in getcells(g)
        straighten_cell!(x, Ferrite.get_node_ids(c), length(Ferrite.vertices(c)))
    end
    Grid(getcells(g), Node.(x))
end

# Sparse Cholesky needs far less memory than LU, which is what bounds the reference resolution
# `NREF`. It applies where the constrained stiffness is positive definite; the thin pinched
# hemisphere is not, and falls back to LU.
function linsolve(K, f)
    F = cholesky(Symmetric(K); check=false)
    issuccess(F) ? F \ f : lu(K) \ f
end

"""
    create_cook_grid(nx, ny; primitive=Quadrilateral, β=1)

Cook's panel meshed with `nx × ny` cells, embedded in 3D, graded toward its sides by `β`
(see [`graded_unit_grid`](@ref)).
"""
function create_cook_grid(nx, ny; primitive=Quadrilateral, β=1.0)
    P₁, P₂, P₃, P₄ = Ferrite.Vec{2}((0.0, 0.0)), Ferrite.Vec{2}((48.0, 44.0)),
                     Ferrite.Vec{2}((48.0, 60.0)), Ferrite.Vec{2}((0.0, 44.0))
    shell_grid(graded_unit_grid(primitive, (nx, ny), β); map = function (n)
        s, t = n.x
        x = (1 - s) * (1 - t) * P₁ + s * (1 - t) * P₂ + s * t * P₃ + (1 - s) * t * P₄
        (x[1], x[2], 0.0)
    end)
end

function assemble_membrane!(K, r, dh, scv, u, mat)
    n = ndofs_per_cell(dh)
    ke = zeros(n, n)
    re  = zeros(n)
    assembler = start_assemble(K, r)
    for cell in CellIterator(dh)
        fill!(ke, 0.0); fill!(re, 0.0)
        reinit!(scv, cell) # prepares reference geometry
        u_e = u[celldofs(cell)]
        membrane_tangent!(ke, scv, u_e, mat)
        membrane_residuals!(re, scv, u_e, mat)
        assemble!(assembler, celldofs(cell), ke, re)
    end
end

function cooks_membrane_solve(n; primitive=Quadrilateral, order=1, element=RefQuadrilateral, β=1.0)
    # number of cells
    grid = create_cook_grid(2n, n; primitive, β)

    # facesets for boundary conditions
    addfacetset!(grid, "clamped", x -> norm(x[1]) ≈ 0.0)
    addfacetset!(grid, "traction", x -> norm(x[1]) ≈ 48.0)
    addnodeset!(grid, "nodes", x -> true)

    # interpolation order
    ip = Lagrange{element, order}()
    qr = shell_qr(element, order)

    # cell (shell) values
    scv = ShellCellValues(qr, ip, ip)
    fqr = FacetQuadratureRule{element}(order+1)

    # degrees of freedom for displacements (pure membrane test)
    dh = DofHandler(grid)
    add!(dh, :u, ip^3)
    close!(dh)

    # material model
    mat = LinearElastic(1.0, 1/3)

    # boundary conditions
    dbc = ConstraintHandler(dh)
    add!(dbc, Dirichlet(:u, getfacetset(dh.grid, "clamped"), x -> zero(x), [1,2,3]))
    add!(dbc, Dirichlet(:u, getnodeset(dh.grid, "nodes"),    x -> [0.0], [3]))
    close!(dbc)

    # stiffness matrix and residuals vector construction and assembly
    Ke = allocate_matrix(dh)
    f = zeros(ndofs(dh))
    assemble_membrane!(Ke, f, dh, scv, zeros(ndofs(dh)), mat)

    # traction force assembly, force of 1N on the face, split into 16 units (length of face)
    assemble_traction!(f, dh, getfacetset(grid, "traction"), ip, fqr, (0.0, 1.0/16, 0.0))

    # apply BCs and solve (\) figures out the best linear solver to use
    apply!(Ke, f, dbc)
    ue = linsolve(Ke, f)
    # extract solution at point
    ph     = PointEvalHandler(grid, [Ferrite.Vec{3}((48.0, 52.0, 0.0))])
    u_eval = first(evaluate_at_points(ph, dh, ue, :u))
    return u_eval[2], dh, ue, strain_energy(f, ue)
end

# Scordelis-Lo roof — Reissner-Mindlin shell (1/4)
"""
    scordelis_lo_grid(ns; primitive=Quadrilateral, β=1)

`ns × ns` cells over the roof's (θ, x) parameter rectangle, mapped onto the cylinder and
graded toward the free edges and the diaphragms by `β` (see [`graded_unit_grid`](@ref)).
"""
function scordelis_lo_grid(ns; primitive=Quadrilateral, β=1.0)
    R_sl, L_sl, Φ_sl = 25.0, 50.0, 40π/180
    g = shell_grid(graded_unit_grid(primitive, (ns, ns), β);
                   map = n -> (θ = -Φ_sl + 2Φ_sl * n.x[1]; (L_sl * n.x[2], R_sl * cos(θ), R_sl * sin(θ))))
    addnodeset!(g, "diaphragm", x -> x[1] ≈ 0.0 || x[1] ≈ L_sl)
    addnodeset!(g, "ref_point", x -> abs(x[1] - L_sl/2) < 1e-8 && abs(x[2] - R_sl*cos(Φ_sl)) < 1e-8 &&
                                     abs(x[3] - R_sl*sin(Φ_sl)) < 1e-8)
    return g
end

function scordelis_lo_solve(ns; primitive=Quadrilateral, order=1, element=RefQuadrilateral, β=1.0)
    ip  = Lagrange{element, order}()
    qr  = shell_qr(element, order)
    scv = ShellCellValues(qr, ip, ip; mitc=mitc_for(element, order))
    mat = LinearElastic(4.32e8, 0.0, 0.25)

    grid = scordelis_lo_grid(ns; primitive, β)
    nf   = NodeFrames(grid, ip)  # per-node averaged frames (curved-shell frame consistency)
    dh   = DofHandler(grid)
    add!(dh, :u, ip^3); add!(dh, :θ, ip^2); close!(dh)
    n_base = getnbasefunctions(ip)

    K  = allocate_matrix(dh)
    f  = zeros(ndofs(dh))
    asmb = start_assemble(K, zeros(ndofs(dh)))
    ke = zeros(5n_base, 5n_base); re = zeros(5n_base); fe = zeros(5n_base)
    q_sl = Ferrite.Vec{3}((0.0, -90.0, 0.0))
    for cell in CellIterator(dh)
        fill!(ke, 0.0); fill!(re, 0.0); fill!(fe, 0.0)
        reinit!(scv, cell, nf)
        u0 = zeros(5n_base)
        tangent_RM!(ke, scv, u0, mat)
        sd = celldofs(cell)
        assemble!(asmb, sd, ke, re)
        for qp in 1:getnquadpoints(scv)
            ξ  = scv.qr.points[qp]; dΩ = scv.detJdV[qp]
            for I in 1:n_base
                NI = Ferrite.reference_shape_value(ip, ξ, I)
                @views fe[3I-2:3I] .+= NI * q_sl * dΩ
            end
        end
        @views f[sd] .+= fe
    end

    dbc = ConstraintHandler(dh)
    add!(dbc, Dirichlet(:u, getnodeset(grid, "diaphragm"), x -> zeros(2), [2, 3]))
    # The diaphragms leave the axial u_x free, so K keeps a rigid-body translation along x
    # (cond ~1e17). u_x = 0 holds exactly at mid-span by symmetry; "ref_point" is mid-span.
    add!(dbc, Dirichlet(:u, getnodeset(grid, "ref_point"), x -> 0.0, [1]))
    close!(dbc); Ferrite.update!(dbc, 0.0); apply!(K, f, dbc)

    u_sol = linsolve(K, f)

    ref_nodes = collect(getnodeset(grid, "ref_point"))
    @assert length(ref_nodes) == 1
    for cell in CellIterator(dh)
        for (I, gid) in enumerate(getnodes(cell))
            if gid == ref_nodes[1]
                cd = celldofs(cell)
                return -u_sol[cd[3I-1]], dh, u_sol, strain_energy(f, u_sol)  # y-component of :u
            end
        end
    end
    error("ref_point node not found in any cell")
end

# Solvers return (monitored displacement, dh, u, strain energy); `measure` picks the value.
displacement(r) = r[1]
energy(r)       = r[4]

# Run `solve` for every element configuration over the resolutions `N`, returning per
# configuration the measured values and the number of DOFs of each mesh.
function sweep(solve, N; measure=displacement, mesh=(;))
    map(configs) do (prim, order, elem, _)
        out = [(measure(r), ndofs(r[2])) for r in (solve(n; primitive=prim, order=order, element=elem, mesh...) for n in N)]
        first.(out), last.(out)
    end
end

# Relative error against `uref` on a log-log axis, dropping exact zeros (the reference mesh itself).
function error_lines!(ax, nd, res, uref; kwargs...)
    e = abs.(res .- uref) ./ abs(uref)
    keep = e .> 0
    lines!(ax, nd[keep], e[keep]; linewidth=2, kwargs...)
end

# Guide lines for O(hʳ), drawn against DOFs: in 2D h ∝ DOFs^(-1/2), so the slope is -r/2.
function rate_guides!(ax, x₀, x₁, e₀; rates=(2, 4), linestyles=(:dot, :dashdot))
    for (r, ls) in zip(rates, linestyles)
        lines!(ax, [x₀, x₁], [e₀, e₀ * (x₁ / x₀)^(-r / 2)]; color=:black, linestyle=ls, linewidth=1, label=L"O(h^%$r)")
    end
end

# Pinched cylinder — Reissner-Mindlin shell (1/8 symmetry model)
function pinched_cylinder_grid(ns, na; primitive=Quadrilateral)
    g = shell_grid(generate_grid(primitive, (ns, na), Ferrite.Vec{2}((0.0, 0.0)), Ferrite.Vec{2}((π/2, 600.0/2)));
                map = n -> (n.x[2], 300.0 * sin(n.x[1]), 300.0 * cos(n.x[1])))
    addnodeset!(g, "diaphragm", x -> x[1] ≈ 0.0)
    addnodeset!(g, "sym_axial", x -> x[1] ≈ 600.0/2)
    addnodeset!(g, "sym_theta0", x -> abs(x[2]) < 1e-6)
    addnodeset!(g, "sym_theta90", x -> abs(x[3]) < 1e-6)
    addnodeset!(g, "load_point", x -> x[1] ≈ 600.0/2 && abs(x[2]) < 1e-6 && abs(x[3] - 300.0) < 1e-6)
    return g
end

function solver_pinched_cylinder(n; primitive=Quadrilateral, order=1, element=RefQuadrilateral)
    # interplation space
    ip  = Lagrange{element, order}()
    qr  = shell_qr(element, order)
    scv = ShellCellValues(qr, ip, ip; mitc=mitc_for(element, order))

    # material
    mat = LinearElastic(3.0e6, 0.3, 3.0)

    # make grid
    grid = pinched_cylinder_grid(n, n; primitive=primitive)
    nf   = NodeFrames(grid, ip)  # per-node averaged frames (curved-shell frame consistency)

    # degrees of freedom
    dh   = DofHandler(grid)
    add!(dh, :u, ip^3)
    add!(dh, :θ, ip^2)
    close!(dh)

    # assembly
    n_base = getnbasefunctions(ip)
    K  = allocate_matrix(dh)
    f  = zeros(ndofs(dh))
    asmb = start_assemble(K, zeros(ndofs(dh)))
    ke = zeros(5n_base, 5n_base); re = zeros(5n_base)

    for cell in CellIterator(dh)
        fill!(ke, 0.0); fill!(re, 0.0)
        reinit!(scv, cell, nf)
        u0 = zeros(5n_base)
        tangent_RM!(ke, scv, u0, mat)
        sd = celldofs(cell)
        assemble!(asmb, sd, ke, re)
    end

    apply_pointload!(f, dh, "load_point", Ferrite.Vec{3}((0.0, 0.0, -1/4)))

    dbc = ConstraintHandler(dh)
    add!(dbc, Dirichlet(:u, getnodeset(grid, "diaphragm"),   x -> zeros(2), [2, 3]))
    add!(dbc, Dirichlet(:u, getnodeset(grid, "sym_axial"),   x -> 0.0, [1]))
    add!(dbc, Dirichlet(:u, getnodeset(grid, "sym_theta0"),  x -> 0.0, [2]))
    add!(dbc, Dirichlet(:u, getnodeset(grid, "sym_theta90"), x -> 0.0, [3]))
    add!(dbc, Dirichlet(:θ, getnodeset(grid, "sym_theta0"),  x -> 0.0, [2]))
    add!(dbc, Dirichlet(:θ, getnodeset(grid, "sym_theta90"), x -> 0.0, [2]))
    add!(dbc, Dirichlet(:θ, getnodeset(grid, "sym_axial"),   x -> 0.0, [1]))
    close!(dbc); Ferrite.update!(dbc, 0.0); apply!(K, f, dbc)

    u_sol = linsolve(K, f)

    # extract solution at point
    ph     = PointEvalHandler(grid, [Ferrite.Vec{3}(([300.0, 0.0, 300.0]))])
    u_eval = first(evaluate_at_points(ph, dh, u_sol, :u))
    return -u_eval[3], dh, u_sol, strain_energy(f, u_sol)
end

# Pinched hemisphere — Reissner-Mindlin shell (1/8 symmetry model)
#
# NOTE: as of this writing, even master's validated PinchedHemisphere.jl example
# (single Q9+MITC9 config, n=32) returns u_x(A) ≈ 3.7e-4 against the 0.0924
# reference — off by ~250x, not just "slow convergence". There is no regression
# test covering this benchmark. Treat results from this function as unverified
# until that is separately investigated.
function hemisphere_grid(n; primitive=Quadrilateral)
    R=10.0; θ_hole_deg=18.0; θ_min = θ_hole_deg * π / 180
    g = shell_grid(generate_grid(primitive, (n, n), Ferrite.Vec{2}((θ_min, 0.0)), Ferrite.Vec{2}((π/2, π/2)));
                   map = nd -> (R*sin(nd.x[1])*cos(nd.x[2]), R*sin(nd.x[1])*sin(nd.x[2]), R*cos(nd.x[1])))
    addfacetset!(g, "sym_phi0",  x -> abs(x[2]) < 1e-10)
    addfacetset!(g, "sym_phi90", x -> abs(x[1]) < 1e-10)
    addnodeset!(g, "sym_phi0_n",  x -> abs(x[2]) < 1e-9)
    addnodeset!(g, "sym_phi90_n", x -> abs(x[1]) < 1e-9)
    addnodeset!(g, "load_A", x -> abs(x[3]) < 1e-6 && abs(x[2]) < 1e-6 && x[1] > 0.5R)
    addnodeset!(g, "load_B", x -> abs(x[3]) < 1e-6 && abs(x[1]) < 1e-6 && x[2] > 0.5R)
    return g
end

function solve_pinched_hemisphere(n; primitive=Quadrilateral, order=1, element=RefQuadrilateral)
    # interplation space
    ip  = Lagrange{element, order}()
    qr  = shell_qr(element, order)
    scv = ShellCellValues(qr, ip, ip; mitc=mitc_for(element, order))

    # material
    mat = LinearElastic(6.825e7, 0.3, 0.04)

    # make grid amd a NodeFrame
    grid = hemisphere_grid(n; primitive=primitive)
    nf = NodeFrames(grid, ip)

    # degrees of freedom
    dh = DofHandler(grid)
    add!(dh, :u, ip^3)
    add!(dh, :θ, ip^2)
    close!(dh)

    # boundary conditions
    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getfacetset(grid, "sym_phi0"),  x -> 0.0, [2]))
    add!(ch, Dirichlet(:u, getfacetset(grid, "sym_phi90"), x -> 0.0, [1]))
    add_director_symmetry!(ch, dh, nf, "sym_phi0_n",  Ferrite.Vec{3}((0.0, 1.0, 0.0)))
    add_director_symmetry!(ch, dh, nf, "sym_phi90_n", Ferrite.Vec{3}((1.0, 0.0, 0.0)))
    close!(ch); Ferrite.update!(ch, 0.0)

    #  allocate matrices and vectors
    n_base = getnbasefunctions(ip)
    K      = allocate_matrix(dh, ch)   # ch: the affine constraints add coupling entries
    f      = zeros(ndofs(dh))
    ke     = zeros(5n_base, 5n_base)
    re     = zeros(5n_base)

    # assemble once
    asm = start_assemble(K, zeros(ndofs(dh)))
    for cell in CellIterator(dh)
        fill!(ke, 0.0)
        reinit!(scv, cell, nf)   # per-node frames — the frame the symmetry BC is written in
        u0 = zeros(5n_base)
        tangent_RM!(ke, scv, u0, mat)
        assemble!(asm, celldofs(cell), ke, re)
    end

    # apply loading
    apply_pointload!(f, dh, "load_A", Ferrite.Vec{3}((-1.0, 0.0, 0.0)))
    apply_pointload!(f, dh, "load_B", Ferrite.Vec{3}(( 0.0, 1.0, 0.0)))
    apply!(K, f, ch)

    #solve and time it
    u_sol = linsolve(K, f)
    apply!(u_sol, ch)   # recover the affine-constrained φ DOFs

    # extract solution at point
    ph     = PointEvalHandler(grid, [grid.nodes[first(grid.nodesets["load_A"])].x])
    u_eval = first(evaluate_at_points(ph, dh, u_sol, :u))
    return -u_eval[1], dh, u_sol, strain_energy(f, u_sol)
end

# Partly clamped hyperbolic paraboloid — Reissner-Mindlin shell
# Lee & Bathe (2005), Comput. Struct. 83:69-90, §3.4.2 / Chapelle-Bathe locking benchmark.
# Surface z = x²-y² on [-1/2,1/2]², clamped along one straight edge (here y=-1/2), free
# elsewhere, self-weight load q=80/area. Reference u_z at the midpoint of the opposite free
# edge is quoted in the literature as ≈ -9.3137e-5 and ≈ -9.3355e-5 (two independent fine-mesh
# solutions, clamped edge x=∓1/2 there); by the surface's own 90°-rotation+z-flip symmetry the
# clamped-edge choice doesn't change the value at the corresponding point.
function hp_grid(ns; primitive=Quadrilateral, β=1.0)
    L_hp = 1.0
    g = shell_grid(graded_unit_grid(primitive, (ns, ns), β);
                   map = n -> (x = L_hp * (n.x[1] - 1/2); y = L_hp * (n.x[2] - 1/2); (x, y, x^2 - y^2)))
    addfacetset!(g, "clamped", x -> x[2] ≈ -L_hp/2)
    return g
end

function solve_hyperbolic_paraboloid(n; primitive=Quadrilateral, order=1, element=RefQuadrilateral, β=1.0)
    ip  = Lagrange{element, order}()
    qr  = shell_qr(element, order)
    scv = ShellCellValues(qr, ip, ip; mitc=mitc_for(element, order))
    mat = LinearElastic(2e11, 0.3, 0.01)

    grid = hp_grid(n; primitive, β)
    nf   = NodeFrames(grid, ip)  # per-node averaged frames (curved-shell frame consistency)
    dh   = DofHandler(grid)
    add!(dh, :u, ip^3); add!(dh, :θ, ip^2); close!(dh)
    n_base = getnbasefunctions(ip)

    K  = allocate_matrix(dh)
    f  = zeros(ndofs(dh))
    asmb = start_assemble(K, zeros(ndofs(dh)))
    ke = zeros(5n_base, 5n_base); re = zeros(5n_base); fe = zeros(5n_base)
    q_hp = Ferrite.Vec{3}((0.0, 0.0, -80.0))
    for cell in CellIterator(dh)
        fill!(ke, 0.0); fill!(re, 0.0); fill!(fe, 0.0)
        reinit!(scv, cell, nf)
        u0 = zeros(5n_base)
        tangent_RM!(ke, scv, u0, mat)
        sd = celldofs(cell)
        assemble!(asmb, sd, ke, re)
        for qp in 1:getnquadpoints(scv)
            ξ  = scv.qr.points[qp]; dΩ = scv.detJdV[qp]
            for I in 1:n_base
                NI = Ferrite.reference_shape_value(ip, ξ, I)
                @views fe[3I-2:3I] .+= NI * q_hp * dΩ
            end
        end
        @views f[sd] .+= fe
    end

    dbc = ConstraintHandler(dh)
    add!(dbc, Dirichlet(:u, getfacetset(grid, "clamped"), x -> zero(x), [1,2,3]))
    add!(dbc, Dirichlet(:θ, getfacetset(grid, "clamped"), x -> zeros(2), [1,2]))
    close!(dbc); Ferrite.update!(dbc, 0.0); apply!(K, f, dbc)

    u_sol = linsolve(K, f)

    # midpoint of the free edge opposite the clamped one
    ph     = PointEvalHandler(grid, [Ferrite.Vec{3}((0.0, 0.5, -0.25))])
    u_eval = first(evaluate_at_points(ph, dh, u_sol, :u))
    return u_eval[3], dh, u_sol, strain_energy(f, u_sol)
end

const Q2 = (primitive=QuadraticQuadrilateral, order=2, element=RefQuadrilateral)

# Resolution of the ℚ₂ reference solve. Quadratic triangles converge slowly on the curved
# shells, so the reference must be finer than every plotted mesh by a clear margin: at
# n = 128 the ℚ₂ roof and paraboloid solutions are still 1e-5–3e-5 from their limits.
const NREF = 192

# Per-benchmark plot settings: the solver, its monitored quantity and published reference,
# the axes, how to draw the deformed mesh (`planar`, `scale`, `up`), where its inset sits in
# the overview, and `mesh`, keywords passed to every solve. The grading exponents `β` give the
# optimal energy rates (h² for linear, h⁴ for quadratic elements) over each plotted range;
# uniform meshes stall near h^1.4 on these three at the corner singularities.
const COOK = (solve=cooks_membrane_solve, ref=23.95, quantity=u -> u[2], label=L"u_2",
    title="Cook's membrane", heading="Convergence of vertical tip displacement",
    ylabel=_ulabel("vertical tip displacement ", 2), ylims=(0, 30), legend=:rb,
    planar=true, scale=1.0, up=3, inset=(halign=0.02, valign=0.05), mesh=(β=2.5,))
const SCORDELIS_LO = (solve=scordelis_lo_solve, ref=0.3024, quantity=u -> u[2], label=L"u_2",
    title="Scordelis-Lo roof", heading="Convergence of vertical tip displacement",
    ylabel=_ulabel("vertical displacement ", 2), ylims=(0, 0.35), legend=:rb,
    planar=false, scale=nothing, up=2, inset=(halign=0.02, valign=0.05), mesh=(β=1.5,))
const PINCHED_CYLINDER = (solve=solver_pinched_cylinder, ref=1.8248e-5, quantity=u -> u[3], label=L"u_3",
    title="Pinched cylinder", heading="Convergence of vertical displacement under the load",
    ylabel=_ulabel("vertical displacement ", 3), ylims=(0, 2e-5), legend=:rb,
    planar=false, scale=nothing, up=3, inset=(halign=0.02, valign=0.05), mesh=(;))
const PINCHED_HEMISPHERE = (solve=solve_pinched_hemisphere, ref=0.0924, quantity=u -> u[1], label=L"u_1",
    title="Pinched hemisphere", heading="Convergence of horizontal displacement at A",
    ylabel=_ulabel("horizontal displacement ", 1, " at ", rich("A", font=:italic)), ylims=(0, 0.1), legend=:rb,
    planar=false, scale=nothing, up=3, inset=(halign=0.35, valign=0.05), mesh=(;))
const HYPERBOLIC_PARABOLOID = (solve=solve_hyperbolic_paraboloid, ref=-9.335e-5, quantity=u -> u[3], label=L"u_3",
    title="Hyperbolic paraboloid", heading="Convergence of vertical displacement",
    ylabel=_ulabel("vertical displacement ", 3, " at free-edge midpoint"), ylims=(-1.1e-4, 0), legend=:rt,
    planar=false, scale=nothing, up=3, inset=(halign=0.02, valign=0.95), mesh=(β=1.5,))

"""
    benchmark_figure(c, N, file; measure=displacement)

Three-panel figure for benchmark `c`, every mesh built with the options `c.mesh`: the deformed
ℚ₂ mesh (n = 8) with a horizontal colorbar; the measured value against the number of elements;
and its relative error against a ℚ₂ n = `NREF` solve versus DOFs, with O(h²) and O(h⁴)
guides. `measure=displacement` monitors the benchmark's point displacement against its
published reference; `measure=energy` the total strain energy, which has no published
reference. Saved as `file` in `IMG_DIR`.
"""
function benchmark_figure(c, N, file; measure=displacement)
    is_disp = measure === displacement
    fig = Figure(size=(1200, 450))
    ax1 = Axis(fig[1, 2], xlabel="Number of elements", ylabel=is_disp ? c.ylabel : "Total strain energy")
    ax2 = Axis(fig[1, 3], xscale=log10, yscale=log10, xlabel="Number of DOFs", ylabel="Relative error")
    Label(fig[1, 2:3, Top()], is_disp ? c.heading : "Convergence of total strain energy", font=:bold, padding=(0, 0, 4, 0))
    is_disp && hlines!(ax1, c.ref, 0, maximum(N), color=:black, linestyle=:dash, label="Reference", linewidth=2)

    # Rates are measured against a fine ℚ₂ solve of the same discrete model: the published
    # references carry too few digits, and the model's own limit differs from them slightly.
    uref = measure(c.solve(NREF; Q2..., c.mesh...))
    results = sweep(c.solve, N; measure, c.mesh)
    for ((res, nd), (_, _, _, label)) in zip(results, configs)
        lines!(ax1, N, res, label=label, linewidth=2)
        error_lines!(ax2, nd, res, uref)
    end
    nd_min = minimum(minimum(last(r)) for r in results)
    rate_guides!(ax2, nd_min, 100nd_min, 1.0)

    _, dh, u = c.solve(8; Q2..., c.mesh...)
    plot_deformed!(fig[1, 1], dh.grid, dh, u, c.quantity; c.planar, c.scale, c.up, title="\\mathbb{Q}_2", c.label)
    axislegend(ax1, position=c.legend); axislegend(ax2, position=:lb)
    xlims!(ax1, 0, maximum(N))
    is_disp && ylims!(ax1, c.ylims...)
    save(joinpath(IMG_DIR, file), fig)
    fig
end

cooks_membrane()        = benchmark_figure(COOK, [2, 4, 8, 16, 32], "cooks_membrane_convergence.png")
scordelis_lo_roof()     = benchmark_figure(SCORDELIS_LO, [8, 16, 32, 64, 128], "scordelis_lo_roof_convergence.png")
pinched_cylinder()      = benchmark_figure(PINCHED_CYLINDER, [4, 8, 16, 32], "pinched_cylinder_convergence.png")
pinched_hemisphere()    = benchmark_figure(PINCHED_HEMISPHERE, [4, 8, 16, 32], "pinched_hemisphere_convergence.png")
hyperbolic_paraboloid() = benchmark_figure(HYPERBOLIC_PARABOLOID, [8, 16, 32, 64], "hyperbolic_paraboloid_convergence.png")
scordelis_lo_roof_energy()     = benchmark_figure(SCORDELIS_LO, [8, 16, 32, 64, 128], "scordelis_lo_roof_energy_convergence.png"; measure=energy)
hyperbolic_paraboloid_energy() = benchmark_figure(HYPERBOLIC_PARABOLOID, [8, 16, 32, 64], "hyperbolic_paraboloid_energy_convergence.png"; measure=energy)

"""
    convergence_overview()

Convergence of every benchmark except the Scordelis-Lo roof, one column per benchmark. Top:
the monitored displacement against the published reference, with an inset of the deformed
ℚ₂ mesh (n = 8). Bottom: relative error against a ℚ₂ n = `NREF` solve versus DOFs, with
O(h²) and O(h⁴) guides.
"""
function convergence_overview()
    N = [8, 16, 32, 64]
    cases = [COOK, PINCHED_CYLINDER, PINCHED_HEMISPHERE, HYPERBOLIC_PARABOLOID]

    fig = Figure(size=(1800, 850))
    for (k, c) in enumerate(cases)
        gp = fig[1, k]
        ax = Axis(gp, xlabel="Number of elements", ylabel=c.ylabel, title=c.title)
        ax_e = Axis(fig[2, k], xscale=log10, yscale=log10, xlabel="Number of DOFs",
                    ylabel=L"|u_h - u_\text{ref}| / |u_\text{ref}|")
        hlines!(ax, c.ref, 0, maximum(N); color=:black, linestyle=:dash, label="Reference", linewidth=2)

        # Rates are measured against a fine ℚ₂ solve of the same discrete model: the published
        # references carry too few digits, and the model's own limit differs from them slightly.
        uref = first(c.solve(NREF; Q2..., c.mesh...))
        results = sweep(c.solve, N; c.mesh)
        for ((res, nd), (_, _, _, label)) in zip(results, configs)
            lines!(ax, N, res; label, linewidth=2)
            error_lines!(ax_e, nd, res, uref)
        end
        hlines!(ax_e, abs(c.ref - uref) / abs(uref); color=:gray50, linestyle=:dash, linewidth=1,
                label="Published reference")
        nd_min = minimum(minimum(last(r)) for r in results)
        rate_guides!(ax_e, nd_min, 10nd_min, 0.5)
        k == 1 && axislegend(ax, position=:rb)
        k == 1 && axislegend(ax_e, position=:lb)
        xlims!(ax, 0, maximum(N))
        ylims!(ax, c.ylims...)

        _, dh, u = c.solve(8; Q2..., c.mesh...)
        inset = mesh_axis(gp; planar=c.planar, width=Relative(0.45), height=Relative(0.45), c.inset...)
        deformed_mesh!(inset, dh.grid, dh, u, c.quantity; c.scale, c.up)
    end
    save(joinpath(IMG_DIR, "convergence_overview.png"), fig)
    fig
end

cooks_membrane()
# scordelis_lo_roof()
# pinched_cylinder()
# pinched_hemisphere()
# hyperbolic_paraboloid()
# scordelis_lo_roof_energy()
# hyperbolic_paraboloid_energy()
# convergence_overview()
