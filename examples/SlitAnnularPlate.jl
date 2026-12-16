using FerriteShells, FerriteGmsh, LinearAlgebra, Printf, WriteVTK, CairoMakie
const gmsh = FerriteGmsh.gmsh

# Slit annular plate (Sze, Liu & Lo 2004) 10.1016/j.finel.2003.11.001
# n_r × n_θ Q9 mesh of the annulus a ≤ r ≤ b, built from four transfinite quarter-sectors.
function slit_annular_grid(a, b, n_r, n_θ)
    n_θ % 4 == 0 || throw(ArgumentError("n_θ = $n_θ must be a multiple of 4 (one block per quarter-sector)"))
    n_q = n_θ ÷ 4
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    g = gmsh.model.geo
    c   = g.addPoint(0, 0, 0)
    ang = (0.0, π/2, π, 3π/2, 2π)            # 2π and 0 coincide → the slit
    ip  = [g.addPoint(a*cos(θ), a*sin(θ), 0) for θ in ang]
    op  = [g.addPoint(b*cos(θ), b*sin(θ), 0) for θ in ang]
    radials = [g.addLine(ip[k], op[k]) for k in 1:5]
    surfs   = Int[]
    for k in 1:4
        ia = g.addCircleArc(ip[k], c, ip[k+1])
        oa = g.addCircleArc(op[k], c, op[k+1])
        s  = g.addPlaneSurface([g.addCurveLoop([radials[k], oa, -radials[k+1], -ia])])
        push!(surfs, s)
        g.mesh.setTransfiniteCurve(ia, n_q+1); g.mesh.setTransfiniteCurve(oa, n_q+1)
        g.mesh.setTransfiniteCurve(radials[k], n_r+1); g.mesh.setTransfiniteCurve(radials[k+1], n_r+1)
        g.mesh.setTransfiniteSurface(s); g.mesh.setRecombine(2, s)
    end
    g.synchronize()
    gmsh.model.addPhysicalGroup(2, surfs, -1, "plate")
    gmsh.model.addPhysicalGroup(1, [radials[1]], -1, "clamped")   # θ = 0 edge
    gmsh.model.addPhysicalGroup(1, [radials[5]], -1, "loaded")    # θ = 2π edge
    gmsh.model.mesh.generate(2); gmsh.model.mesh.setOrder(2)
    grid = togrid(); gmsh.finalize()
    return shell_grid(grid)                    # embed the planar Q9 grid into 3D (z = 0)
end

function assemble_global!(K, r, dh, scv, u, mat)
    n_e = ndofs_per_cell(dh); ke = zeros(n_e, n_e); re = zeros(n_e)
    asm = start_assemble(K, r)
    for cell in CellIterator(dh)
        fill!(ke, 0.0); fill!(re, 0.0)
        reinit!(scv, cell)
        u_e = u[celldofs(cell)]
        residuals_and_tangent_RM!(ke, re, scv, u_e, mat)
        assemble!(asm, celldofs(cell), ke, re)
    end
end

# Global u_z DOF of a node, from the interleaved :u block (3 dofs/node, node-major).
function nodal_uz_dof(dh, node_id)
    for cell in CellIterator(dh), (I, gid) in enumerate(getnodes(cell))
        gid == node_id && return celldofs(cell)[3I]
    end
    error("node $node_id not found in any cell")
end
nodal_uz(dh, u, node_id) = u[nodal_uz_dof(dh, node_id)]

"""
    deformed_mesh!(ax, grid, dh, u, quantity; scale=1.0, nsub=4, edgewidth=0.04) -> limits

Draw into `ax` the reference configuration (semi-transparent grey) and the deformed
configuration, displacements amplified by `scale`, coloured by `quantity(uₙ)` (viridis), both
with dark element edges. Returns the colour limits.

Both surfaces form a single mesh whose element edges are painted into the vertex colours:
CairoMakie depth-sorts the triangles within one mesh but not across plots, so this is what
keeps back faces and hidden edges correctly occluded.
"""
function deformed_mesh!(ax, grid, dh, u, quantity; scale=1.0, nsub=4, edgewidth=0.04)
    X = [n.x for n in getnodes(grid)]
    U = evaluate_at_grid_nodes(dh, u, :u)
    # Sub-grid on each cell, with an extra row `edgewidth` in from the cell boundary so the
    # dark boundary colour fades out over a thin band.
    ticks = [-1.0; -1 + 2edgewidth; range(-1, 1, nsub + 1)[2:end-1]; 1 - 2edgewidth; 1.0]
    m = length(ticks)
    X₀, Xd, q, edge, faces = Point3f[], Point3f[], Float64[], Bool[], Int[]
    for c in getcells(grid)
        ip = Ferrite.geometric_interpolation(typeof(c))
        nodes = Ferrite.get_node_ids(c)
        offset = length(X₀)
        for η in ticks, ξ in ticks
            N = [Ferrite.reference_shape_value(ip, Ferrite.Vec{2}((ξ, η)), i) for i in eachindex(nodes)]
            x = sum(N[i] * X[nodes[i]] for i in eachindex(nodes))
            uₓ = sum(N[i] * U[nodes[i]] for i in eachindex(nodes))
            push!(X₀, Point3f(x...)); push!(Xd, Point3f((x + scale * uₓ)...))
            push!(q, quantity(uₓ)); push!(edge, max(abs(ξ), abs(η)) > 1 - 1e-9)
        end
        for j in 1:m-1, i in 1:m-1
            k = offset + (j - 1) * m + i
            append!(faces, (k, k + 1, k + m + 1, k, k + m + 1, k + m))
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
    mesh!(ax, vcat(X₀, Xd), vcat(faces, faces .+ nv); color=vcat(c_ref, c_def), shading=NoShading)
    (lo, hi)
end

# geometry, material and reference load (Sze, Liu & Lo 2004): a=6, b=10, t=0.03,
# E=21e6, ν=0, max transverse line load q_max=0.8 (force / length) at the free edge.
a, b, t = 6.0, 10.0, 0.03
mat     = LinearElastic(21.0e6, 0.0, t)
q_max   = 0.8

# mesh and interpolation
grid = slit_annular_grid(a, b, 10, 80)   # the 10 × 80 mesh of Sze et al.
ip   = Lagrange{RefQuadrilateral, 2}()
qr   = QuadratureRule{RefQuadrilateral}(3)
fqr  = FacetQuadratureRule{RefQuadrilateral}(3)
scv  = ShellCellValues(qr, ip, ip; mitc=MITC9)

# degrees of freedom
dh = DofHandler(grid)
add!(dh, :u, ip^3)
add!(dh, :θ, ip^2)
close!(dh)

# boundary conditions: fully clamp the θ = 0 slit edge
ch = ConstraintHandler(dh)
add!(ch, Dirichlet(:u, getfacetset(grid, "clamped"), x -> zeros(3), [1,2,3]))
add!(ch, Dirichlet(:θ, getfacetset(grid, "clamped"), x -> zeros(2), [1,2]))
close!(ch)

# corner evaluation nodes on the loaded edge, labelled as in Sze et al.: A = inner (r=a), B = outer (r=b)
loaded_nodes = unique(vcat([collect(Ferrite.facets(grid.cells[c])[f])
                            for (c, f) in getfacetset(grid, "loaded")]...))
radius(nid)  = norm(grid.nodes[nid].x)
node_A = loaded_nodes[argmin(radius.(loaded_nodes))]
node_B = loaded_nodes[argmax(radius.(loaded_nodes))]

# reference load vector (full line load); the actual load is λ·F_ext
N_dofs = ndofs(dh)
f_ext  = zeros(N_dofs)
assemble_traction!(f_ext, dh, getfacetset(grid, "loaded"), ip, fqr, Ferrite.Vec{3}((0.0, 0.0, q_max)))

# Load-controlled Newton–Raphson with automatic load-increment cutback (Sze et al. 2004)
tol      = 1e-6
max_iter = 16
Δλ       = 0.05
Δλ_min   = 1e-6

K = allocate_matrix(dh)
r = zeros(N_dofs)
Δ = zeros(N_dofs)

pvd = paraview_collection("slit_annular_plate")
println("Slit annular plate (load control + cutback, $(getncells(grid)) cells)")
println("     λ    |   Δλ     |  u_z(A,inner) | u_z(B,outer) | iters")
VTKGridFile("slit_annular_plate-0", dh) do vtk
    write_solution(vtk, dh, zeros(N_dofs)); pvd[0.0] = vtk
end

u = zeros(N_dofs); u_conv = zeros(N_dofs); λ = 0.0; n_out = 0
trace = Tuple{Float64,Float64,Float64}[(0.0, 0.0, 0.0)]
while λ < 1.0 - 1e-12
    global u, u_conv, λ, Δλ, n_out
    Δλ    = min(Δλ, 1.0 - λ)
    λ_try = λ + Δλ
    u .= u_conv                              # restart this attempt from last converged state
    converged = false; n_iter = 0
    for iter in 1:max_iter
        assemble_global!(K, r, dh, scv, u, mat)
        @. r = r - λ_try * f_ext             # R(u) = R_int(u) − λ·f_ext
        apply_zero!(K, r, ch)
        res = norm(r)
        isfinite(res) && res < tol && (converged = true; n_iter = iter - 1; break)
        n_iter = iter
        Δ .= K \ r; apply_zero!(Δ, ch)
        u .-= Δ
    end
    if !converged
        Δλ /= 4
        Δλ < Δλ_min && (@warn "load increment below Δλ_min at λ=$λ; aborting"; break)
        continue
    end
    λ = λ_try; u_conv .= u; n_out += 1
    w_A, w_B = nodal_uz(dh, u, node_A), nodal_uz(dh, u, node_B)
    push!(trace, (λ, w_A, w_B))
    @printf("  %.5f | %.6f | %13.4f | %12.4f | %d\n", λ, Δλ, w_A, w_B, n_iter)
    VTKGridFile("slit_annular_plate-$n_out", dh) do vtk
        write_solution(vtk, dh, u); pvd[float(n_out)] = vtk
    end
    n_iter ≤ 5 && (Δλ *= 1.5) # grow the increment after an easy step
end
vtk_save(pvd)

# Sze, Liu & Lo (2004) Table 4a, 10×80 S4R elements: vertical deflections W_A (inner) and
# W_B (outer) at the slit tips against P/P_max.
ref_λ  = [0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
          0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]
ref_WA = [1.305, 2.455, 3.435, 4.277, 5.007, 5.649, 6.725, 7.602, 8.340, 8.974, 9.529, 10.023,
          10.468, 10.876, 11.257, 11.620, 11.970, 12.310, 12.642, 12.966, 13.282, 13.590, 13.891]
ref_WB = [1.789, 3.370, 4.720, 5.876, 6.872, 7.736, 9.160, 10.288, 11.213, 11.992, 12.661, 13.247,
          13.768, 14.240, 14.674, 15.081, 15.469, 15.842, 16.202, 16.550, 16.886, 17.212, 17.528]

λs, wA, wB = getindex.(trace, 1), getindex.(trace, 2), getindex.(trace, 3)
@printf("λ = 1: W_A = %.3f (ref 13.891), W_B = %.3f (ref 17.528)\n", wA[end], wB[end])

fig = Figure(size=(1200, 450))
ax_m = Axis3(fig[1, 1][1, 1]; aspect=:data, azimuth=1.4π, elevation=π/8,
             viewmode=:free, xypanelvisible=false, xzpanelvisible=false, yzpanelvisible=false)
ax_m.zoom_mult[] = 0.48   # :free view keeps the camera zoom; < 1 zooms in on the mesh
ax_m.axis_offset[] = Makie.Vec2d(0.0, -0.2)
hidedecorations!(ax_m); hidespines!(ax_m)
limits = deformed_mesh!(ax_m, grid, dh, u, uₙ -> uₙ[3])
Colorbar(fig[1, 1][2, 1]; colormap=:viridis, limits, label=L"\text{Vertical displacement } u_3 \text{ on a }\mathbb{Q}_2\; 10 \times 80\text{ mesh}",
         vertical=false, flipaxis=false)

ax = Axis(fig[1, 2], xlabel=rich("Vertical displacement ", rich("u", font=:italic), subscript("3"), " at the slit tips"),
          ylabel=rich("load factor ", rich("P", font=:italic), "/", rich("P", font=:italic), subscript("max")),
          title="Slit annular plate", titlefont=:bold)
lines!(ax, wA, λs; linewidth=2, label="A (inner)")
lines!(ax, wB, λs; linewidth=2, label="B (outer)")
scatter!(ax, ref_WA, ref_λ; color=:black, marker=:circle, markersize=8, label="Sze et al. (2004)")
scatter!(ax, ref_WB, ref_λ; color=:black, marker=:circle, markersize=8)
axislegend(ax, position=:rb)
xlims!(ax, 0, nothing); ylims!(ax, 0, 1.05)
colsize!(fig.layout, 1, Relative(0.5))
save(joinpath(@__DIR__, "..", "docs", "src", "images", "slit_annular_plate.png"), fig)
fig
