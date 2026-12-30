using FerriteShells,LinearAlgebra,Printf,WriteVTK

# Inflation of a patient-specific aorta with an isotropic Demiray material.
# Demonstration, there is no reference solution: the scanned shape is taken as stress-free,
# although the aorta was under pressure during the scan.
#
# Geometry: Vascular Model Repository, case 0071_H_AO_H, doi:10.25740/nr273fv0533
# (smoothed and remeshed, the lumen surface is used as the mid-surface). Its copyright notice is
# at the top of aorta_mesh/aorta_fine.inp.
# Units: mm and kPa.

# Demiray: ψ = a/(2b) (exp(b (I₁ - 3)) - 1)
struct Demiray{T}
    a::T
    b::T
end
(w::Demiray)(C) = w.a/(2w.b) * (exp(w.b*(tr(C) - 3)) - 1)

# internal minus follower-pressure forces, and the tangent. One material per cell
function assemble_all!(K, g, dh, scv, u, mats, p)
    n_e = ndofs_per_cell(dh)
    ke  = zeros(n_e, n_e); ge = zeros(n_e)
    asm = start_assemble(K, g)
    for cell in CellIterator(dh)
        fill!(ke, 0.0); fill!(ge, 0.0)
        reinit!(scv, cell)
        sd  = celldofs(cell)
        u_e = u[sd]
        residuals_and_tangent_RM!(ke, ge, scv, u_e, mats[cellid(cell)])
        assemble_pressure!(ge, scv, u_e, -p)
        assemble_pressure_tangent!(ke, scv, u_e, -p)
        assemble!(asm, sd, ke, ge)
    end
end

# largest principal stretch of the mid-surface in every cell: λ² is an eigenvalue of A⁻¹C
function max_stretch(dh, scv, u)
    map(CellIterator(dh)) do cell
        reinit!(scv, cell)
        a₁, a₂ = FerriteShells.covariant_basis(scv, 1, u[celldofs(cell)])
        C = inv(scv.A_metric[1]) ⋅ SymmetricTensor{2,2}((a₁⋅a₁, a₁⋅a₂, a₂⋅a₂))
        sqrt(tr(C)/2 + sqrt(max(tr(C)^2/4 - det(C), 0.0)))
    end
end

# mesh of 6-node triangles (3 mm, 1.5 mm in the branches) with all normals pointing outward
# (orient=true would flip half of them), and the local lumen radius of every cell, from VMTK
mesh   = joinpath(@__DIR__, "aorta_mesh", "aorta_fine")
grid   = get_ferrite_grid(mesh*".inp"; orient=false)
radius = parse.(Float64, eachline(mesh*"_radius.txt"))

# the nodes on the edge of every open end, one line per end
ends = [parse.(Int, split(line)) for line in eachline(mesh*"_ends.txt")]

# media, one-term model:
# source: Peirlinck et al. (2025), doi:10.1007/s00466-024-02515-y, Table 3 - node 2.
# Thickness is 10% of the diameter, but nowhere below that of the narrowest part of the aorta
a, b  = 30.46, 3.09
t_min = 1.77
t     = max.(0.2*radius, t_min)
mats  = [Hyperelastic(Demiray(a, b), tᵢ; incompressible=true) for tᵢ in t]

# interpolation and shell with shear treatment
ip  = Lagrange{RefTriangle, 2}()
qr  = QuadratureRule{RefTriangle}(2)
nf  = NodeFrames(grid, ip)
scv = ShellCellValues(qr, ip, ip; mitc=MITC6, frames=nf)

# degrees of freedom
dh = DofHandler(grid)
add!(dh, :u, ip^3)
add!(dh, :θ, ip^2)
close!(dh)

# displacement dofs of every node
udofs = zeros(Int, 3, getnnodes(grid))
for cell in CellIterator(dh)
    udofs[:, getnodes(cell)] = reshape(celldofs(cell)[dof_range(dh, :u)], 3, :)
end

# boundary conditions: every open end keeps its centre, its plane and the direction of its wall,
# but can widen. Fully clamped ends make the wall fold near the small branches.
# The nodes move only along the line r from the centre: uⱼ = rⱼ/rₖ uₖ, with rₖ the largest component
ch = ConstraintHandler(dh)
add!(ch, Dirichlet(:θ, Set(reduce(vcat, ends)), x -> zeros(2), [1,2]))
for nodes in ends
    centre = sum(grid.nodes[n].x for n in nodes)/length(nodes)
    for n in nodes
        r = grid.nodes[n].x - centre
        k = argmax(abs.(r))
        for j in setdiff(1:3, k)
            add!(ch, AffineConstraint(udofs[j,n], [udofs[k,n] => r[j]/r[k]], 0.0))
        end
    end
end
close!(ch); Ferrite.update!(ch, 0.0)

# storage
K = allocate_matrix(dh, ch)
g = zeros(ndofs(dh))
u = zeros(ndofs(dh))
mmHg      = 0.133322                          # kPa
pressures = 0:10:120                          # mmHg, saved
solutions = [zeros(ndofs(dh))]

# Newton-Raphson at pressure p, returns the number of iterations or nothing without convergence
function newton!(u, K, g, dh, ch, scv, mats, p; tol=1e-6, max_iter=12)
    for iters in 0:max_iter
        assemble_all!(K, g, dh, scv, u, mats, p)
        apply_zero!(K, g, ch)
        norm(g) < tol && return iters
        norm(g) < 1e6 || return nothing       # also catches NaN
        Δu = K \ g
        apply_zero!(Δu, ch)
        u .-= Δu
    end
end

# load control with automatic increment: extrapolate the last two solutions, cut back on failure
function inflate!(solutions, u, K, g, dh, ch, scv, mats, pressures; Δp=0.5, Δp_min=1e-3)
    p = p_old = 0.0; u_n = copy(u); u_old = copy(u)
    @printf("%-8s  %-5s  %-12s  %-11s\n", "p [mmHg]", "steps", "max |u| [mm]", "max stretch")
    for p_save in pressures[2:end]
        steps = 0
        while p < p_save
            p_new = p + Δp > p_save - 1e-6 ? float(p_save) : p + Δp
            u .= u_n
            p > 0 && (u .+= (u_n .- u_old).*(p_new - p)/(p - p_old))
            iters = newton!(u, K, g, dh, ch, scv, mats, p_new*mmHg)
            if iters === nothing
                Δp = (p_new - p)/3
                Δp < Δp_min && error("no convergence at p = $p_new mmHg")
                continue
            end
            iters ≤ 5 && (Δp *= 1.6)
            u_old .= u_n; u_n .= u; p_old = p; p = p_new; steps += 1
        end
        push!(solutions, copy(u))
        @printf("%-8d  %-5d  %-12.3f  %-11.4f\n", p_save, steps,
                maximum(norm, evaluate_at_grid_nodes(dh, u, :u)), maximum(max_stretch(dh, scv, u)))
        flush(stdout)
    end
end
@time inflate!(solutions, u, K, g, dh, ch, scv, mats, pressures)

# optional: write every load step for ParaView, in the current folder
save_vtk = false
if save_vtk
    pvd = paraview_collection("aorta")
    for (p, u) in zip(pressures, solutions)
        VTKGridFile("aorta-$p", dh) do vtk
            write_solution(vtk, dh, u)
            write_cell_data(vtk, t, "thickness")
            write_cell_data(vtk, max_stretch(dh, scv, u), "max_stretch"); pvd[p] = vtk
        end
    end
    close(pvd)
end
