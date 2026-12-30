using FerriteShells,LinearAlgebra,Printf,WriteVTK

# Inflation (80 to 120 mmHg) and deflation (80 to 0 mmHg) of a patient-specific aorta, with an
# estimated prestress.
# The scanned shape is taken as the shape at 80 mmHg. The stretch that is already in the wall is
# not measured: it is estimated such that the wall carries 80 mmHg with the shape of the scan.
# Demonstration, there is no reference solution. On a straight tube (thickness 0.14 R) the same
# estimate gives the hoop prestretch of membrane theory, 1.2944.
#
# Geometry: Vascular Model Repository, case 0071_H_AO_H, doi:10.25740/nr273fv0533
# (smoothed and remeshed, the lumen surface is used as the mid-surface). Its copyright notice is
# at the top of aorta_mesh/aorta_fine.inp.
# Units: mm and kPa.

# settings
inflate  = true             # from the scan to 120 mmHg
deflate  = true             # from the scan to 0 mmHg
save_vtk = false            # write every load step for ParaView, in the current folder

# Demiray with a prestretch: ψ = a/(2b) (exp(b (I₁ - 3)) - 1) with I₁ = C ⊡ B₀, where C is the
# deformation since the scan and B₀ holds the squared stretches already present in the scan
struct PrestretchedDemiray{T,S}
    a::T
    b::T
    B₀::S
end
(w::PrestretchedDemiray)(C) = w.a/(2w.b) * (exp(w.b*(C ⊡ w.B₀ - 3)) - 1)

# rotation that takes the unit vector n to the unit vector m
rotation(n, m) = one(n ⊗ n) - (n + m) ⊗ (n + m)/(1 + n⋅m) + 2m ⊗ n

# B₀ is known per cell, for the cell normal n. Turn it with the wall in every quadrature point:
# without this the prestress runs along a flat plane and the curved cells bulge
struct PrestretchedWall{T,V,S}
    a::T
    b::T
    thickness::T
    n::V
    B₀::S
end
FerriteShells.is_coupled(::PrestretchedWall) = true
function FerriteShells.section_response(w::PrestretchedWall, c, κ, γ, A_metric, A₁, A₂, G₃)
    R = rotation(w.n, G₃)
    mat = Hyperelastic(PrestretchedDemiray(w.a, w.b, symmetric(R ⋅ w.B₀ ⋅ R')), w.thickness; incompressible=true)
    FerriteShells.section_response(mat, c, κ, γ, A_metric, A₁, A₂, G₃)
end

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

# unit normal of every cell, averaged over the cell
function cell_normals(dh, scv)
    map(CellIterator(dh)) do cell
        reinit!(scv, cell)
        n = sum(scv.G₃)
        n/norm(n)
    end
end

# stretch of every cell since the scan, U = √C with C averaged over the cell and det(C) = 1
function cell_stretch(dh, scv, u, n)
    map(CellIterator(dh)) do cell
        reinit!(scv, cell)
        C = zero(SymmetricTensor{2,3})
        for q in 1:getnquadpoints(scv)
            a₁, a₂ = FerriteShells.covariant_basis(scv, q, u[celldofs(cell)])
            c = SymmetricTensor{2,2}((a₁⋅a₁, a₁⋅a₂, a₂⋅a₂))
            R = rotation(n[cellid(cell)], scv.G₃[q])
            C += FerriteShells.to_C_cart(FerriteShells.build_C3D(c, 0.0, 0.0, det(scv.A_metric[q])/det(c)),
                                         inv(FerriteShells.J_ref(scv.A₁[q], scv.A₂[q], scv.G₃[q])) ⋅ R)
        end
        sqrt(C/cbrt(det(C)))
    end
end

# add the stretch U to the prestretch, and the largest total stretch in the plane of the wall
add_stretch(U, B₀)  = symmetric(U ⋅ B₀ ⋅ U)
in_plane(B, n)      = (P = one(B) - otimes(n); symmetric(P ⋅ B ⋅ P))
total_stretch(B, n) = sqrt(maximum(eigvals(in_plane(B, n))))

# largest Cauchy stress in the plane of the wall, at the mid-surface: σ₁ = a exp(b (I₁ - 3)) (λ₁² - λₙ²),
# where the stretch λₙ along the normal n follows from zero stress through the thickness
cauchy_stress(B, n, a, b) = a*exp(b*(tr(B) - 3))*(total_stretch(B, n)^2 - n ⋅ B ⋅ n)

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
materials(B₀, n) = [PrestretchedWall(a, b, tᵢ, nᵢ, Bᵢ) for (tᵢ, nᵢ, Bᵢ) in zip(t, n, B₀)]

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
mmHg = 0.133322             # kPa

# Newton-Raphson at pressure p
function newton!(u, K, g, dh, ch, scv, mats, p; tol=1e-6, max_iter=25)
    for iters in 0:max_iter
        assemble_all!(K, g, dh, scv, u, mats, p)
        apply_zero!(K, g, ch)
        norm(g) < tol && return iters
        norm(g) < 1e6 || break                # also catches NaN
        Δu = K \ g
        apply_zero!(Δu, ch)
        u .-= Δu
    end
    error("no convergence at p = $(p/mmHg) mmHg")
end

# estimate the prestretch: start every step from the scan, solve, add the stretch to the
# prestretch, and forget the displacement. The last steps at 80 mmHg bring the shape closer to the scan
n  = cell_normals(dh, scv)
B₀ = fill(one(SymmetricTensor{2,3}), getncells(grid))
@printf("%-8s  %-5s  %-12s  %-12s  %-14s\n", "p [mmHg]", "iters", "max |u| [mm]", "median |u|", "max prestretch")
@time for p in [0.5; 1; 2; 4; 7; 10:4:30; 35:5:80; 80; 80; 80]
    fill!(u, 0.0)
    iters = newton!(u, K, g, dh, ch, scv, materials(B₀, n), p*mmHg)
    B₀   .= add_stretch.(cell_stretch(dh, scv, u, n), B₀)
    d = sort(norm.(evaluate_at_grid_nodes(dh, u, :u)))
    @printf("%-8.1f  %-5d  %-12.3f  %-12.3f  %-14.4f\n", p, iters, d[end], d[end÷2], maximum(total_stretch.(B₀, n)))
    flush(stdout)
end

# equilibrium at the scan. The displacement is the error of the estimate, ideally zero
mats      = materials(B₀, n)
pressures = Int[]                             # mmHg
solutions = Vector{Float64}[]
stretches = Vector{Float64}[]
stresses  = Vector{Float64}[]                 # kPa
function solve_and_store!(u, p)
    iters = newton!(u, K, g, dh, ch, scv, mats, p*mmHg)
    push!(pressures, p); push!(solutions, copy(u))
    B = add_stretch.(cell_stretch(dh, scv, u, n), B₀)
    push!(stretches, total_stretch.(B, n)); push!(stresses, cauchy_stress.(B, n, a, b))
    d = sort(norm.(evaluate_at_grid_nodes(dh, u, :u)))
    @printf("%-8d  %-5d  %-12.3f  %-12.3f  %-17.4f  %-16.1f\n", p, iters, d[end], d[end÷2],
            maximum(stretches[end]), maximum(stresses[end]))
    flush(stdout)
end
@printf("\n%-8s  %-5s  %-12s  %-12s  %-17s  %-16s\n", "p [mmHg]", "iters", "max |u| [mm]", "median |u|", "max total stretch", "max stress [kPa]")
fill!(u, 0.0)
solve_and_store!(u, 80)

# inflate, then deflate, both starting from the equilibrium at 80 mmHg. The ends stay in place, and
# the shape at 0 mmHg is unloaded but not free of stress
inflate && for p in 90:10:120
    solve_and_store!(u, p)
end
u .= solutions[1]
deflate && for p in 70:-10:0
    solve_and_store!(u, p)
end

# optional: one series for ParaView, with the pressure as time
if save_vtk
    pvd = paraview_collection("aorta_prestressed")
    for i in sortperm(pressures)
        VTKGridFile("aorta_prestressed-$(pressures[i])", dh) do vtk
            write_solution(vtk, dh, solutions[i])
            write_cell_data(vtk, t, "thickness")
            write_cell_data(vtk, total_stretch.(B₀, n), "prestretch")
            write_cell_data(vtk, stretches[i], "total_stretch")
            write_cell_data(vtk, stresses[i], "cauchy_stress"); pvd[pressures[i]] = vtk
        end
    end
    close(pvd)
end
