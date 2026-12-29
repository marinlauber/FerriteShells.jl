```@meta
DocTestSetup = :(using FerriteShells)
```

# FerriteShells

## Introduction

This package provides helper functions to assemble the different terms in the weak form of most classical shell formulations — C⁰ Kirchhoff–Love linear, C⁰ Koiter (non-linear Kirchhoff–Love), Reissner–Mindlin, and Naghi (non-linear Reissner–Mindlin) shells.
Specifically, the classical membrane, bending, and shear contributions to the residuals and the consistent tangent stiffness matrix can be integrated and used with [Ferrite.jl](https://ferrite-fem.github.io/Ferrite.jl/stable/).

!!! note
    This package assumes that the shell is defined by a 2D mesh embeded in 3D space `Grid{3, P, T}` where `P<:Union{Triangle, Quadrilateral, QuadraticTriangle, QuadraticQuadrilateral}`. To embed Ferrte's `generate_grid` into 3D space, we provide a simple helper function `shell_grid(grid::Grid{2, P, T}; map) -> Grid{3, P, T}` , where the `map` can be used to map the 2D grid into 3D space.

Some formulation that can be assembled with this package:

Function | Membrane | Kirchhoff–Love | Reissner–Mindlin
:------------ | :-------------| :-------------| :-------------
linear | ✓ | ✓ | ✓
non-linear | ✓ | ✓ | ✓
`Lagrange{RefTriangle, 1}` (T3) | ✓ | ✗ | ✓
`Lagrange{RefQuadrilateral, 1}` (Q4) | ✓ | ✗ | ✓
`Lagrange{RefTriangle, 2}` (T6) | ✓ | ~ | ✓
`Serendipity{RefQuadrilateral, 2}` (Q8) | ✓ | ~ | ✓
`Lagrange{RefQuadrilateral, 2}` (Q9) | ✓ | ~ | ✓
MITC (transverse shear) | | | MITC3, MITC4, MITC6a, MITC9
Reduced transverse shear | | | `ReducedShear`
MITC (membrane) | | | MITC9

We refer the reader to the documentation for the specific weak form, numerical implementation and limitation of the different shell models.

!!! warning
    Kirchhoff–Love shells with C⁰ continuity between elements is fundamentally wrong; it works in some cases with small deformations and specific boundary conditions. I would suggest using the Reissner–Mindlin shell instead.

### `ShellCellValues`

Shells specialize the classical weak form obtained in continuum mechanics to a curvilinear coordinate system located on the shell's midsurface. As a result, classical continuum mechanics quantities, such as the Green–Lagrange strain tensor ``\bf{E}`` of the elasticity tensor ``\mathbb{C}``, change.

To help assemble these specific surface metrics, this package uses a new `ShellCellValues<:AbstractCellValues`, which behaves identically to Ferrite's `CellValues`, but additionally holds covariant basis vectors, metric tensors, and surface Jacobian at the integration points, which are used in the assembly of the different terms of the different formulations.

```julia
struct ShellCellValues{QR, IPG, IPS, T<:AbstractFloat, M} <: AbstractCellValues
    # quadrature and interpolation spaces
    qr       :: QR
    ip_geo   :: IPG
    ip_shape :: IPS
    # same as CellValues
    N, dNdξ, d2Ndξ2, detJdV :: Various{T}
    # additional fields for shells
    A₁, A₂, A₁₁, A₁₂, A₂₂ :: Vector{Vec{3, T}}
    G₃, T₁, T₂            :: Vector{Vec{3, T}}
    # shell measures
    A_metric :: Vector{SymmetricTensor{2, 2, T, 3}}
    B        :: Vector{SymmetricTensor{2, 2, T, 3}}
    B₀       :: Vector{SymmetricTensor{2, 2, T, 3}}   # reference director-gradient curvature
    # shear-locking treatment
    shear    :: AbstractShearTreatment
    # membrane-locking treatment
    membrane :: AbstractMembraneTreatment
end
```

Calling `reinit!(scv::ShellCellValues)` computes the fixed covariant basis vectors ``\bf{A}_1`` and ``\bf{A}_2`` from the geometry of the shell's midsurface, while the current covariant basis vectors ``\bf{a}_1`` and ``\bf{a}_2`` are computed from the current configuration of the shell. The metric tensors ``\bf{A}_{\alpha\beta}`` and ``\bf{a}_{\alpha\beta}`` are then obtained as the inner product of the corresponding covariant basis vectors.

From these surface measures and the contravariant elasticity tensor ``\mathbb{C}^{\alpha\beta\gamma\delta}``, the membrane, bending and shear strains can be computed, which are used in the assembly of the different terms in the different formulations.

## Quickstart

Assembling the element contributions into the global system is identical to Ferrite, but instead of calling `CellValues`, the user needs to call `ShellCellValues` and use the corresponding assembly functions for the different terms in the different formulations. For example, for a non-linear Reissner–Mindlin shell, the assembly of the global consistent stiffness matrix and residual vector can be done as follows:

```julia
function assemble_shell!(K_int, r_int, dh, scv, u, mat)
    n_e = ndofs_per_cell(dh)
    ke_i = zeros(n_e, n_e); re_i = zeros(n_e)
    asm_i = start_assemble(K_int, r_int)
    for cell in CellIterator(dh)
        fill!(ke_i, 0.0); fill!(re_i, 0.0)
        reinit!(scv, cell)
        sd  = celldofs(cell)
        u_e = u[sd]
        residuals_and_tangent_RM!(ke_i, re_i, scv, u_e, mat)
        assemble!(asm_i, sd, ke_i, re_i)
    end
end
```

where `dh` carries the displacement field `:u` (as `ip^3`) and the rotation field `:θ` (as `ip^2`), added in that order. The element vector is Ferrite's own `u[celldofs(cell)]`: no reordering is needed, the kernels locate the displacement and rotation dofs by their local positions in the element vector.

The membrane and bending/shear parts are also available on their own ([`membrane_residuals!`](@ref), [`bending_residuals_RM!`](@ref), [`membrane_tangent!`](@ref), [`bending_tangent_RM!`](@ref)), e.g. for membrane-only problems; the combined call evaluates the kinematics and the material once per quadrature point, which matters most for `Hyperelastic` materials.

!!! note "Other DofHandler layouts"
    By default `ShellCellValues` assumes `add!(dh, :u, ip^3); add!(dh, :θ, ip^2)`, for which the displacement dofs sit at `1:3n` and the rotation dofs at `3n+1:5n` of the element vector. For any other layout (fields added in another order, additional fields), pass the `SubDofHandler` (or a single-subdomain `DofHandler`) when constructing it, and the dof ranges are read from it by name:
    ```julia
    scv = ShellCellValues(qr, ip, ip; dofs = sdh)
    ```