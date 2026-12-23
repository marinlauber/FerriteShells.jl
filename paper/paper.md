---
title: 'FerriteShells.jl: Geometrically exact hyperelastic shells for Ferrite.jl'
tags:
  - Julia
  - finite elements
  - shells
  - Ferrite.jl
authors:
  - name: Marin Lauber
    orcid: 0000-0003-2191-9318
    affiliation: "1"
  - name: Mathias Peirlinck
    orcid: 0000-0002-4948-5585
    affiliation: "1"
affiliations:
  - name: Department of BioMechanical Engineering, Faculty of Mechanical Engineering, Delft University of Technology, The Netherlands
    index: 1
date: 23 December 2026
bibliography: paper.bib
---

# Summary

FerriteShells.jl is a companion library for Ferrite.jl [@FerriteJl], a Julia finite-element toolbox, that provides the building blocks to simulate and analyze structural mechanics problems involving shells. It implements geometrically exact Reissner--Mindlin shell formulations that can be used for both thick and thin shells through a Mixed Interpolation of Tensorial Components (MITC) [@BatheDvorkin1985] shear-locking treatment.

The library provides assembly functions for the energy, residual and consistent tangent, which can be combined with Ferrite.jl's degrees-of-freedom handler, global assembly and boundary conditions to construct shell problems. Static and dynamic analyses can be built from these quantities by choosing a suitable time-integration scheme and the library's built-in assembly functions for mass matrices.

The library is compatible with most of the Ferrite.jl ecosystem, allowing users to use file I/O, distributed assembly, L2-projection, adaptive mesh refinement, and other features directly.

# Statement of need

Shells are structures with one dimension much smaller than the other two.
<!-- , which describes a wide range of engineered and biological structures, and their analysis has been the subject of numerous publications. -->
They are everywhere in engineering and biology, from aircraft fuselages and pressure vessels to soft robotic actuators and living tissues.
<!-- A kinematic assumption for the through-thickness behavior replaces the full three-dimensional description, allowing for a midsurface description alone.  -->
Because shells are thin, a kinematic assumption on the through-thickness deformation can replace the full three-dimensional description with a midsurface description.
<!-- As such, their formulation can differ significantly from that of three-dimensional solids, and their implementation in finite-element frameworks is often non-trivial, or requires specialized elements that are not available in general-purpose finite-element frameworks.  -->
This lowers the computational cost, but it also changes the formulation. 
Implementing shells is therefore often non-trivial, and general-purpose finite element analysis frameworks often do not readily provide the specialized elements they need.

<!-- FerriteShells.jl aims to provide assembly functions for classical shell formulations, which can readily be combined with Ferrite.jl's degrees-of-freedom handler, global assembly and boundary conditions to construct and solve shell problems. We aim to provide a simple interface for users to define shell problems, while allowing advanced users to implement their own shell formulations. -->
FerriteShells.jl fills this gap. 
It provides assembly functions for classical shell formulations which can readily be combined with Ferrite.jl's degrees-of-freedom handler, global assembly, and boundary conditions. 
We designed the interface to be simple for users who want to define a shell problem, and open for advanced users who want to implement their own shell formulations.

# State of the field

Shell formulations tightly couple the mathematical formulation and the software implementation, because the local surface metric required to evaluate the structure's internal energy is not needed in classical three-dimensional elasticity. This complicates the implementation of shells in existing finite-element frameworks. Additionally, shells are prone to membrane and shear locking, which require additional treatment that often depends on the type of element used.

General-purpose open-source solvers such as CalculiX [@CalculiX] and MoFEM [@MoFEM] support shells through 3D continuum elements: in CalculiX, the shell's midsurface is expanded internally into 3D wedge elements, and MoFEM implements a hierarchical, heterogeneous, and anisotropic prism finite element designed for solid shells. These elements are prone to the same locking phenomena as true shells and require shear locking treatments, but they allow the use of 3D hyperelastic material laws directly.

More general shell formulations, based on weak forms and automatic code generation, are available through the FEniCS ecosystem [@FEniCSShells]. FEniCS-shells can generate a wide range of advanced shell formulations, for example Naghdi, Marguerre--von Kármán shallow and Reissner--Mindlin shells, through mathematical formulation and automatic code generation. Within Julia, general finite-element toolboxes such as Gridap [@Gridap] and Ferrite.jl [@FerriteJl] provide the building blocks for solid mechanics, but, to our knowledge, neither provides full support for geometrically and materially nonlinear shells. Because shells are assembled differently from solids, requiring surface metrics, a director field and rotational degrees of freedom, we implement them as a companion package rather than within Ferrite.jl itself.

Lastly, shells are often used to model structures with nonlinear anisotropic material behavior, such as arteries, hearts or soft robotic actuators. In these settings, hyperelastic formulations are commonly used, in which a strain-energy density function is expressed in terms of the (3D) right Cauchy--Green deformation tensor in the Cartesian frame. In this case, the three-dimensional elasticity must be specialized onto the curvilinear coordinate system attached to the shell and the plane-stress condition must be enforced, which is not trivial to implement in general-purpose finite-element frameworks.

# Software design

The overall idea of FerriteShells.jl is to adapt Ferrite.jl's `CellValues` and the associated `reinit!` to shells, see core snippet below. This design choice enables the package to integrate with the whole Ferrite.jl ecosystem. Since shells rely on specializing the governing equations to the curvilinear system associated with the structure's midsurface, the new `ShellCellValues` holds classical surface quantities such as the metric tensor and local curvilinear coordinates. This `ShellCellValues` is then used within the assembly functions for the energy, residual and consistent tangent. This enables integration into the Ferrite.jl environment with minimal code changes compared to native Ferrite.jl problems, and allows users to become proficient quickly in assembling and solving shell problems.

```julia
scv = ShellCellValues(qr, ip_geo, ip_shape; mitc)
for cell in CellIterator(dh)
    reinit!(scv, cell)
    u_e = u[celldofs(cell)]
    residuals_and_tangent_RM!(re, ke, scv, u_e, mat)
    assemble!(assembler, celldofs(cell), re, ke)
end
```

`ShellCellValues` inherits the geometric interpolation (`ip_geo::Interpolation`), the function interpolation (`ip_shape::Interpolation`) and the quadrature rule (`qr::QuadratureRule`) from Ferrite, allowing structures to be modeled with linear and quadratic triangular and quadrilateral elements.

FerriteShells.jl relies on Julia's multiple dispatch [@Julia] to specialize Ferrite.jl functions to `ShellCellValues` and to select the correct behavior in its internal assembly functions.

FerriteShells.jl also provides a helper function, `shell_grid`, that embeds a two-dimensional Ferrite `Grid{2}` in a three-dimensional `Grid{3}` with the same topology, so that users can easily define shell problems from 2D meshes.

```julia
corners = [Vec{2}(( 0.0,  0.0)), Vec{2}((48.0, 44.0)),
           Vec{2}((48.0, 60.0)), Vec{2}(( 0.0, 44.0))]
grid = shell_grid(generate_grid(QuadraticQuadrilateral, (32, 32), corners))
```

Multiple dispatch is used to specialize the shear treatment to the different methods available in the literature. The MITC method is implemented as an abstract type `AbstractMITC`, with concrete types for the individual variants (e.g. `MITC3`, `MITC4`, `MITC6`, `MITC9`) selected by dispatch. Users can switch between MITC methods by changing the type passed to `ShellCellValues`, and the design allows other shear treatments, such as selective reduced integration, to be added in the future.

FerriteShells.jl leverages Julia's automatic differentiation to model strain-energy-based hyperelastic materials through a simple interface where the (scalar) strain-energy function is specified in terms of the Cartesian right Cauchy--Green deformation tensor ($C = F^\top F$), and is internally specialized to the curvilinear coordinate system of the shell. This is done through the kinematic constraint $\det(C) = 1$ for incompressible materials or through a static plane-stress condition $S^{33} = 2 \frac{\partial W}{\partial C_{33}} = 0$  for compressible materials, solved by Newton on $C_{33}$. The through-thickness integration uses Ferrite's quadrature rule and can be specified by the user.

This simplifies modeling hyperelastic shells since users do not need to specialize their material model to the shell's coordinate system themselves. For example, a neo-Hookean material is simply defined as
```julia
mat = Hyperelastic(C -> μ/2 * (tr(C) - 3), thickness; incompressible::Bool)
```
Additionally, direction-dependent material behavior can be modeled by specifying a preferred direction in the reference configuration, which is internally specialized to the shell's curvilinear system.

Lastly, FerriteShells.jl is fully compatible with ForwardDiff.jl [@ForwardDiff], enabling sensitivities to be computed through automatic differentiation, for example:
```julia
u = solve_linear_shell(E=1.0)
# sensitivity of the displacement to E at E=1.0
dudE = ForwardDiff.derivative(dE -> solve_linear_shell(E=dE), 1.0)
# holds for linear elastic material
@assert dudE ≈ -u
```
which is useful for inverse problems and parameter estimation.

# Limitations

Currently, the package does not support contact, shell-solid coupling, or drilling rotation treatment. 
The library is primarily designed for linear elastic or hyperelastic materials and may not support other material models without further development. 
For anisotropic hyperelastic material models, the package currently supports only global fiber directions, and does not support local fiber directions that vary across the shell surface.

# Research impact statement

![\textbf{Hyperbolic paraboloid shell problem}. (Left) deformed shape and initial geometry; (center) convergence of the displacement against the reference value; and (right) convergence to a fine $\mathbb{Q}_2$ element solution.\label{fig:hypar}](../docs/src/images/hyperbolic_paraboloid_convergence.png){ width=100% }

![\textbf{Slit annular plate problem}. (Left) deformed shape and initial geometry, colored by the vertical displacement $u_3$ on a $\mathbb{Q}_2$ $10\times 80$ mesh; (right) load--deflection curves at the inner (A) and outer (B) slit tips compared with the reference solution of @Sze2004.\label{fig:ring}](../docs/src/images/slit_annular_plate.png){ width=100% }

FerriteShells.jl is thoroughly verified in the classic "obstacle course" for shells, showing the expected convergence rates of the different elements on curved geometries, see \autoref{fig:hypar}, and matches reference solutions under large rotations, see \autoref{fig:ring}. Additionally, the package uses CI for automatic testing and documentation, is registered in the Julia General registry, was presented at FerriteCon 2026 [@ferritecon2026], and has received its first external code contributions.

FerriteShells.jl was developed within the Holland Hybrid Heart consortium to simulate fabric-based soft robotic hearts. 
It has been used to simulate biaxial testing of a coated woven fabric [@Lauber2026wovencann] and is used as the structural solver in closed-loop 3D--0D simulations of a soft total artificial heart [@Lauber20273D0D]. 
Both applications use anisotropic hyperelastic material laws.

# AI usage disclosure

Most of the software was developed with the help of agentic AI (Claude Sonnet 4.6/5, Claude Opus 4.8/5/5.5 and GitHub Copilot Autofix) under close supervision of the first author. 
The software architecture, the binding with Ferrite.jl, content of the tests, and the general implementation route were defined by the first author. 
Careful code review, tests with analytical solutions or reference values were used to check AI output.

# Acknowledgements

This software was developed as part of the Holland Hybrid Heart project with file number NWA.1518.22.049 of the research program Onderzoek op Routes door Consortia 2022 -- NWA-ORC 2022, which is financed by the Dutch Research Council (NWO), the Dutch Ministry of Education, Culture and Science (OCW), and the Hartstichting (Dutch Heart Foundation).

# References