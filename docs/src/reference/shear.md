```@meta
CurrentModule = FerriteShells
DocTestSetup = :(using FerriteShells)
```

More concretely, when you sample a quadratic shear strain (which has a spurious locking term) at these two points and then interpolate linearly between them, the quadratic parasitic term averages out exactly. That is the mechanism of locking removal.

For Q4 (bilinear displacement), the shear strain polynomial spaces follow directly from differentiating the displacement field ``w = a_0 + a_1\\xi + a_2\\eta + a_3\\xi\\eta`` with respect to the parametric coordinates;
``\\partial w/\\partial\\xi = a_1 + a_3\\eta`` which is constant in ``\\xi``, linear in ``\\eta`` and similarly for ``\\partial w/\\partial\\eta = a_2 + a_3\\xi`` which is linear in ``\\xi``, constant in ``\\eta``

## Shear treatments

The `shear` keyword of [`ShellCellValues`](@ref) selects how the transverse shear is evaluated: nothing for
[`FullShear`](@ref), a MITC scheme, or a `QuadratureRule` for [`ReducedShear`](@ref).

On a triangle the two natural directions are not enough: the shear along the hypotenuse,
``\\gamma_q = (\\gamma_2-\\gamma_1)/\\sqrt{2}``, must be tied as well, so the assumed ``\\tilde\\gamma_1`` also
depends on tied ``\\gamma_2`` values. The triangular elements are therefore built from an assumed
strain space and a list of tying conditions by [`tying_weights`](@ref), following Lee & Bathe (2004).


```@docs
AbstractShearTreatment
FullShear
TiedShear
ReducedShear
MITC9
MITC4
MITC6a
MITC3
```

```@docs
tying_shear_strains
shear_strains
tying_weights
```

## Membrane treatments

Tying the shear is not enough for thin curved shells: in bending-dominated problems the in-plane strains lock
too, increasingly so as the thickness decreases. For the 9-node quadrilateral, tie both:

```julia
scv = ShellCellValues(QuadratureRule{RefQuadrilateral}(3), ip, ip; shear=MITC9, membrane=MITC9)
```

On the pinched hemisphere with ``t/R = 10^{-3}`` and ``16\times16`` elements this takes the displacement error from
73% to 0.3%. Strongly distorted meshes of very thin shells still converge slowly.

```@docs
AbstractMembraneTreatment
FullMembrane
TiedMembrane
```
