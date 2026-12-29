"""
    ReducedShear(qr::QuadratureRule)

Selective reduced integration of the transverse shear, written as an assumed-strain scheme: both
covariant components ``\\gamma_\\alpha`` are sampled at the points of the shear rule `qr` and
interpolated to the element's quadrature points by the polynomials that are nodal at those points.
Passing the rule itself is equivalent:

```julia
ShellCellValues(qr, ip, ip; shear = QuadratureRule{RefQuadrilateral}(2))
ShellCellValues(qr, ip, ip; shear = ReducedShear(QuadratureRule{RefQuadrilateral}(2)))
```

For a [`LinearElastic`](@ref) material on an affine element, and an element rule that integrates
the products of the nodal polynomials exactly, the shear energy is identical to integrating it with
`qr` (Malkus & Hughes 1978). On distorted or curved elements the two differ slightly, since the
metric and the surface Jacobian are still evaluated at the element's quadrature points. Keeping
one quadrature loop is what lets the scheme apply to materials that couple shear with membrane
and bending, such as [`Hyperelastic`](@ref).

`qr` must be unisolvent for the interpolation space: ``n \\times n`` points for the tensor-product
polynomials of degree ``n-1`` on quadrilaterals, and 1, 3 or 6 points for the complete polynomials
of degree 0, 1 or 2 on triangles.

!!! warning
    Reduced shear can leave spurious zero-energy (hourglass) modes: a flat Q4 element with one
    shear point has two, and a flat Q9 element with ``2 \\times 2`` shear points has one. No
    stabilization is provided. The MITC schemes have none, and are the recommended treatment.

    On triangles it does not cure locking in general: the T6 with 3 shear points still locks for
    thin shells. Use [`MITC6a`](@ref) there.
"""
struct ReducedShear{Q<:QuadratureRule}
    qr :: Q
end

(s::ReducedShear)(ip_shape::Interpolation, qr::QuadratureRule; ip_geo::Interpolation = ip_shape) =
    TiedShear{getnbasefunctions(ip_shape)}(ip_shape, qr, s; ip_geo)

# Exponents (i,j) of the monomials ξ₁ⁱξ₂ʲ spanning the space interpolated by an `n`-point rule.
function shear_monomials(::QuadratureRule{RefQuadrilateral}, n::Int)
    m = isqrt(n)
    m^2 == n || throw(ArgumentError("a reduced shear rule on RefQuadrilateral needs m×m points, got $n"))
    [(i, j) for j in 0:m-1 for i in 0:m-1]
end
function shear_monomials(::QuadratureRule{RefTriangle}, n::Int)
    k = findfirst(==(n), (1, 3, 6))
    k === nothing && throw(ArgumentError("a reduced shear rule on RefTriangle needs 1, 3 or 6 points, got $n"))
    [(i, j) for j in 0:k-1 for i in 0:k-1-j]
end

# both components tied at every point of the shear rule, against its nodal polynomial space
function tying_conditions(s::ReducedShear)
    points = Ferrite.getpoints(s.qr)
    powers = shear_monomials(s.qr, length(points))
    Tuple((ξ, e) for e in (Ê₁, Ê₂) for ξ in points),
    Tuple(ξ -> ξ[1]^i * ξ[2]^j * e for e in (Ê₁, Ê₂) for (i, j) in powers)
end
