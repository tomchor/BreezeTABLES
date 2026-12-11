# Drag coefficient from Monin-Obukhov similarity theory for a surface whose buoyancy flux is
# prescribed, as in the TABLES cases (Section 1.4 of the protocol gives the heat flux).
#
# Breeze has the stability functions (Högström 1996) but, up to version 0.15.5, only applies
# them through a surface temperature (`PolynomialCoefficient`). This file adds what is missing:
# the solution of the similarity relations for a given flux. It is written to move into
# `Breeze.BoundaryConditions`, and can be removed here once a version of Breeze has it.

using Breeze.BoundaryConditions: StabilityFunction, integrated_stability_momentum

#####
##### Dimensionless shear: the stability function whose integral is Ψᴰ
#####

# Högström (1996), unstable: φᴰ = (1 - γᴰ ζ)^(-1/4)
@inline unstable_φᴰ(ζ, params) = 1 / sqrt(sqrt(max(1 - params.γᴰ * ζ, 0)))

# Beljaars and Holtslag (1991), stable: φᴰ = 1 - ζ dΨᴰ/dζ of their Ψᴰ
@inline function stable_φᴰ(ζ, params)
    (; a, b, c, d) = params
    return 1 + ζ * (a + b * exp(-d * ζ) * (1 + c - d * ζ))
end

"""
    dimensionless_shear(ζ, params)

Return the dimensionless shear ``φᴰ(ζ) = (κ z / u★) ∂u/∂z`` of Monin-Obukhov similarity theory at
the stability parameter ``ζ = z / L``, for the `StabilityFunction` `params`.

It is the function that `integrated_stability_momentum` integrates,
``Ψᴰ(ζ) = ∫₀^ζ (1 - φᴰ(ζ′)) / ζ′ dζ′``.
"""
@inline function dimensionless_shear(ζ, params)
    φ⁻ = unstable_φᴰ(ζ, params)
    φ⁺ = stable_φᴰ(ζ, params)
    return ifelse(ζ < 0, φ⁻, φ⁺)
end

#####
##### SimilarityDragCoefficient
#####

struct SimilarityDragCoefficient{FT, SF}
    roughness_length :: FT
    buoyancy_flux :: FT
    von_karman_constant :: FT
    minimum_wind_speed :: FT
    stability_function :: SF
    iterations :: Int
end

"""
    SimilarityDragCoefficient(FT = Float64;
                              roughness_length = 1.5e-4,
                              buoyancy_flux = 0,
                              von_karman_constant = 0.4,
                              minimum_wind_speed = 0.1,
                              stability_function = StabilityFunction(FT),
                              iterations = 4)

A drag coefficient from Monin-Obukhov similarity theory for a surface with a prescribed
buoyancy flux.

Over a surface with roughness length ``ℓʳ``, the wind speed ``U`` at the height ``h`` obeys

```math
κ U / u★ = \\ln(h / ℓʳ) - Ψᴰ(h / L) + Ψᴰ(ℓʳ / L), \\qquad L = - u★³ / (κ B),
```

where ``κ`` is the von Kármán constant, ``u★`` the friction velocity, ``L`` the Obukhov length,
``B`` the surface buoyancy flux and ``Ψᴰ`` the integrated stability function for momentum. The
right-hand side is the integral of the dimensionless shear ``φᴰ(z / L)`` over ``\\ln z`` from
``ℓʳ`` to ``h``. Because ``L`` depends on ``u★``, the two relations are solved together, and the
drag coefficient is ``Cᴰ = (u★ / U)²``, so that the stress is ``ρ Cᴰ U²``.

`coefficient(U, h)` returns ``Cᴰ`` for the wind speed `U` at the height `h` above the surface.

The solution is found by Newton's method on ``\\ln u★``, starting from the neutral value
``κ U / \\ln(h / ℓʳ)``. In this variable the relation is nearly linear: four iterations reach
round-off for winds from 0.01 to 30 m/s, heights of 1.4 to 10⁵ roughness lengths and buoyancy
fluxes up to 0.1 m² s⁻³.

With a prescribed flux the similarity relations only have a solution in every wind when the flux
is upward, so `buoyancy_flux` cannot be negative. Under a downward flux and a weak wind the
relations have no solution: describe a stable surface layer through its surface temperature.

Keyword arguments
=================

- `roughness_length`: ``ℓʳ`` in m. The height `h` has to be larger.
- `buoyancy_flux`: ``B`` in m² s⁻³, positive upward. For dry air with the kinematic heat flux
  ``w′θ′`` it is ``g w′θ′ / θ``. Zero gives the logarithmic law.
- `von_karman_constant`: ``κ``. The default stability functions were fitted with 0.4.
- `minimum_wind_speed`: in m/s. A weaker wind gets the coefficient of this one, which keeps the
  coefficient finite in calm air, where the stress vanishes.
- `stability_function`: the `StabilityFunction` that gives ``Ψᴰ`` and ``φᴰ``, by default that of
  Högström (1996). `nothing` gives the logarithmic law whatever the buoyancy flux.
- `iterations`: number of Newton iterations.
"""
function SimilarityDragCoefficient(FT = Float64;
                                   roughness_length = 1.5e-4,
                                   buoyancy_flux = 0,
                                   von_karman_constant = 0.4,
                                   minimum_wind_speed = 0.1,
                                   stability_function = StabilityFunction(FT),
                                   iterations = 4)

    roughness_length > 0 || throw(ArgumentError("roughness_length must be positive, got $roughness_length"))
    minimum_wind_speed > 0 || throw(ArgumentError("minimum_wind_speed must be positive, got $minimum_wind_speed"))
    iterations ≥ 1 || throw(ArgumentError("iterations must be at least 1, got $iterations"))

    buoyancy_flux ≥ 0 ||
        throw(ArgumentError("buoyancy_flux must not be negative, got $buoyancy_flux: with a prescribed downward " *
                            "flux the similarity relations have no solution in weak wind. Describe a stable " *
                            "surface layer through its surface temperature."))

    return SimilarityDragCoefficient(convert(FT, roughness_length),
                                     convert(FT, buoyancy_flux),
                                     convert(FT, von_karman_constant),
                                     convert(FT, minimum_wind_speed),
                                     stability_function,
                                     Int(iterations))
end

Base.summary(coef::SimilarityDragCoefficient{FT}) where FT =
    string("SimilarityDragCoefficient{", FT, "}(roughness_length=", coef.roughness_length,
           ", buoyancy_flux=", coef.buoyancy_flux, ")")

Base.show(io::IO, coef::SimilarityDragCoefficient) = print(io, summary(coef))

@inline function (coef::SimilarityDragCoefficient)(U, h)
    Ũ = max(U, coef.minimum_wind_speed)
    u★ = similarity_friction_velocity(Ũ, h, coef)
    return (u★ / Ũ)^2
end

"""
    similarity_friction_velocity(U, h, coef::SimilarityDragCoefficient)

Return the friction velocity ``u★`` for the wind speed `U` at the height `h` above the surface.
"""
@inline function similarity_friction_velocity(U, h, coef::SimilarityDragCoefficient)
    κ = coef.von_karman_constant
    ℓʳ = coef.roughness_length
    B = coef.buoyancy_flux
    params = coef.stability_function

    α = log(h / ℓʳ)
    u★ = κ * U / α

    for _ in 1:coef.iterations
        ζ = - κ * h * B / u★^3
        ζʳ = ζ * ℓʳ / h

        # The integral of φᴰ over ln z from ℓʳ to h, which is κ U / u★
        Φ = α - integrated_stability_momentum(ζ, params) + integrated_stability_momentum(ζʳ, params)

        # Newton step on f(ln u★) = ln u★ - ln(κ U / Φ), whose derivative is 1 + σ: ζ varies as u★⁻³
        σ = 3 * (dimensionless_shear(ζʳ, params) - dimensionless_shear(ζ, params)) / Φ
        u★ *= (κ * U / (Φ * u★))^(1 / (1 + σ))
    end

    return u★
end

# Without a stability function: the logarithmic law
@inline similarity_friction_velocity(U, h, coef::SimilarityDragCoefficient{<:Any, Nothing}) =
    coef.von_karman_constant * U / log(h / coef.roughness_length)
