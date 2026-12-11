# Helpers of the tests that need no model: the formulas of the protocol, written here a second
# time and independently of tables.jl, and the test's own versions of what the post-processing
# does to the output (moving fields to cell centers, interpolating to given heights).

using NCDatasets
using Printf
using Test

const repository = normpath(joinpath(@__DIR__, ".."))

#####
##### The protocol (Rauchoecker_QJRMS_TABLES.pdf)
#####

const protocol_domain_height = 5000.0   # Section 1.2
const protocol_damping_base = 3000.0    # Section 1.3
const protocol_damping_coefficient = 1 / 300
const protocol_coriolis_parameter = 1e-4  # Section 1.7
const protocol_heat_flux = 0.12         # Section 1.4, in K m/s
const protocol_roughness_length = 0.1
const von_karman_constant = 0.4         # Section 3.1
const surface_potential_temperature = 300.0  # at z = 0 in the organizers' sounding files, in K
const gravitational_acceleration = 9.81      # that of Breeze, in m/s²
const protocol_noise_amplitude = 0.25   # Section 1.5

# Variables of the statistics, under the names of Sections 3.1 and 3.2
const protocol_means = (:u_mean, :v_mean, :w_mean, :t_mean, :p_mean, :rho)

const protocol_second_moments = (:upup_res, :upvp_res, :upwp_res, :vpvp_res, :vpwp_res, :wpwp_res,
                                 :tptp_res, :uptp_res, :vptp_res, :wptp_res,
                                 :uppp, :vppp, :wppp)

const protocol_third_moments = (:upupup, :upupvp, :upupwp, :vpvpup, :vpvpvp, :vpvpwp, :wpwpup, :wpwpvp, :wpwpwp,
                                :upuptp, :vpvptp, :wpwptp)

# What the protocol asks for and a model without an explicit closure cannot give: the
# subfilter-scale stresses and heat fluxes, and the dissipation rates
const protocol_variables_without_closure = (:upup_sfs, :upvp_sfs, :upwp_sfs, :vpvp_sfs, :vpwp_sfs, :wpwp_sfs,
                                            :tptp_sfs, :uptp_sfs, :vptp_sfs, :wptp_sfs,
                                            :eps, :eps_t)

"""
    factors(name)

Return the fields whose fluctuations are multiplied in the statistic `name` of the protocol, from
the name itself: a `p` after a letter is a prime and `t` is the potential temperature. So
`upwp_res` is the mean of u′w′, `vpvpup` of v′v′u′, and `uppp` of u′p′.
"""
function factors(name)
    letters = collect(replace(string(name), "_res" => ""))
    iseven(length(letters)) && all(==('p'), letters[2:2:end]) || error("$name is not the name of a moment")
    return Symbol.(letters[1:2:end])
end

"Height of the ridge of a case, from its name such as `ridge100_u10` (Section 1.8)."
function ridge_height(case)
    terrain = first(split(string(case), "_"))
    terrain == "flat" && return 0.0
    terrain == "ridge100" && return 100.0
    terrain == "ridge1000" && return 1000.0
    error("Unknown terrain in the case $case")
end

"Terrain height at `x` of a ridge of height `height` whose wavelength is the width of the domain (Section 1.8)."
terrain_height(x, height, wavelength) = height / 2 * (1 - cos(2π * x / wavelength))

"Rate of the Rayleigh damping at the height `z`, Eq. (1) of the protocol."
function damping_rate(z)
    z > protocol_damping_base || return 0.0
    s = (z - protocol_damping_base) / (protocol_domain_height - protocol_damping_base)
    return protocol_damping_coefficient / 2 * (1 - cos(π * s))
end

"Initial potential temperature of a case at the height `z` (Section 2)."
function initial_potential_temperature(case, z)
    # The 1000 m ridge: stable stratification from the surface
    ridge_height(case) == 1000 && return 300 + 0.003 * z

    # The other cases: a mixed layer of 1000 m, a 4 K inversion that the sounding files spread
    # over 50 m, and stable stratification above
    z < 1000 && return 300.0
    z < 1050 && return 300 + 4 * (z - 1000) / 50
    return 304 + 0.003 * (z - 1050)
end

"Initial wind along x of a case at the height `z` (Section 2)."
function initial_wind(case, z)
    endswith(string(case), "u00") && return 0.0

    # Forced convection over the 1000 m ridge: calm below the crest, 10 m/s above 1400 m
    ridge_height(case) == 1000 && return 10 * clamp((z - 1000) / 400, 0, 1)

    return 10.0
end

"Wind of the free atmosphere, which sets the large-scale pressure gradient (Section 1.7)."
geostrophic_wind(case) = endswith(string(case), "u00") ? 0.0 : 10.0

"""
Height of a level of a terrain-following grid with linear decay (Gal-Chen and Somerville 1975)
where the terrain height is `terrain`, given the height `reference` of the level over flat ground.
"""
level_height(reference, terrain) = terrain + reference * (1 - terrain / protocol_domain_height)

#####
##### The wall model
#####
##### Monin-Obukhov similarity theory from its definition, without the closed form of the
##### integrated stability function that Breeze has and without the iteration of
##### similarity_drag_coefficient.jl: the wind profile is integrated numerically.
#####

"Dimensionless shear (κ z / u★) ∂u/∂z of Högström (1996) in an unstable surface layer, at ζ = z / L ≤ 0."
reference_shear(ζ) = (1 - 19.3 * ζ)^(-1/4)

"""
    shear_integral(z₁, inverse_length; intervals = 2000)

Return the integral of `reference_shear(z * inverse_length)` over log(z) from the roughness length
to `z₁`, by Simpson's rule. Times u★ / κ it is the wind at `z₁`, and without stratification it is
log(z₁ / z₀).
"""
function shear_integral(z₁, inverse_length; intervals = 2000)
    t = range(log(protocol_roughness_length), log(z₁), length = intervals + 1)
    shear = reference_shear.(exp.(t) .* inverse_length)
    return step(t) / 3 * (shear[1] + shear[end] + 4 * sum(shear[2:2:end-1]) + 2 * sum(shear[3:2:end-2]))
end

"""
    reference_friction_velocity(U, z₁; heat_flux = protocol_heat_flux)

Return the friction velocity u★ of a surface layer with the wind speed `U` at the height `z₁` and
the kinematic heat flux `heat_flux` at the surface, which has to be upward or zero: the solution of

    κ U / u★ = ∫ φ(z / L) d(log z) from z₀ to z₁,   L = -u★³ θ₀ / (κ g w′θ′)

found by bisection. A larger u★ makes the left side smaller and the right side larger.
"""
function reference_friction_velocity(U, z₁; heat_flux = protocol_heat_flux)
    κ = von_karman_constant
    inverse_length(u★) = -κ * gravitational_acceleration * heat_flux / (surface_potential_temperature * u★^3)
    excess(u★) = κ * U / u★ - shear_integral(z₁, inverse_length(u★))

    # Not less than under the logarithmic law, where the excess is zero or positive
    low = κ * U / log(z₁ / protocol_roughness_length) * (1 - 1e-12)
    high = 100.0

    for _ in 1:200
        middle = (low + high) / 2
        excess(middle) > 0 ? (low = middle) : (high = middle)
    end

    return (low + high) / 2
end

"Drag coefficient (u★ / U)² of `reference_friction_velocity`."
reference_drag_coefficient(U, z₁; kwargs...) = (reference_friction_velocity(U, z₁; kwargs...) / U)^2

#####
##### The staggered grid
#####

"""
    centers_of_periodic_faces(values, dimension)

Return `values`, which are on the cell faces of the periodic dimension `dimension`, at the cell
centers: cell `i` lies between the faces `i` and `i + 1`, and the face after the last one is the
first one.
"""
function centers_of_periodic_faces(values, dimension)
    shift = ntuple(n -> n == dimension ? -1 : 0, ndims(values))
    return (values .+ circshift(values, shift)) ./ 2
end

"""
    centers_of_bounded_faces(values, dimension)

Return `values`, which are on the cell faces of the bounded dimension `dimension`, at the cell
centers. There is one face more than cells.
"""
function centers_of_bounded_faces(values, dimension)
    N = size(values, dimension)
    return (selectdim(values, dimension, 1:N-1) .+ selectdim(values, dimension, 2:N)) ./ 2
end

#####
##### Interpolation to given heights
#####

"""
    interpolate_column!(result, values, heights, levels)

Fill `result` with the linear interpolation of `values`, which are at the increasing `heights`
of one column, to `levels`. A level outside the heights gets NaN: there is no extrapolation.
"""
function interpolate_column!(result, values, heights, levels)
    N = length(heights)

    for (n, level) in enumerate(levels)
        k = searchsortedlast(heights, level)

        if k == 0 || k == N
            result[n] = (k == N && level == heights[N]) ? values[N] : NaN
        else
            weight = (level - heights[k]) / (heights[k+1] - heights[k])
            result[n] = (1 - weight) * values[k] + weight * values[k+1]
        end
    end

    return result
end

"Interpolate `values[x, z]`, which are at `heights[x, z]`, to `levels` in every column."
function interpolate_columns(values, heights, levels)
    result = fill(NaN, size(values, 1), length(levels))

    for i in axes(values, 1)
        interpolate_column!(view(result, i, :), view(values, i, :), view(heights, i, :), levels)
    end

    return result
end

#####
##### Files
#####

"The values of the variable `name` of `dataset` as they are in the file, with NaN where a value is missing."
raw(dataset, name) = Array(dataset[name].var)

"At most `count` indices spread over `1:N`, with the first and the last one."
spread(N, count) = unique(round.(Int, range(1, N, length = min(N, count))))

"Largest absolute value of an array, zero for an empty one."
largest(values) = isempty(values) ? 0.0 : Float64(maximum(abs, values))
