# Spectra along y of the final snapshot of a TABLES case (Section 3.2 of the protocol).
#
#     julia --project spectra.jl output_directory case_name
#
# Reads `tables-case_name_snapshot.nc`, written by run_case.jl, from `output_directory` and writes
# `tables-case_name_spectra.nc` there. The file has one spectrum of `u`, `v`, `w`, `t` and `p` at
# every x and at every level of the snapshot, with the wavenumber `kappa` in the place of y.
#
# The protocol does not say how the spectra are normalized. This script makes the usual choice for
# turbulence: the one-sided spectral density E(κ) at the angular wavenumbers κ = 2π n / Ly, with
# n = 1, …, Ny / 2, for which
#
#     Σ E(κ) Δκ = variance along y,    where Δκ = 2π / Ly.
#
# The mean along y, which is at κ = 0, is left out. The domain is periodic in y, so the lines are
# not detrended and no window is applied.
#
# The spectra are at the levels of the snapshot, which are model levels for now. A line along y on
# a model level is at one height, because the terrain does not vary along y.

using FFTW
using NCDatasets
using Printf

output_directory = ARGS[1]
case_name = ARGS[2]

snapshot_file = joinpath(output_directory, "tables-" * case_name * "_snapshot.nc")
spectra_file = joinpath(output_directory, "tables-" * case_name * "_spectra.nc")

# Names of the protocol, with what each field is and the units of its spectral density
fields = (u = ("wind component along x", "m3 s-2"),
          v = ("wind component along y", "m3 s-2"),
          w = ("vertical wind component", "m3 s-2"),
          t = ("potential temperature", "K2 m"),
          p = ("pressure", "Pa2 m"))

"""
    spectral_density!(E, a, plan, Δκ)

Fill `E` with the one-sided spectral density along the second dimension of `a`, which is periodic.
`E[i, n]` is at the wavenumber `n * Δκ`, and `sum(E[i, :]) * Δκ` is the variance of `a[i, :]`.
`plan` is `plan_rfft(a, 2)`.
"""
function spectral_density!(E, a, plan, Δκ)
    Ny = size(a, 2)
    â = plan * a # sums over y for n = 0, 1, …, Ny ÷ 2, without the factor 1 / Ny

    # Each wavenumber stands for the pair ±n, except the highest one of an even number of points
    for n in axes(E, 2), i in axes(E, 1)
        pair = iseven(Ny) && n == Ny ÷ 2 ? 1 : 2
        E[i, n] = pair * abs2(â[i, n+1]) / (Ny^2 * Δκ)
    end

    return E
end

variance_along_y(a) = vec(sum(abs2, a .- sum(a, dims = 2) ./ size(a, 2), dims = 2)) ./ size(a, 2)

FFTW.set_num_threads(Threads.nthreads())

NCDataset(snapshot_file) do snapshot
    y = snapshot["y"][:]
    Ny = length(y)
    Δκ = 2π / (Ny * (y[2] - y[1]))
    κ = Δκ .* (1:Ny÷2)

    isfile(spectra_file) && rm(spectra_file)

    NCDataset(spectra_file, "c") do spectra
        for (name, value) in snapshot.attrib
            spectra.attrib[name] = value
        end
        spectra.attrib["spectra"] = "one-sided spectral density along y of the snapshot; its sum over kappa, times the spacing of kappa, is the variance along y"

        # Everything that does not vary along y is the same as in the snapshot
        for (name, points) in snapshot.dim
            name in ("y", "yf") || defDim(spectra, name, points)
        end
        defDim(spectra, "kappa", length(κ))

        for (name, variable) in snapshot
            haskey(fields, Symbol(name)) || any(in(("y", "yf")), dimnames(variable)) ||
                defVar(spectra, name, Array(variable), dimnames(variable); attrib = Dict(variable.attrib))
        end

        defVar(spectra, "kappa", collect(κ), ("kappa",);
               attrib = Dict("long_name" => "angular wavenumber along y, 2π over the wavelength", "units" => "rad m-1"))

        for name in keys(fields)
            long_name, units = fields[name]
            field = snapshot[string(name)]
            x_dimension, y_dimension, z_dimension = dimnames(field)
            y_dimension in ("y", "yf") || error("The second dimension of $name is $y_dimension, not y.")

            Nx, _, Nz = size(field)
            density = defVar(spectra, string(name), Float32, (x_dimension, "kappa", z_dimension);
                             attrib = Dict("long_name" => "spectral density along y of the $long_name", "units" => units))

            a = zeros(Nx, Ny)
            E = zeros(Nx, length(κ))
            plan = plan_rfft(a, 2)

            # The largest difference between the integral of a spectrum and the variance of its line
            largest_difference = 0.0
            largest_variance = 0.0

            for k in 1:Nz
                a .= field[:, :, k]
                spectral_density!(E, a, plan, Δκ)
                density[:, :, k] = E

                variance = variance_along_y(a)
                largest_difference = max(largest_difference, maximum(abs, vec(sum(E, dims = 2)) .* Δκ .- variance))
                largest_variance = max(largest_variance, maximum(variance))
            end

            @info @sprintf("%s: the integrals of the spectra equal the variances along y to %.1e of the largest variance",
                           name, largest_difference / largest_variance)
        end
    end
end

@info "Wrote $spectra_file"
