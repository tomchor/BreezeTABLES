# Tests of the TABLES simulations and of their output.
#
#     julia --project test/runtests.jl [group ...]
#
# The groups, all of them without arguments:
#
#     consistency   the files of the repository, read and not run: the defaults of run_case.jl
#                   against the protocol, the organizers' files, versions (test_consistency.jl)
#     setup         tables.jl against the protocol, on small models (test_setup.jl)
#     statistics    the turbulence statistics against their definitions (test_statistics.jl)
#     runs          small runs of run_case.jl with restarts, then spectra.jl,
#                   interpolate_output.py and protocol_files.py, and the checks of every file
#                   (test_runs.jl)
#
# Everything runs on a CPU at reduced size and takes about ten minutes on four cores. `runs` also
# needs Python with the packages of test/requirements.txt, and ffmpeg for the animations. On
# Casper and Derecho that is
#
#     module load ncarenv/23.10 conda && conda activate npl
#
# Settings of the group `runs`, as environment variables:
#
#     TABLES_TEST_OUTPUT   directory for the files of the runs, which is then kept
#                          (default: a temporary directory that is removed at the end)
#     TABLES_TEST_ARCH     cpu or gpu (default: cpu). With gpu the runs are on a GPU, as the
#                          production runs are.
#     TABLES_TEST_PYTHON   the Python to run the post-processing with (default: python)
#
# On GitHub the tests of a pull request start when someone comments "test" on it
# (.github/workflows). test_output.jl is also a script, which checks the files of any finished
# run, the production runs among them.

using Test

const test_groups = ("consistency", "setup", "statistics", "runs")

selected_groups = isempty(ARGS) ? collect(test_groups) : ARGS

unknown_groups = setdiff(selected_groups, test_groups)
isempty(unknown_groups) || error("Unknown groups: $(join(unknown_groups, ", ")). The groups are $(join(test_groups, ", ")).")

@testset "BreezeTABLES" begin
    "consistency" in selected_groups && include(joinpath(@__DIR__, "test_consistency.jl"))

    # The other groups build models
    if any(in(selected_groups), ("setup", "statistics", "runs"))
        include(joinpath(@__DIR__, "utilities.jl"))
        include(joinpath(@__DIR__, "small_models.jl"))
    end

    "setup" in selected_groups && include(joinpath(@__DIR__, "test_setup.jl"))
    "statistics" in selected_groups && include(joinpath(@__DIR__, "test_statistics.jl"))
    "runs" in selected_groups && include(joinpath(@__DIR__, "test_runs.jl"))
end
