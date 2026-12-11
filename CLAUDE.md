# BreezeTABLES

Breeze.jl simulations for the TABLES large-eddy simulation intercomparison, organized by A. Rauchöcker, S. Serafin and I. Stiperski.

## What to follow

- `Rauchoecker_QJRMS_TABLES.pdf` is the reference for the model setup and the output. It is the compiled version of `ModelIntercomparison_ModelSetupAndOutput.tex` in the organizers' Overleaf project. If the two ever differ, the Overleaf source is the most recent version. The PDF in this repository has the same text as the version compiled from the Overleaf source on 26 November 2026.
- The initial profiles are the six sounding files in `Rauchoecker_QJRMS_TABLES/ModelSetUps/TABLES_soundings/`.
- The manuscript draft is not a reference for the setup. Its text described the inversion wrongly, and the organizers have since corrected it.

## Tests

- `julia --project test/runtests.jl` runs the tests at reduced size on a CPU, in about ten minutes on four cores. Its header lists the groups and what they need.
- On GitHub, the tests of a pull request start when someone with write access comments `test` on it (`.github/workflows/`). They do not run on their own for a pull request.
- `julia --project test/test_output.jl <directory> <case>` checks the files of a finished run against the protocol. It is the check to run on the production runs before they are sent.
- The numbers of the protocol that the tests use are in `test/utilities.jl`, written independently of `tables.jl`. A change of the setup has to be made in both.

## Files for the organizers

- Section 5 of the protocol asks for three files per case on the common grid, named `tables_<case>_<content>_breeze_<surname>.nc` with the contents `statistics`, `snapshots` and `spectra`. These names keep the underscores of the protocol, while the other files of a run start with `tables-`. The surname is that of the person who sends the files. It is not written in the repository: ask for it.
- `protocol_files.py` writes them from the interpolated files of a finished run, so after `interpolate_output.py`. On Casper: `jobs/submit_case.sh --protocol-files <run directory> <surname>`. The chain of jobs of a run does not make them.
- They have the 300 levels of the protocol, from 5 m to 2995 m, as the PDF and the code of the organizers' routine say. The README of the routine says 4995 m. The interpolated files continue up to the top of the domain.
- Their spectra are computed by `protocol_files.py` from the snapshots on the common grid. The spectra of `spectra.jl` are on model levels and are not sent.
- `test/test_output.jl` checks them with the other files of the run when they are in its directory.
- They go to the organizers in one `.tar.gz` or `.zip`, uploaded with a voucher from S. Serafin. The voucher expires in a few days, so it is asked for only when everything is ready (end of the protocol).

## Confirmed by the organizers

A. Rauchöcker confirmed the following by email on 26 November 2026.

- The flat and 100 m ridge cases start with a 4 K inversion on top of the mixed layer, as the protocol says. In the sounding files it lies between 1000 m and 1050 m.
- The surface heat flux of 0.12 K m/s is per horizontal area, not per surface area. The total heat input is then the same in all cases. `tables.jl` already works this way, because Oceananigans applies a bottom flux through the horizontal area of the cell, also on terrain-following grids.
- We may interpolate to the common grid with our own code (issue #4). The routine in `Rauchoecker_QJRMS_TABLES/interpolation_routine/` is the one the organizers used for CM1 output on terrain-following coordinates. It shows the conventions to match, and using it is optional.

## Model table of the manuscript

The organizers asked for a row for Breeze in the model table of the manuscript (`tab:model_list` in `ModelIntercomparison_Manuscript.tex` of the Overleaf project), describing the current setup. The row has to be updated when the wall model or the closure (issue #3) changes. The current setup is:

| Model name | Eqns. | Space discretization | Terrain implementation | SGS | Wall model |
|---|---|---|---|---|---|
| Breeze | Compress. | finite volume | terrain following | none (implicit, fifth-order WENO) | Monin-Obukhov similarity (Högström 1996) |

## Breeze version

- The environment has Breeze 0.15.1 with Oceananigans 0.117.2. Before changing them, check the GPU memory of the runs at full size: an 80 GB GPU (A100 or H100) offers 79 GiB, and the ridge cases take 75.5 of them.
- Breeze 0.15.5 does not fit (measured on 10 December 2026). Its acoustic substepper holds 5.6 more three-dimensional fields, each 1.47 GiB at full size, so that the model of a ridge case alone takes 78.5 GiB, and a run at full size ran out of memory while it built the model. The flat cases would fit with about 3 GiB to spare. The code needs no change for 0.15.5 and passes the tests with it, on a CPU and on a GPU: the branch `tc/breeze-upgrade` has that environment.

## Wall model

- The stress at the surface comes from Monin-Obukhov similarity theory applied at the lowest level, with the heat flux of the protocol and the stability function of Högström (1996) that Breeze has (issue #2). Without a heat flux it is the logarithmic law that the runs used before.
- `similarity_drag_coefficient.jl` solves the relations of the theory for the friction velocity. It is written to move into Breeze: when a version of Breeze has it, use that one and remove the file.
- The output variable `ust` is not the friction velocity of the wall model. Section 3.1 of the protocol defines it with the logarithmic law, whatever the wall model, and `protocol_output.jl` follows that.
