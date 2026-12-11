#!/bin/bash
# Submit a TABLES case to a Casper GPU as a chain of jobs, followed by the jobs that post-process it
# and compute its spectra.
#
#     jobs/submit_case.sh flat_u00            # the protocol at full size
#     jobs/submit_case.sh flat_u00 RUN=test WALLTIME=00:30:00 TABLES_WALL_TIME_LIMIT=600 \
#                         TABLES_NX=64 TABLES_NY=128 TABLES_STOP_TIME=600 TABLES_STATISTICS_WINDOW=300
#
# Each job (run_case.pbs) is one segment of the run: it stops before its wall time, writes a
# checkpoint and submits the next segment, which continues from it. The last one writes the
# statistics and the snapshot and submits the post-processing (postprocess.pbs), which interpolates
# the output and then animates it, and the spectra (spectra.pbs). The output goes to the run
# directory output/$RUN of the repository, and the animations to animations/ of the repository. Git
# ignores what is in both.
#
# The jobs use a copy of the scripts and of the Julia environment that is taken here, in code/ of
# the run directory, so that later changes to the repository do not reach a run that is under way.
#
# Settings, given as NAME=value after the case:
#   RUN            name of the run directory (default: the case)
#   GPU_TYPE       GPU of the segments, for example a100, h100 or v100 (default: the one that
#                  run_case.pbs asks for)
#   WALLTIME       wall time of a segment (default: the one that run_case.pbs asks for)
#   MAX_SEGMENTS   the chain stops after this many segments, complete or not (default: 8)
#   EMAIL          address that PBS writes to (default: the one in the job scripts). It writes when
#                  the post-processing of the case ends, which is when the case is done, and when
#                  it aborts a job of the chain.
#   TABLES_*       settings of run_case.jl. TABLES_WALL_TIME_LIMIT defaults to the wall time of a
#                  segment minus one hour, which leaves time to start Julia and to write the last
#                  checkpoint and the final files.
#
# The settings are written to settings.env in the run directory and apply to every segment.
#
# To continue a run by hand, for example after a job failed, to post-process a run by hand, complete
# or not, and to compute the spectra of a complete run by hand:
#
#     jobs/submit_case.sh --continue <run directory> <segment>
#     jobs/submit_case.sh --postprocess <run directory>
#     jobs/submit_case.sh --animate <run directory>
#     jobs/submit_case.sh --spectra <run directory>
#
# --animate makes the animations again from the files that are already interpolated. A segment
# always uses the copy of the code in the run directory. The post-processing and the spectra use
# the scripts that belong to the submit_case.sh that is called: called from the repository,
# --animate animates a run again after animate.py has changed.
#
# The files to send to the organizers are not made by the chain. To write them in the run
# directory, from the files that the post-processing has interpolated (protocol_files.py):
#
#     jobs/submit_case.sh --protocol-files <run directory> <surname>
#
# where <surname> is the surname of the person who sends them, which ends their names.
set -euo pipefail

# The repository, or its copy in a run directory when a job of the chain calls this script
repository=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)

# The resources of the jobs and the address of their mail are in the #PBS lines of the job scripts.
# These functions give the options of qsub that replace them when a setting is given. The select
# statement is the one of run_case.pbs with another GPU. The settings of a run made before EMAIL
# was a setting do not have it.
segment_resources() {
    [ -z "${GPU_TYPE:-}" ] || echo "-l select=1:ncpus=8:ngpus=1:gpu_type=$GPU_TYPE:mem=64GB"
    [ -z "${WALLTIME:-}" ] || echo "-l walltime=$WALLTIME"
}

mail_address() {
    [ -z "${EMAIL:-}" ] || echo "-M $EMAIL"
}

submit_segment() { # <run directory> <segment>
    source "$1/settings.env"
    qsub $(segment_resources) $(mail_address) -N "$RUN-$2" \
         -o "$1/logs/segment$2.pbs.log" \
         -v "RUN_DIR=$1,SEGMENT=$2" \
         "$CODE/jobs/run_case.pbs"
}

submit_postprocessing() { # <run directory> <name of the logs> <interpolate first: true or false>
    source "$1/settings.env"

    # The settings of a run made before the animations had their own directory do not have ANIMATIONS
    qsub $(mail_address) -N "$RUN-$2" -o "$1/logs/$2.pbs.log" \
         -v "RUN_DIR=$1,POSTPROCESSING_CODE=$repository,ANIMATIONS=${ANIMATIONS:-$repository/animations},LOG=$1/logs/$2.out,INTERPOLATE=$3" \
         "$repository/jobs/postprocess.pbs"
}

submit_spectra() { # <run directory>
    source "$1/settings.env"
    qsub $(mail_address) -N "$RUN-spectra" -o "$1/logs/spectra.pbs.log" -v "RUN_DIR=$1,SPECTRA_CODE=$repository" \
         "$repository/jobs/spectra.pbs"
}

submit_protocol_files() { # <run directory> <surname>
    source "$1/settings.env"
    qsub $(mail_address) -N "$RUN-protocol" -o "$1/logs/protocol_files.pbs.log" \
         -v "RUN_DIR=$1,POSTPROCESSING_CODE=$repository,SURNAME=$2" \
         "$repository/jobs/protocol_files.pbs"
}

if [[ ${1:-} == --* ]]; then
    # The jobs need the absolute path of the run directory
    run_directory=$(cd "$2" && pwd -P)

    case $1 in
        --continue) submit_segment "$run_directory" "$3" ;;
        --postprocess) submit_postprocessing "$run_directory" postprocessing true ;;
        --animate) submit_postprocessing "$run_directory" animation false ;;
        --spectra) submit_spectra "$run_directory" ;;
        --protocol-files) submit_protocol_files "$run_directory" "${3:?give the surname of the person who sends the files}" ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac

    exit
fi

CASE=$1
shift

RUN=$CASE
GPU_TYPE=
WALLTIME=
MAX_SEGMENTS=8
EMAIL=
tables_settings=()

for setting in "$@"; do
    case $setting in
        RUN=* | GPU_TYPE=* | WALLTIME=* | MAX_SEGMENTS=* | EMAIL=*) declare "$setting" ;;
        TABLES_*=*) tables_settings+=("$setting") ;;
        *) echo "Unknown setting: $setting"; exit 1 ;;
    esac
done

run_directory=$repository/output/$RUN

if [ -e "$run_directory/settings.env" ]; then
    echo "$run_directory already holds a run"
    exit 1
fi

if [[ " ${tables_settings[*]} " != *" TABLES_WALL_TIME_LIMIT="* ]]; then
    # The wall time of a segment is the setting, or else what run_case.pbs asks for
    walltime=${WALLTIME:-$(sed -n 's/^#PBS -l walltime=//p' "$repository/jobs/run_case.pbs")}

    IFS=: read -r hours minutes seconds <<< "$walltime"
    wall_time_limit=$((10#$hours * 3600 + 10#$minutes * 60 + 10#$seconds - 3600))

    if [ "$wall_time_limit" -le 0 ]; then
        echo "A wall time of $walltime leaves no time for the default wall time limit: set TABLES_WALL_TIME_LIMIT"
        exit 1
    fi

    tables_settings+=("TABLES_WALL_TIME_LIMIT=$wall_time_limit")
fi

mkdir -p "$run_directory/logs" "$run_directory/code"

cp "$repository"/*.jl "$repository"/*.py "$repository"/*.toml "$run_directory/code"
cp -r "$repository/jobs" "$run_directory/code"

# The organizers' interpolation routine, where interpolate_output.py looks for it
mkdir -p "$run_directory/code/Rauchoecker_QJRMS_TABLES"
cp -r "$repository/Rauchoecker_QJRMS_TABLES/interpolation_routine" "$run_directory/code/Rauchoecker_QJRMS_TABLES"
echo "$(git -C "$repository" describe --always --dirty) of $repository" > "$run_directory/code/source"

{
    echo "RUN=$RUN"
    echo "CASE=$CASE"
    echo "CODE=$run_directory/code"
    echo "ANIMATIONS=$repository/animations"
    echo "GPU_TYPE=$GPU_TYPE"
    echo "WALLTIME=$WALLTIME"
    echo "MAX_SEGMENTS=$MAX_SEGMENTS"
    echo "EMAIL=$EMAIL"
    for setting in "${tables_settings[@]}"; do
        echo "$setting"
    done
} > "$run_directory/settings.env"

submit_segment "$run_directory" 1
