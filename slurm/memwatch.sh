# shellcheck shell=bash
# Real memory use of a Slurm job, for sizing --mem / --mem-per-gpu.
#
#   source /home/omerdw/final_project/slurm/memwatch.sh   # near the top of an sbatch script
#   memwatch_start                                         # once, in the top-level job script
#   memwatch_phase "train"                                 # optional; stage() in common.sh calls it
#
# Why: sacct's MaxRSS on this cluster is the job cgroup's memory, page cache included, so a job
# that reads big parquet files shows MaxRSS == --mem whatever it really needs.  The page cache is
# reclaimable; what the job cannot give back is anonymous memory (+ shmem: /dev/shm, DataLoader
# shared tensors) + kernel memory.  That sum is the "need" column below, and is what --mem must cover.
#
# A background sampler reads the job cgroup's memory.stat every MEMWATCH_EVERY seconds (default 5)
# into $MEMWATCH_LOG (default slurm/logs/memwatch/memwatch_<jobid>.tsv) and, when the job script
# exits, the peak per phase is printed to the job's stdout.  A script with its own EXIT trap sets it
# with memwatch_trap '<commands>' instead of trap.  Never fails the job.

memwatch_cgroup() {
  local cg
  cg=$(awk -F: '$1=="0"{print $3}' /proc/self/cgroup 2>/dev/null)
  cg=/sys/fs/cgroup${cg%%/step_*}
  [ -r "$cg/memory.stat" ] && echo "$cg"
}

memwatch_phase() {
  [ -n "${MEMWATCH_PHASE_FILE:-}" ] && printf '%s\n' "$*" > "$MEMWATCH_PHASE_FILE" 2>/dev/null
  return 0
}

memwatch_start() {
  [ -n "${MEMWATCH_PHASE_FILE:-}" ] && [ -e "$MEMWATCH_PHASE_FILE" ] && return 0   # running (nested script)
  local cg
  cg=$(memwatch_cgroup) || { echo "memwatch: no job cgroup, not monitoring"; return 0; }
  local id=${SLURM_ARRAY_JOB_ID:+${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}}
  id=${id:-${SLURM_JOB_ID:-$$}}
  export MEMWATCH_LOG=${MEMWATCH_LOG:-/home/omerdw/final_project/slurm/logs/memwatch/memwatch_${id}.tsv}
  mkdir -p "$(dirname "$MEMWATCH_LOG")"
  export MEMWATCH_PHASE_FILE
  MEMWATCH_PHASE_FILE=$(mktemp "${TMPDIR:-/tmp}/memwatch_phase.XXXXXX")
  echo start > "$MEMWATCH_PHASE_FILE"
  local every=${MEMWATCH_EVERY:-5}
  export MEMWATCH_CGROUP=$cg
  echo -e "time\tphase\tneed_MB\tanon_MB\tshmem_MB\tkernel_MB\tfile_MB\tcgroup_MB" > "$MEMWATCH_LOG"
  ( trap '' HUP; while [ -e "$MEMWATCH_PHASE_FILE" ]; do memwatch_sample; sleep "$every"; done ) &
  MEMWATCH_PID=$!
  # Report when the job script exits.  This sets the EXIT trap: a script that needs its own sets it
  # afterwards with memwatch_trap '<commands>', not with trap.  Slurm kills leftover processes at the end of the job, so the report must
  # come from the script itself, not from the sampler.
  memwatch_trap ""
  echo "memwatch: sampling $cg every ${every}s -> $MEMWATCH_LOG"
}

# memwatch_trap '<commands>': set an EXIT trap that also stops memwatch (use in place of trap ... EXIT).
memwatch_trap() {
  # shellcheck disable=SC2064
  trap "$1${1:+;} memwatch_stop" EXIT
}

memwatch_sample() {
  awk -v t="$(date +%s)" -v ph="$(cat "$MEMWATCH_PHASE_FILE" 2>/dev/null)" -v cur="$(cat "$MEMWATCH_CGROUP/memory.current")" '
    {v[$1]=$2}
    END {
      k = ("kernel" in v) ? v["kernel"] : v["kernel_stack"] + v["slab_unreclaimable"] + v["sock"] + v["pagetables"]
      M = 1048576
      printf "%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\n", t, ph, (v["anon"] + v["shmem"] + k) / M, v["anon"] / M, v["shmem"] / M, k / M, v["file"] / M, cur / M
    }' "$MEMWATCH_CGROUP/memory.stat" >> "$MEMWATCH_LOG" 2>/dev/null || true
}

memwatch_report() {  # memwatch_report <log.tsv>: peak per phase
  echo
  echo "==== memwatch: peak memory the job could not give back (anon + shmem + kernel; page cache excluded)"
  awk -F'\t' 'NR>1 { if ($3 > p[$2]) p[$2] = $3; if (!($2 in o)) o[$2] = ++n; if ($3 > m) m = $3; if ($8 > c) c = $8 }
    END { for (ph in o) ord[o[ph]] = ph
          for (i = 1; i <= n; i++) printf "  %-70s %7.1f GB\n", substr(ord[i], 1, 70), p[ord[i]] / 1024
          printf "  %-70s %7.1f GB   (cgroup incl. page cache: %.1f GB)\n", "JOB PEAK", m / 1024, c / 1024 }' "${1:-$MEMWATCH_LOG}"
  echo "  log: ${1:-$MEMWATCH_LOG}"
}

memwatch_stop() {
  [ -n "${MEMWATCH_PID:-}" ] || return 0
  memwatch_sample
  rm -f "$MEMWATCH_PHASE_FILE"
  kill "$MEMWATCH_PID" 2>/dev/null
  MEMWATCH_PID=
  memwatch_report "$MEMWATCH_LOG"
  return 0
}
