#!/bin/bash
# Measure a job that is already running (started without memwatch): sample its cgroup from a step
# inside it until the job ends.  The TSV is written live; read it with
#   source slurm/memwatch.sh; memwatch_report slurm/logs/memwatch/memwatch_<jobid>.tsv
#   nohup bash slurm/memwatch_attach.sh <jobid> &
J=${1:?usage: memwatch_attach.sh <jobid>}
exec srun --jobid="$J" --overlap -n1 --mem=0 bash -c '
  source /home/omerdw/final_project/slurm/memwatch.sh
  cg=$(memwatch_cgroup) || exit 1
  export MEMWATCH_CGROUP=$cg MEMWATCH_PHASE_FILE=$(mktemp) MEMWATCH_LOG=/home/omerdw/final_project/slurm/logs/memwatch/memwatch_'"$J"'.tsv
  echo "attached (job started before memwatch; earlier peak not seen)" > "$MEMWATCH_PHASE_FILE"
  [ -s "$MEMWATCH_LOG" ] || echo -e "time\tphase\tneed_MB\tanon_MB\tshmem_MB\tkernel_MB\tfile_MB\tcgroup_MB" > "$MEMWATCH_LOG"
  while true; do memwatch_sample; sleep 5; done' > /dev/null 2>&1
