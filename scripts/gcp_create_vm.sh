#!/usr/bin/env bash
# Create the CrossWatch GPU VM, falling back across zones (and from L4 to T4) when a zone has no capacity.
# Run on the LAPTOP from the project folder. Reads PROJECT / ZONE / VM from .env and, on success, writes the
# zone it landed in back to .env (ZONE=...), so the rest of GCP.md keeps working.
#
#   bash scripts/gcp_create_vm.sh                       # on-demand, L4 zones then T4 zones, one sweep
#   bash scripts/gcp_create_vm.sh --mode spot --loop    # Spot (60-70% off), keep sweeping until one sticks
#   bash scripts/gcp_create_vm.sh --mode flex           # DWS Flex-start: queue in each zone for up to --wait
#   bash scripts/gcp_create_vm.sh --gpu t4 --dry-run    # only T4 zones; print commands, create nothing
#
# Options:
#   --mode ondemand|spot|flex   provisioning model (default ondemand)
#   --gpu  any|l4|t4            which GPU(s) to try; "any" = all L4 zones first, then all T4 zones (default any)
#   --zones "z1 z2 ..."         try exactly these zones (each still filtered to ones that offer the GPU)
#   --anywhere                  also try Canada/Europe zones after the US ones (default: US only)
#   --loop                      after a full sweep with no capacity, wait --sleep and sweep again (Ctrl-C to stop)
#   --sleep SECONDS             pause between sweeps with --loop (default 120)
#   --wait DURATION             flex only: how long to queue per zone, 90s..2h (default 2h)
#   --run DURATION              flex only: max run time before the VM is stopped, 10m..7d (default 7d)
#   --dry-run                   print the gcloud commands, don't run them
#
# Env overrides: IMAGE_FAMILY (default common-cu129-ubuntu-2204-nvidia-580), DISK_SIZE (default 250GB).
set -uo pipefail
cd "$(dirname "$0")/.."

# ---------- config ----------
[ -f .env ] && set -a && . ./.env && set +a
: "${PROJECT:?set PROJECT in .env}"
: "${VM:?set VM in .env}"
ZONE="${ZONE:-us-central1-a}"
IMAGE_FAMILY="${IMAGE_FAMILY:-common-cu129-ubuntu-2204-nvidia-580}"
DISK_SIZE="${DISK_SIZE:-250GB}"

MODE=ondemand GPU=any ZONES_ARG="" ANYWHERE=0 LOOP=0 SLEEP=120 WAIT=2h RUN=7d DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --mode)    MODE="$2"; shift 2 ;;
    --gpu)     GPU="$2"; shift 2 ;;
    --zones)   ZONES_ARG="$2"; shift 2 ;;
    --anywhere) ANYWHERE=1; shift ;;
    --loop)    LOOP=1; shift ;;
    --sleep)   SLEEP="$2"; shift 2 ;;
    --wait)    WAIT="$2"; shift 2 ;;
    --run)     RUN="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
case "$MODE" in ondemand|spot|flex) ;; *) echo "--mode must be ondemand|spot|flex" >&2; exit 2 ;; esac
case "$GPU" in any|l4|t4) ;; *) echo "--gpu must be any|l4|t4" >&2; exit 2 ;; esac

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

# ---------- candidate (gpu, zone) list ----------
# Zones that actually offer each GPU, from the API; preferred zone (.env ZONE) first, then US zones, then the rest.
zones_for() {  # $1 = accelerator type
  local all
  all=$(gcloud compute accelerator-types list --project "$PROJECT" \
          --format="value(name,zone.basename())" 2>/dev/null | awk -v a="$1" '$1==a {print $2}')
  if [ -n "$ZONES_ARG" ]; then
    for z in $ZONES_ARG; do echo "$all" | grep -qx "$z" && echo "$z"; done
    return
  fi
  echo "$all" | grep -qx "$ZONE" && echo "$ZONE"
  echo "$all" | grep -v -x "$ZONE" | grep '^us-' | sort
  [ "$ANYWHERE" = 1 ] && { echo "$all" | grep -v '^us-' | grep -v -x "$ZONE" | sort | grep -E '^(northamerica|europe)-'; }
  true
}

CANDIDATES=()
[ "$GPU" != t4 ] && for z in $(zones_for nvidia-l4);       do CANDIDATES+=("l4:$z"); done
[ "$GPU" != l4 ] && for z in $(zones_for nvidia-tesla-t4); do CANDIDATES+=("t4:$z"); done
[ ${#CANDIDATES[@]} -eq 0 ] && { echo "No zones offer the requested GPU (check --zones / --gpu)." >&2; exit 1; }

# ---------- helpers ----------
existing_zone() {  # prints the zone if an instance named $VM already exists anywhere in the project
  gcloud compute instances list --project "$PROJECT" --filter="name=$VM" --format="value(zone.basename())" 2>/dev/null | head -1
}

build_cmd() {  # $1 = gpu, $2 = zone  -> fills CMD array
  local gpu="$1" zone="$2"
  CMD=(gcloud compute instances create "$VM" --project "$PROJECT" --zone "$zone"
       --image-project=deeplearning-platform-release --image-family="$IMAGE_FAMILY"
       --boot-disk-size="$DISK_SIZE" --boot-disk-type=pd-balanced
       --maintenance-policy=TERMINATE --metadata=install-nvidia-driver=True)
  if [ "$gpu" = l4 ]; then
    CMD+=(--machine-type=g2-standard-8)
  else
    CMD+=(--machine-type=n1-standard-8 --accelerator=type=nvidia-tesla-t4,count=1)
  fi
  case "$MODE" in
    spot) CMD+=(--provisioning-model=SPOT --instance-termination-action=STOP) ;;
    flex) CMD+=(--provisioning-model=FLEX_START --instance-termination-action=STOP
                --max-run-duration="$RUN" --request-valid-for-duration="$WAIT" --async) ;;
  esac
}

# Errors that mean "no capacity here, try elsewhere". Anything else (quota, permissions, bad flag) aborts.
is_stockout() {
  grep -qiE 'ZONE_RESOURCE_POOL_EXHAUSTED|resource pool exhausted|does not have enough resources|not enough resources|currently unavailable|STOCKOUT|capacity' <<<"$1"
}

finish() {  # $1 = gpu, $2 = zone
  log "SUCCESS: $VM is up in $2 with $(echo "$1" | tr a-z A-Z) ($MODE)."
  if grep -q '^ZONE=' .env 2>/dev/null; then
    sed -i '' "s/^ZONE=.*/ZONE=$2/" .env 2>/dev/null || sed -i "s/^ZONE=.*/ZONE=$2/" .env
  else
    echo "ZONE=$2" >> .env
  fi
  gcloud config set compute/zone "$2" >/dev/null 2>&1
  log "Wrote ZONE=$2 to .env and gcloud config. Next: gcloud compute ssh $VM   then   gcloud compute config-ssh"
  exit 0
}

try_direct() {  # on-demand / spot: one synchronous attempt. returns 0 ok, 1 stockout, exits on other errors
  local gpu="$1" zone="$2" out
  build_cmd "$gpu" "$zone"
  if [ $DRY -eq 1 ]; then echo "  ${CMD[*]}"; return 1; fi
  if out=$("${CMD[@]}" 2>&1); then finish "$gpu" "$zone"; fi
  if is_stockout "$out"; then
    log "  no capacity: $(grep -m1 -iE 'exhausted|enough resources|unavailable|stockout|capacity' <<<"$out" | sed 's/^ *//' | cut -c1-140)"
    # a failed create can leave a stub instance behind; clear it so the next zone can reuse the name
    local z; z=$(existing_zone); [ -n "$z" ] && gcloud compute instances delete "$VM" --zone "$z" --project "$PROJECT" --quiet >/dev/null 2>&1
    return 1
  fi
  echo "$out" >&2
  log "Create failed for a reason other than capacity (see above). Stopping."
  exit 1
}

try_flex() {  # DWS Flex-start: submit async, then watch the instance until RUNNING or the request expires
  local gpu="$1" zone="$2" out op start now status opstat operr
  build_cmd "$gpu" "$zone"
  if [ $DRY -eq 1 ]; then echo "  ${CMD[*]}"; return 1; fi
  if ! out=$("${CMD[@]}" 2>&1); then
    if is_stockout "$out"; then log "  rejected immediately: $(echo "$out" | tail -1 | cut -c1-140)"; return 1; fi
    echo "$out" >&2; log "Flex-start request failed (see above). Stopping."; exit 1
  fi
  op=$(grep -oE 'operations/[A-Za-z0-9_-]+' <<<"$out" | head -1 | cut -d/ -f2)
  log "  queued in $zone (request valid for $WAIT). Waiting for capacity; Ctrl-C leaves the request queued,"
  log "  cancel it with: gcloud compute instances delete $VM --zone $zone --quiet"
  start=$(date +%s)
  while :; do
    sleep 30
    now=$(( $(date +%s) - start ))
    status=$(gcloud compute instances describe "$VM" --zone "$zone" --project "$PROJECT" --format="value(status)" 2>/dev/null)
    if [ "$status" = RUNNING ]; then finish "$gpu" "$zone"; fi
    if [ -n "$op" ]; then
      opstat=$(gcloud compute operations describe "$op" --zone "$zone" --project "$PROJECT" --format="value(status)" 2>/dev/null)
      operr=$(gcloud compute operations describe "$op" --zone "$zone" --project "$PROJECT" --format="value(error.errors[0].message)" 2>/dev/null)
    fi
    printf '\r[%s]   waiting %3dm%02ds  instance=%-12s request=%-8s' "$(date +%H:%M:%S)" $((now/60)) $((now%60)) "${status:-none}" "${opstat:-?}"
    if [ -n "${operr:-}" ] || { [ "${opstat:-}" = DONE ] && case "$status" in ''|TERMINATED|STOPPED|STOPPING) true ;; *) false ;; esac; }; then
      echo; log "  request ended without capacity: ${operr:-instance gone}"
      local z; z=$(existing_zone); [ -n "$z" ] && gcloud compute instances delete "$VM" --zone "$z" --project "$PROJECT" --quiet >/dev/null 2>&1
      return 1
    fi
  done
}

# ---------- main ----------
z=$(existing_zone)
if [ -n "$z" ] && [ $DRY -eq 0 ]; then
  log "An instance named $VM already exists in $z (status: $(gcloud compute instances describe "$VM" --zone "$z" --project "$PROJECT" --format='value(status)'))."
  log "Start it with: gcloud compute instances start $VM --zone $z   (or delete it to create a new one)"
  exit 1
fi

log "mode=$MODE gpu=$GPU image=$IMAGE_FAMILY; ${#CANDIDATES[@]} zone(s) to try:"
log "  ${CANDIDATES[*]}"
sweep=1
while :; do
  [ $sweep -gt 1 ] && log "sweep $sweep"
  for c in "${CANDIDATES[@]}"; do
    gpu="${c%%:*}" zone="${c#*:}"
    log "trying $(echo "$gpu" | tr a-z A-Z) in $zone"
    if [ "$MODE" = flex ]; then try_flex "$gpu" "$zone"; else try_direct "$gpu" "$zone"; fi
  done
  [ $DRY -eq 1 ] && exit 0
  if [ $LOOP -eq 0 ]; then log "No capacity in any zone this sweep. Re-run with --loop, or try --mode flex."; exit 1; fi
  log "No capacity anywhere; sleeping ${SLEEP}s before the next sweep (Ctrl-C to stop)."
  sleep "$SLEEP"; sweep=$((sweep+1))
done
