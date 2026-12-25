#!/usr/bin/env bash
# Evaluate a controller image the way the maintainers re-run leaderboard submissions
# (docs/evaluation/leaderboard.md): MuJoCo, sim, evaluation seeds 0-9, one controller container per case.
#
#   examples/submission/evaluate_image.sh --image IMAGE --method NAME --batch BATCH \
#       (--suite SUITE [--robot ROBOT] | --task TASK --case NAME) [--artifacts DIR] [--gpus SPEC] \
#       [--training-seed N] [--build-record PATH] [--socket-dir DIR] [--seeds "S ..." | --random-seeds N] \
#       [--jobs N] [--timing | --no-timing]
#
# The batch comes from `h2r-bench create-evaluation-batch`. The image must provide
# `controller --socket <path> --case <case_id> --method <name>`; --artifacts is mounted read-only at
# /artifacts and --gpus is passed to `docker run --gpus`. --build-record links the method's
# time-stage records (with --suite, a path containing {case_id}); the summary then also checks the
# checkpoint hash. H2R_BENCH replaces the bench command (default h2r-bench), for example when the
# bench runs in its own container; the batch, suite, task and socket directory must then have the
# same paths inside and outside it. --seeds replaces seeds 0-9; --random-seeds draws N unpublished seeds, which
# are recorded in the batch but not printed. A batch holds one seed set: use another batch for another set.
# --timing runs one episode per case serially first (default for set 1 and single tasks on public seeds).
# --robot runs only the cases of one robot of the suite.
# --jobs runs N cases at a time (default 1), each logged to <batch>/logs/<case>.log; they share --gpus.
set -euo pipefail

read -r -a h2r <<< "${H2R_BENCH:-h2r-bench}"
image="" method="" batch="" suite="" task="" case="" artifacts="" gpus="" training_seed="" build_record="" socket_dir=""
robot="" seeds="" random_seeds="" jobs=1 timing=auto
while [ $# -gt 0 ]; do
  case $1 in
    --image|--method|--batch|--suite|--robot|--task|--case|--artifacts|--gpus|--training-seed|--build-record|--socket-dir|--seeds|--random-seeds|--jobs)
      [ $# -ge 2 ] || { echo "$1 needs a value" >&2; exit 2; }
      printf -v "$(echo "${1#--}" | tr - _)" '%s' "$2"
      shift 2 ;;
    --timing) timing=yes; shift ;;
    --no-timing) timing=no; shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$image" ] && [ -n "$method" ] && [ -n "$batch" ] || { echo "--image, --method and --batch are required" >&2; exit 2; }
if { [ -n "$suite" ] && [ -n "$task" ]; } || { [ -z "$suite" ] && { [ -z "$task" ] || [ -z "$case" ]; }; }; then
  echo "Give either --suite, or --task with --case" >&2; exit 2
fi
if [ -n "$robot" ] && [ -z "$suite" ]; then
  echo "--robot selects cases of a --suite" >&2; exit 2
fi

batch=$(realpath "$batch")
created_socket_dir=""
if [ -z "$socket_dir" ]; then
  socket_dir=$(mktemp -d "${TMPDIR:-/tmp}/h2r-sock.XXXXXX")
  created_socket_dir=$socket_dir
fi
mkdir -p "$socket_dir"
socket_dir=$(realpath "$socket_dir")
trap '[ -z "$created_socket_dir" ] || rm -rf "$created_socket_dir"' EXIT

declare_args=() server_seed=() robot_args=()
[ -z "$robot" ] || robot_args+=(--robot "$robot")
if [ "$timing" = auto ]; then
  timing=yes
  if [ -n "$random_seeds" ]; then
    timing=no
  elif [ -n "$suite" ]; then
    version=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("provenance", {}).get("suite_version", ""))' "$suite/suite.json")
    [[ "$version" = v* || "$version" = set1-* ]] || timing=no
  fi
fi
[ "$timing" = no ] || declare_args+=(--timing)
if [ -n "$training_seed" ]; then
  declare_args+=(--training-seed "$training_seed")
  server_seed=("training_seed=$training_seed")
fi
if [ -n "$build_record" ]; then
  # Relative to the working directory, like the other paths (declare-evaluation reads it relative to the batch).
  [[ "$build_record" = /* ]] || build_record="$PWD/$build_record"
  declare_args+=(--build-record "$build_record")
fi
if [ -n "$seeds" ] && [ -n "$random_seeds" ]; then
  echo "Give --seeds or --random-seeds, not both" >&2; exit 2
fi
if [ -n "$random_seeds" ]; then
  seeds=$(python3 -c 'import secrets, sys; print(*(10**9 + secrets.randbelow(2**62 - 10**9) for _ in range(int(sys.argv[1]))))' "$random_seeds")
fi
seed_list=(0 1 2 3 4 5 6 7 8 9)
if [ -n "$seeds" ]; then
  read -r -a seed_list <<< "$seeds"
  declare_args+=(--seeds "${seed_list[@]}")
fi
docker_extra=()
[ -z "$gpus" ] || docker_extra+=(--gpus "$gpus")
[ -z "$artifacts" ] || docker_extra+=(-v "$(realpath "$artifacts"):/artifacts:ro")

# Declare first: the summary counts the declared set, so a case that fails to run still counts.
cases=()
if [ -n "$suite" ]; then
  suite=$(realpath "$suite")
  "${h2r[@]}" declare-evaluation --batch "$batch" --suite "$suite" "${robot_args[@]}" --method "$method" \
    --backend mujoco --modes sim "${declare_args[@]}"
  while IFS=$'\t' read -r case_id task_dir; do
    name=$(echo "$case_id" | tr '/+' '-_')
    cases+=("$case_id"$'\t'"$task_dir"$'\t'"$name")
  done < <("${h2r[@]}" list-suite "$suite" "${robot_args[@]}")
else
  task=$(realpath "$task")
  "${h2r[@]}" prepare-metrics task="$task" batch="$batch" name="$case"
  "${h2r[@]}" declare-evaluation --batch "$batch" --method "$method" --case "$case" --task "$task" \
    --spec "inputs/metric-specs/$case" --run-prefix "$method-$case" --backend mujoco --modes sim "${declare_args[@]}"
  cases+=("$case"$'\t'"$task"$'\t'"$case")
fi

[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || { echo "--jobs takes a positive integer" >&2; exit 2; }

run_case() {
  local index=$1 case_id=$2 task_dir=$3 name=$4 suffix=${5:-} sock server
  local run_seeds
  run_seeds=$(IFS=,; echo "${seed_list[*]}")
  [ -z "$suffix" ] || run_seeds=${seed_list[0]}
  sock="$socket_dir/$index.sock"
  rm -f "$sock"
  "${h2r[@]}" evaluate-server task="$task_dir" spec="$batch/inputs/metric-specs/$name" mode=sim backend=mujoco \
    "${server_seed[@]}" "seeds=[$run_seeds]" socket="$sock" batch="$batch" name="$method-$name-sim$suffix" video.enabled=false &
  server=$!
  until [ -S "$sock" ] || ! kill -0 "$server" 2>/dev/null; do sleep 1; done
  if [ -S "$sock" ]; then
    # No network, no privileges, read-only image; the controller runs as the server's user so that
    # it may open the socket, and can write only to /tmp.
    docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
      --read-only --tmpfs /tmp:exec,mode=1777 --cap-drop ALL --security-opt no-new-privileges \
      -v "$socket_dir:/sockets" "${docker_extra[@]}" \
      "$image" controller --socket "/sockets/$index.sock" --case "$case_id" --method "$method" < /dev/null \
      || echo "controller exited with an error on $case_id" >&2
  fi
  wait "$server" || echo "evaluate-server exited with an error on $case_id" >&2
}

if [ "$timing" = yes ]; then
  index=0
  for row in "${cases[@]}"; do
    IFS=$'\t' read -r case_id task_dir name <<< "$row"
    index=$((index + 1))
    echo "[timing $index/${#cases[@]}] $case_id"
    run_case "$index" "$case_id" "$task_dir" "$name" -timing
  done
fi

index=0
for row in "${cases[@]}"; do
  IFS=$'\t' read -r case_id task_dir name <<< "$row"
  index=$((index + 1))
  echo "[$index/${#cases[@]}] $case_id"
  if [ "$jobs" -eq 1 ]; then
    run_case "$index" "$case_id" "$task_dir" "$name"
  else
    while [ "$(jobs -rp | wc -l)" -ge "$jobs" ]; do wait -n || true; done
    run_case "$index" "$case_id" "$task_dir" "$name" > "$batch/logs/$name.log" 2>&1 &
  fi
done
wait

"${h2r[@]}" summarize-evaluations --batch "$batch"
