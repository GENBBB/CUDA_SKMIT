#!/bin/bash
list=$(awk '/^Cpus_allowed_list/ {print $2}' /proc/self/status)
first=
second=
for r in ${list//,/ }; do
    a=${r%-*}
    b=${r#*-}
    for ((c = a; c <= b; c++)); do
        case $((c % 8)) in
            0) first+="$c " ;;
            4) second+="$c " ;;
        esac
    done
done
if [ "$1" = "--rank" ]; then
    shift
    cpus=($first$second)
    cpu=${cpus[${OMPI_COMM_WORLD_LOCAL_RANK:-0}]}
    if [ -n "$cpu" ]; then exec taskset -c "$cpu" "$@"; fi
    exec "$@"
fi
export GOMP_CPU_AFFINITY="$first$second"
exec "$@"
