#!/bin/bash
set -eu
d=$1
n=$2
lo=$3
hi=$4
budget=$5
split=$6
shift 6
umask 077
for ((i=0;i<n;i++)); do
 for h in "$@"; do
  home="$PWD/$d/$h/k$i"
  mkdir -p "$home"
  HOME="$home" nice -n 10 bash kit.sh worker.py "$d" "$h" "$split" "$lo" "$hi" "$budget" "$i" >"$home/log" 2>&1 </dev/null &
  sleep .23
 done
done
wait
date
