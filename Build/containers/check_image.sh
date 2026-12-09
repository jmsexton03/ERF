#!/bin/bash
# Checks run inside a built ERF image (build_erf_container.sh runs it after the build; run it yourself with
# `<engine> run --rm <image> /opt/erf/check/check_image.sh`). It needs no GPU unless ERF_CHECK_GPU=1.
#  1. every library erf_exec and fcompare link is found (ldd);
#  2. erf_exec --validate-input accepts the regression deck (skipped, and said, for an ERF that predates the flag);
#  3. a 2-step run of the deck on 1 rank, and with mpirun on 4 ranks, each writing a plotfile with its job_info;
#  4. fcompare finds the two plotfiles equal.
# Prints CHECK PASS or CHECK FAIL last; exit 0 only on PASS.
set -u
erf=/opt/erf/bin/erf_exec; fcomp=/opt/erf/bin/fcompare; deck=/opt/erf/check/inputs
work=$(mktemp -d); cd "$work" || exit 1
fail=0
step() { echo "== $*"; }
bad() { echo "FAIL: $*"; fail=1; }

step "build"; cat /opt/erf/BUILD
step "libraries"
for b in "$erf" "$fcomp"; do
  [ -x "$b" ] || bad "$b missing"
  if ldd "$b" | grep 'not found'; then bad "$b has a library that is not found"; fi
done

step "validate-input"
"$erf" --validate-input "$deck" --format=json > validate.json 2>&1; rc=$?
if grep -q 'Input file does not exist = --validate-input' validate.json; then
  echo "SKIP: this ERF predates --validate-input"
elif [ $rc -ne 0 ] || ! grep -q '"status":"passed"' validate.json; then
  bad "--validate-input exit $rc"; tail -5 validate.json
else
  echo "passed"
fi

run() {  # name ranks
  local name=$1 np=$2 launch=()
  [ "$np" -gt 1 ] && launch=(mpirun -np "$np")
  "${launch[@]}" "$erf" "$deck" max_step=2 erf.plot_int_1=2 erf.plot_file_1="$name/plt" erf.check_int=-1 amr.v=0 erf.v=0 > "$name.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then bad "$name run exit $rc"; tail -5 "$name.log"; return; fi
  grep -q 'Coarse STEP 2 ends' "$name.log" || bad "$name run did not reach step 2"
  [ -f "$name/plt00002/job_info" ] || bad "$name wrote no plotfile with a job_info"
  echo "$name: exit 0, plotfile $name/plt00002"
}
mkdir -p np1 np4
step "2-step run, 1 rank";  run np1 1
step "2-step run, 4 ranks"; run np4 4

step "fcompare"
if [ -d np1/plt00002 ] && [ -d np4/plt00002 ]; then
  # -a: the 4-rank run splits the domain into more boxes, so the two BoxArrays differ while covering the same domain; without it fcompare refuses.
  "$fcomp" -a np1/plt00002 np4/plt00002 > fcompare.txt 2>&1 || { bad "fcompare: the 1-rank and 4-rank plotfiles differ"; tail -8 fcompare.txt; }
  [ $fail -eq 0 ] && echo "equal"
fi

[ -n "${ERF_CHECK_KEEP:-}" ] && { mkdir -p "$ERF_CHECK_KEEP" && cp -r np1/plt00002 "$ERF_CHECK_KEEP/" && echo "kept np1/plt00002 in $ERF_CHECK_KEEP"; }
cd / && rm -rf "$work"
[ $fail -eq 0 ] && echo "CHECK PASS" || echo "CHECK FAIL"
exit $fail
