#!/bin/bash
# Build a checked ERF container image from one ERF commit and pinned dependencies. See Docs/sphinx_doc/containers.rst.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: Build/containers/build_erf_container.sh [--target cpu|perlmutter-gpu] [--erf COMMIT] [--erf-sha256 HEX]
                                               [--engine docker|podman|podman-hpc] [--jobs N] [--tag NAME] [--no-check]

  --target      cpu (default): CPU with Open MPI, for the build host's architecture (x86_64 or aarch64).
                perlmutter-gpu: A100 (sm_80), CUDA 13, MPICH that podman-hpc --mpi swaps for Cray MPICH.
  --erf         the ERF commit to build (default: HEAD of the checkout this script is in).
  --erf-sha256  stop unless the ERF source tarball (the commit with all submodules) has this sha256.
  --engine      the container engine (default: podman-hpc if present, else docker, else podman).
  --jobs        build parallelism (default: 8).
  --tag         the image name and tag (default: erf:<short commit>-<target>).
  --no-check    do not run check_image.sh in the built image (perlmutter-gpu never runs it here: it needs a GPU node).

Steps: download each dependency and check it against sources.sha256; make the ERF source tarball from a fresh clone
with its submodules and print its sha256; build the image; run check_image.sh in it; print the image id.
Exit codes: 2 usage, 3 a dependency does not match its pin, 4 the ERF tarball does not match --erf-sha256,
5 the build failed, 6 the checks failed.
EOF
}

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
target=cpu erf=HEAD want_sha= engine= jobs=8 tag= check=1
while [ $# -gt 0 ]; do
  case $1 in
    --target) target=$2; shift 2 ;;
    --erf) erf=$2; shift 2 ;;
    --erf-sha256) want_sha=$2; shift 2 ;;
    --engine) engine=$2; shift 2 ;;
    --jobs) jobs=$2; shift 2 ;;
    --tag) tag=$2; shift 2 ;;
    --no-check) check=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done
case $target in
  cpu) deps="openmpi-4.1.8.tar.bz2 fftw-3.3.10.tar.gz hdf5-1.14.6.tar.gz netcdf-c-4.9.3.tar.gz netcdf-fortran-4.6.2.tar.gz" ;;
  perlmutter-gpu) deps="mpich-4.2.2.tar.gz fftw-3.3.10.tar.gz hdf5-1.14.6.tar.gz netcdf-c-4.9.3.tar.gz netcdf-fortran-4.6.2.tar.gz"; check=0 ;;
  *) echo "unknown target: $target" >&2; usage >&2; exit 2 ;;
esac
if [ -z "$engine" ]; then
  for e in podman-hpc docker podman; do command -v "$e" > /dev/null && { engine=$e; break; }; done
fi
[ -n "$engine" ] || { echo "no container engine found" >&2; exit 2; }

commit=$(git -C "$repo" rev-parse --verify "$erf^{commit}")
short=${commit:0:8}
tag=${tag:-erf:$short-$target}
ctx=${CONTEXT_DIR:-$PWD/erf-container-context}
mkdir -p "$ctx/src"
echo "ERF $commit, target $target, engine $engine, context $ctx"

# 1. Dependencies, each checked against its pin.
for f in $deps; do
  want=$(awk -v f="$f" '$2 == f {print $1}' "$here/sources.sha256")
  url=$(awk -v f="$f" '$1 == f {print $2}' "$here/sources.urls")
  [ -n "$want" ] && [ -n "$url" ] || { echo "no pin or no URL for $f" >&2; exit 3; }
  if [ ! -f "$ctx/src/$f" ] || ! echo "$want  $ctx/src/$f" | sha256sum -c --status -; then
    curl -fsSL -o "$ctx/src/$f" "$url"
  fi
  echo "$want  $ctx/src/$f" | sha256sum -c - || { echo "$f does not match its pin" >&2; exit 3; }
done

# 2. The ERF source: a fresh clone of this checkout at the commit, with every submodule, packed so the same commit always gives the same tarball.
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
git clone -q --no-local "$repo" "$work/erf"
git -C "$work/erf" checkout -q --detach "$commit"
git -C "$work/erf" remote set-url origin "$(git -C "$repo" remote get-url origin 2>/dev/null || echo https://github.com/erf-model/ERF.git)"
git -C "$work/erf" -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init --recursive -q
tar --sort=name --mtime='2000-01-01 00:00Z' --owner=0 --group=0 --numeric-owner --exclude-vcs -cf - -C "$work/erf" . | gzip -n > "$ctx/src/erf-src.tar.gz"
erf_sha=$(sha256sum "$ctx/src/erf-src.tar.gz" | cut -d' ' -f1)
echo "ERF source tarball sha256 $erf_sha"
if [ -n "$want_sha" ] && [ "$want_sha" != "$erf_sha" ]; then echo "the ERF tarball does not match --erf-sha256" >&2; exit 4; fi

# 3. The build.
cp "$here/sources.sha256" "$here/build_deps.sh" "$here/check_image.sh" "$here"/*.cmake "$here/Containerfile.$target" "$ctx/"
"$engine" build -f "$ctx/Containerfile.$target" --build-arg ERF_COMMIT="$commit" --build-arg ERF_SRC_SHA256="$erf_sha" \
  --build-arg JOBS="$jobs" -t "$tag" "$ctx" || exit 5

# 4. The checks.
if [ $check -eq 1 ]; then
  "$engine" run --rm "$tag" /opt/erf/check/check_image.sh || exit 6
fi
id=$("$engine" image inspect --format '{{.Id}}' "$tag")
echo "ERF_IMAGE $tag id=$id erf=$commit erf_src_sha256=$erf_sha target=$target"
