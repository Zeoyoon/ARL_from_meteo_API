#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
source_dir="$here/hysplit_data2arl"
build_dir="$here/build"
mkdir -p "$build_dir/metprog"
for part in metprog/library api2arl era52arl mer2arl; do
    if [[ ! -d "$build_dir/$part" ]]; then
        cp -a "$source_dir/$part" "$build_dir/$part"
    fi
done
cp "$here/Makefile.inc" "$build_dir/Makefile.inc"
cp "$here/cfgrec_regional.f" "$build_dir/mer2arl/cfgrec.f"
cp "$here/mer2arl_regional.f" "$build_dir/mer2arl/mer2arl.f"
rm -f "$build_dir/mer2arl/mer2arl"
export LD_LIBRARY_PATH="$here/.eccodes/lib:${LD_LIBRARY_PATH:-}"
make -C "$build_dir/metprog/library" -j1
make -C "$build_dir/api2arl" -j1 api2arl_v6
make -C "$build_dir/era52arl" -j1 era52arl
make -C "$build_dir/mer2arl" -j1 mer2arl
printf '\nBinaries:\n'
ls -lh "$build_dir/api2arl/api2arl_v6" "$build_dir/era52arl/era52arl" "$build_dir/mer2arl/mer2arl"
