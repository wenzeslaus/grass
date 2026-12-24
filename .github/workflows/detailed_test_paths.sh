#!/usr/bin/env bash

# Print the paths to give to pytest in order to run the detailed tests which
# belong to changed files. File names are read from the standard input, one
# per line, relative to the top of the source tree.
#
# A file belongs to the tests directory next to it or in the closest
# directory above it. When there is none up to the second directory level
# (raster/r.sim), all tests under that directory are used, so a change in
# code shared by several tools (raster/r.sim/simlib) runs the tests of these
# tools. Files directly in a top-level directory give no path.

set -eu

while IFS= read -r file; do
    # Hidden top-level directories (.github) hold no tests.
    if [[ "${file}" == .* ]]; then
        continue
    fi
    dir="$(dirname "${file}")"
    while [[ "${dir}" == */* ]]; do
        if [ -d "${dir}" ]; then
            if [[ "${dir##*/}" == tests ]]; then
                echo "${dir}"
                break
            elif [ -d "${dir}/tests" ]; then
                echo "${dir}/tests"
                break
            elif [[ "${dir}" != */*/* ]]; then
                echo "${dir}"
                break
            fi
        fi
        dir="$(dirname "${dir}")"
    done
done | LC_ALL=C sort -u | awk '
    # Drop a path when a directory above it is already in the list.
    {
        keep = 1
        path = $0
        while (match(path, /\/[^\/]*$/)) {
            path = substr(path, 1, RSTART - 1)
            if (path in printed) {
                keep = 0
            }
        }
        if (keep) {
            printed[$0]
            print
        }
    }'
