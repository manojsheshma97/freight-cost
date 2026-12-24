#!/bin/sh
# Runs the project's Python. On a Mac, XGBoost needs the OpenMP library; scikit-learn
# already brings a copy, so this points to it instead of installing one system-wide.
cd "$(dirname "$0")" || exit 1
for folder in "$PWD"/.venv/lib/python3.*/site-packages/sklearn/.dylibs; do
  [ -d "$folder" ] && export DYLD_LIBRARY_PATH="$folder"
done
exec .venv/bin/python "$@"
