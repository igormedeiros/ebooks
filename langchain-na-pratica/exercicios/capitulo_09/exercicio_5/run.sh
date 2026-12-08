#!/bin/bash
pushd "$(dirname "$0")" > /dev/null
uv run main.py
popd > /dev/null
