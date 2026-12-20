#!/usr/bin/env bash
# Keep the CLI and Makefile pipelines identical, including the timing environment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
exec make all
