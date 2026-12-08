#!/bin/bash
# A bounded native Metal test on the external project drive.
set -euo pipefail
cd "$(dirname "$0")"
exec /usr/bin/python3 -B tools/test_metal_session.py "$@"
