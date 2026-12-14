"""Standalone (stdlib only) probe: prints {"python":..., "packages": {...}} as JSON.

Runs in ANY interpreter (main Colab python or the DF python 3.11 venv):
    <python> env_probe.py pkg1 pkg2 ...
"""
import json
import sys
from importlib import metadata


def probe(names):
    pk = {}
    for n in names:
        try:
            pk[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            pk[n] = None
    return {"python": sys.version.split()[0], "packages": pk}


if __name__ == "__main__":
    print(json.dumps(probe(sys.argv[1:])))
