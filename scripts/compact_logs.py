#!/usr/bin/env python3
"""Losslessly compress dashboard trace bundles and repair replay manifests."""

from swarmlab.cli import compact_logs_main


if __name__ == "__main__":
    raise SystemExit(compact_logs_main())
