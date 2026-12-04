"""Shim: o código vive em `custody_watch.comandos.serve` (vai no wheel)."""

from custody_watch.comandos.serve import main

if __name__ == "__main__":
    raise SystemExit(main())
