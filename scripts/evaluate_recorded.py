"""Shim: o código vive em `custody_watch.comandos.evaluate_recorded` (vai no wheel)."""

from custody_watch.comandos.evaluate_recorded import main

if __name__ == "__main__":
    raise SystemExit(main())
