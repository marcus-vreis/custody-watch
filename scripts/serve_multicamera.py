"""Shim: o código vive em `custody_watch.comandos.serve_multicamera` (vai no wheel)."""

from custody_watch.comandos.serve_multicamera import main

if __name__ == "__main__":
    raise SystemExit(main())
