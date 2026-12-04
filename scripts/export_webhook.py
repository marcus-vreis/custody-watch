"""Shim: o código vive em `custody_watch.comandos.export_webhook` (vai no wheel)."""

from custody_watch.comandos.export_webhook import main

if __name__ == "__main__":
    raise SystemExit(main())
