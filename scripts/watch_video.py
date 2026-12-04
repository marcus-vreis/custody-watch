"""Shim: o código vive em `custody_watch.comandos.watch_video` (vai no wheel)."""

from custody_watch.comandos.watch_video import main

if __name__ == "__main__":
    raise SystemExit(main())
