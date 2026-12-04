"""Abre o laboratório de replay com mosaico e planta.

Escuta só em 127.0.0.1 por padrão. `--host` com outro endereço (p.ex. 0.0.0.0 dentro
de um container, para o `docker run -p` alcançá-lo) exige a variável de ambiente
CUSTODY_WATCH_TOKEN, a mesma do `serve`: sem ela o comando recusa. O laboratório não
tem TLS; com token, ele trafega em claro fora da máquina (ver SECURITY.md).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from custody_watch.acesso import TOKEN_ENV, token_do_ambiente
from custody_watch.camera_registry import load_camera_registry
from custody_watch.multicamera_media import FrameImages
from custody_watch.multicamera_server import ReplayServer
from custody_watch.multicamera_view import ReplayView
from custody_watch.servidor import HOST_PADRAO, nome_permitido


def _argumentos(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path, help="cadastro versionado do laboratório")
    parser.add_argument("--port", type=int, default=8766, help="porta (default: 8766)")
    parser.add_argument(
        "--host",
        default=HOST_PADRAO,
        help=f"endereço de escuta (default: {HOST_PADRAO}). Qualquer outro, p.ex. 0.0.0.0 num "
        f"container, exige a variável de ambiente {TOKEN_ENV}",
    )
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        type=nome_permitido,
        metavar="NOME",
        help="nome extra aceito no cabeçalho Host (repetível), p.ex. um nome atrás de túnel "
        "ou proxy local; só nome, sem porta",
    )
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("port: esperado número entre 0 e 65535")
    return args


def main() -> int:
    args = _argumentos()
    try:
        registry = load_camera_registry(args.registry)
        view, images = ReplayView(registry), FrameImages(registry)
        with ReplayServer(
            view,
            images,
            port=args.port,
            allowed_hosts=args.allowed_host,
            host=args.host,
            token=token_do_ambiente(os.environ),
        ) as server:
            endereco = f"[{args.host}]" if ":" in args.host else args.host
            print(
                f"Laboratório: http://{endereco}:{server.server_port} · Ctrl+C encerra", flush=True
            )
            if server.requires_token:
                print(f"acesso  : exige o token de {TOKEN_ENV}; /healthz fica livre", flush=True)
            server.serve_forever()
        return 0
    except KeyboardInterrupt:
        return 0
    except (ValueError, OSError, TypeError, KeyError) as error:
        print(f"Laboratório recusado: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
