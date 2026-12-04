"""Porta de entrada única: despacha para ``custody_watch.comandos``.

Não importa cv2/ultralytics/torch: ``--help`` precisa ser instantâneo. Cada
módulo de comando só é importado quando o subcomando é chamado, com o
``sys.argv`` dele, então a ajuda de cada subcomando é a do próprio comando.
"""

import sys
from importlib import import_module, metadata
from pathlib import Path

_PACOTE = Path(__file__).resolve().parent
# Dentro do wheel o hatch copia o fixture para ``demo/``; no checkout ele fica em tests/.
_DEMO_NO_PACOTE = _PACOTE / "demo" / "two-cameras" / "registry.json"
_DEMO_NO_CHECKOUT = (
    _PACOTE.parents[1] / "tests" / "fixtures" / "multicamera" / "two-cameras" / "registry.json"
)
DEMO_REGISTRY = _DEMO_NO_PACOTE if _DEMO_NO_PACOTE.is_file() else _DEMO_NO_CHECKOUT

# nome -> (módulo com main(), descrição)
SUBCOMANDOS: dict[str, tuple[str, str]] = {
    "watch": (
        "custody_watch.comandos.watch_video",
        "analisa um vídeo e mostra a custódia de bagagem",
    ),
    "serve": ("custody_watch.comandos.serve", "painel web para uma fonte de vídeo"),
    "replay": (
        "custody_watch.comandos.replay_multicamera",
        "reproduz o cadastro multicâmera offline e exporta resumo",
    ),
    "lab": (
        "custody_watch.comandos.serve_multicamera",
        "laboratório multicâmera visual (recebe o cadastro)",
    ),
    "evaluate": (
        "custody_watch.comandos.evaluate_recorded",
        "avalia predições gravadas contra o gabarito",
    ),
    "demo": (
        "custody_watch.comandos.serve_multicamera",
        "laboratório multicâmera com o fixture sintético, sem GPU",
    ),
    "webhook": (
        "custody_watch.comandos.export_webhook",
        "entrega eventos do journal a um webhook (processo à parte)",
    ),
    "purge": (
        "custody_watch.journal_retention",
        "aplica política explícita de retenção ao journal",
    ),
}


def _versao() -> str:
    try:
        return metadata.version("custody-watch")
    except metadata.PackageNotFoundError:
        return "desconhecida (pacote não instalado)"


def _ajuda() -> str:
    linhas = ["uso: custody-watch <subcomando> [argumentos do script]", "", "subcomandos:"]
    linhas += [f"  {nome:<9} {desc}" for nome, (_, desc) in SUBCOMANDOS.items()]
    linhas += ["", "Use 'custody-watch <subcomando> --help' para a ajuda do script."]
    return "\n".join(linhas)


def _erro(mensagem: str) -> int:
    print(f"custody-watch: {mensagem}", file=sys.stderr)
    return 2


def _codigo_de_saida(exc: SystemExit) -> int:
    if exc.code is None:
        return 0
    if isinstance(exc.code, int):
        return exc.code
    print(exc.code, file=sys.stderr)
    return 1


def _executa(nome: str, modulo: str, argumentos: list[str]) -> int:
    comando = import_module(modulo)
    anterior = sys.argv
    sys.argv = [f"custody-watch {nome}", *argumentos]
    try:
        return comando.main()
    except SystemExit as exc:
        return _codigo_de_saida(exc)
    finally:
        sys.argv = anterior


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(_ajuda())
        return 0
    if args[0] == "--version":
        print(f"custody-watch {_versao()}")
        return 0
    nome, resto = args[0], args[1:]
    if nome not in SUBCOMANDOS:
        return _erro(f"subcomando desconhecido: {nome!r}\n\n{_ajuda()}")
    if nome == "demo":
        if not DEMO_REGISTRY.is_file():
            return _erro(f"demo indisponível: fixture ausente em {DEMO_REGISTRY}")
        resto = [str(DEMO_REGISTRY), *resto]
    return _executa(nome, SUBCOMANDOS[nome][0], resto)
