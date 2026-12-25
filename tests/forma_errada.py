"""Trocas de forma num JSON válido: cada nó vira outro tipo ou some."""

import copy

AUSENTE = object()
TROCAS = [[], {}, 1, 1.5, -1, "x", None, True, 10**400, float("inf"), [1], {"a": 1}, AUSENTE]


def rotulo(valor):
    """Nome curto e estável da troca, para id de teste e relatório."""
    return "ausente" if valor is AUSENTE else repr(valor)[:20]


def _caminhos(no, base=()):
    yield base
    if isinstance(no, dict):
        filhos = no.items()
    elif isinstance(no, list):
        filhos = enumerate(no[:2])
    else:
        return
    for chave, valor in filhos:
        yield from _caminhos(valor, (*base, chave))


def troca(documento, caminho, valor):
    """Cópia do documento com `valor` em `caminho`; `AUSENTE` remove a chave."""
    if not caminho:
        return copy.deepcopy(valor)
    novo = copy.deepcopy(documento)
    no = novo
    for chave in caminho[:-1]:
        no = no[chave]
    if valor is AUSENTE:
        del no[caminho[-1]]
    else:
        no[caminho[-1]] = copy.deepcopy(valor)
    return novo


def vazamentos(documento, carrega, recusa=ValueError):
    """Trocas em que `carrega` deixou sair exceção que não é a recusa esperada."""
    carrega(documento)
    achados = []
    for caminho in _caminhos(documento):
        for valor in TROCAS:
            if valor is AUSENTE and not caminho:
                continue
            try:
                carrega(troca(documento, caminho, valor))
            except recusa:
                pass
            except Exception as erro:
                achados.append((caminho, rotulo(valor), type(erro).__name__))
    return achados
