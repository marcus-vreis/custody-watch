"""Scripts que leem config: a inválida sai como mensagem e código 1, igual ao `serve`.

Cada script roda como processo, copiado para um repositório de mentira: ele acha
`config/` e `data/` pelo próprio caminho, e as anotações reais não vão para o git.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

INVALIDAS = {
    "fora-da-faixa": (
        '{"party": {"min_extent_m": 0.0}}',
        "party.min_extent_m = 0.0 está fora da faixa segura",
    ),
    "override-nao-texto": (
        '{"flags": {"tau_s": {"value": 1, "unsafe_override": 123}}}',
        "unsafe_override precisa ser texto",
    ),
    "json-quebrado": ("{", "line 1 column 2"),
    "inexistente": (None, "caviar.json"),
}


def _roda(raiz, script, *opcoes):
    destino = raiz / "scripts" / script
    destino.parent.mkdir()
    shutil.copy(SCRIPTS / script, destino)
    return subprocess.run(
        [sys.executable, str(destino), *map(str, opcoes)],
        capture_output=True,
        encoding="utf-8",
        env=os.environ | {"PYTHONIOENCODING": "utf-8"},
        cwd=raiz,
    )


@pytest.mark.parametrize(("conteudo", "trecho"), INVALIDAS.values(), ids=INVALIDAS)
@pytest.mark.parametrize("script", ["evaluate.py", "envelope.py"])
def test_config_invalida_sai_como_mensagem(tmp_path, script, conteudo, trecho):
    config = tmp_path / "config" / "caviar.json"
    config.parent.mkdir()
    if conteudo is not None:
        config.write_text(conteudo, encoding="utf-8")
    (tmp_path / "data" / "annotations" / "caviar").mkdir(parents=True)
    # `envelope.py` não tem `--config`: lê sempre a `config/caviar.json` do repositório.
    opcoes = {
        "evaluate.py": ["--config", config],
        "envelope.py": ["--data", tmp_path / "data"],
    }[script]

    resultado = _roda(tmp_path, script, *opcoes)

    assert resultado.returncode == 1, resultado.stderr
    assert trecho in resultado.stderr
    assert "Traceback" not in resultado.stderr
    assert resultado.stdout == ""


@pytest.mark.parametrize(
    ("conteudo", "trecho"),
    [
        ("[]", "esperado objeto JSON"),
        ('{"session": "x", "events": [{"kind": "bag_unattended"}]}', "events[0].t: campo"),
        ('{"events": []}', "campo 'session' obrigatório"),
        (None, "LeftBag.json"),
    ],
    ids=["raiz-lista", "sem-t", "sem-sessao", "inexistente"],
)
def test_anotacao_invalida_sai_como_mensagem(tmp_path, conteudo, trecho):
    """`evaluate.py` lia a anotação fora do `try` da config: saía como traceback."""
    anotacoes = tmp_path / "data" / "annotations" / "caviar"
    anotacoes.mkdir(parents=True)
    if conteudo is not None:
        (anotacoes / "LeftBag.json").write_text(conteudo, encoding="utf-8")

    resultado = _roda(tmp_path, "evaluate.py")

    assert resultado.returncode == 1, resultado.stderr
    assert "LeftBag.json" in resultado.stderr
    assert trecho in resultado.stderr
    assert "Traceback" not in resultado.stderr
    assert resultado.stdout == ""
