"""O script que mede o custo da instrumentação: proveniência sem caminho local."""

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "custo_perfil.py"


def roda(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )


def test_grava_resultado_com_proveniencia_e_sem_caminho_local(tmp_path):
    saida = tmp_path / "custo.json"
    execucao = roda("--quadros", "20", "--rodadas", "2", "--output", str(saida))
    assert execucao.returncode == 0, execucao.stderr

    doc = json.loads(saida.read_text(encoding="utf-8"))
    assert doc["schema_version"] == 1 and doc["modo"] == "sintetico_cpu"
    assert "Não mede detector" in doc["alcance"]
    assert len(doc["commit"]["sha"]) == 40
    assert doc["parametros"]["quadros_por_rodada"] == 20 and doc["parametros"]["rodadas"] == 2
    resultados = doc["resultados"]
    assert set(resultados) >= {"laco_sem_perfil", "laco_com_perfil", "acrescimo_por_quadro"}
    assert resultados["so_instrumentacao_por_quadro_us"] > 0
    # Repositório público: nem o interpretador nem o diretório do autor.
    assert doc["comando"][0] == "python" and doc["comando"][-1] == "<fora-do-repo>"
    bruto = saida.read_text(encoding="utf-8")
    assert sys.executable not in bruto and str(tmp_path) not in bruto


def test_recusa_sobrescrever_e_parametros_invalidos(tmp_path):
    saida = tmp_path / "custo.json"
    saida.write_text("{}", encoding="utf-8")
    assert roda("--output", str(saida)).returncode == 2
    assert saida.read_text(encoding="utf-8") == "{}"
    assert roda("--quadros", "0", "--output", str(tmp_path / "x.json")).returncode == 2
