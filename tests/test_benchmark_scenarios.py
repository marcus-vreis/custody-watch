"""Script do benchmark sintético: proveniência, recusa de sobrescrita, determinismo."""

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_scenarios.py"
# Um cenário que a main acerta e um que ela erra: resultado ruim não muda o
# código de saída.
SUBCONJUNTO = ["--fps", "3", "--scenarios", "stranger_takes", "owner_pulls_neighbour_closer"]


def roda(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )


def test_json_traz_proveniencia_alcance_e_resultados(tmp_path):
    saida = tmp_path / "res" / "cenarios.json"

    execucao = roda("--output", str(saida), *SUBCONJUNTO)

    assert execucao.returncode == 0, execucao.stderr
    doc = json.loads(saida.read_text(encoding="utf-8"))
    assert doc["schema_version"] == 4
    assert doc["ablacao"] is False
    assert doc["pontuacao"]["ablacao"] is None
    assert doc["modo"] == "sintetico: posições geradas, sem detector"
    assert "não demonstra detector" in doc["alcance"]
    assert len(doc["commit"]["sha"]) == 40
    assert isinstance(doc["commit"]["sujo"], bool)
    assert len(doc["config_sha256"]) == 64
    assert doc["fontes_sha256"]
    assert all(doc["fontes_sha256"].values())
    assert doc["fps"] == [3.0]
    assert doc["seeds"] == []
    assert doc["ruido"] is None
    assert doc["execucoes"] == {"cenarios": 2, "por_sistema": 2, "total": 6}
    assert [c["name"] for c in doc["cenarios"]] == [
        "stranger_takes",
        "owner_pulls_neighbour_closer",
    ]
    furto = doc["cenarios"][0]
    assert furto["premissas_validas"] is True
    assert furto["execucoes"][0]["sistema"]["veredito"] == "correto"
    assert set(doc["agregados"]["limpo"]) == {"P3", "base", "total"}
    # as duas baselines pontuam o mesmo fluxo, só com as categorias que emitem
    execucao_limpa = furto["execucoes"][0]
    assert {"sistema", "baseline", "baseline_dist_media"} <= set(execucao_limpa)
    assert doc["pontuacao"]["baseline_dist_media"] == doc["pontuacao"]["baseline"]
    assert set(doc["pontuacao"]["baselines"]) == {"baseline", "baseline_dist_media"}
    assert "baseline_dist_media" in doc["agregados"]["limpo"]["total"]
    assert doc["fontes_sha256"]["src/custody_watch/scenario_baseline_mean.py"]
    # Repositório público: nada do caminho local do interpretador.
    assert doc["comando"][0] == "python"
    assert sys.executable not in saida.read_text(encoding="utf-8")
    assert "MODO: sintetico" in execucao.stdout
    assert "não demonstra detector" in execucao.stdout


def test_recusa_sobrescrever_resultado_existente(tmp_path):
    saida = tmp_path / "cenarios.json"
    saida.write_text("anterior", encoding="utf-8")

    execucao = roda("--output", str(saida), *SUBCONJUNTO)

    assert execucao.returncode != 0
    assert "já existe" in execucao.stderr
    assert saida.read_text(encoding="utf-8") == "anterior"


def test_execucao_sem_ruido_e_deterministica(tmp_path):
    primeira, segunda = tmp_path / "a.json", tmp_path / "b.json"

    for saida in (primeira, segunda):
        assert roda("--output", str(saida), *SUBCONJUNTO).returncode == 0

    a = json.loads(primeira.read_text(encoding="utf-8"))
    b = json.loads(segunda.read_text(encoding="utf-8"))
    assert a["cenarios"] == b["cenarios"]
    assert a["agregados"] == b["agregados"]


def test_ruido_usa_as_seeds_pedidas(tmp_path):
    saida = tmp_path / "ruido.json"

    execucao = roda(
        "--output",
        str(saida),
        "--fps",
        "3",
        "--scenarios",
        "stranger_takes",
        "--noise",
        "--seeds",
        "7",
    )

    assert execucao.returncode == 0, execucao.stderr
    doc = json.loads(saida.read_text(encoding="utf-8"))
    assert doc["seeds"] == [7]
    assert list(doc["ruido"]["niveis"]) == ["leve"]
    assert doc["ruido"]["niveis"]["leve"]["pessoa"]["id_switch_rate"] == 0.0
    assert [r["seed"] for r in doc["cenarios"][0]["execucoes"]] == [None, 7]
    assert doc["execucoes"]["por_sistema"] == 2
    assert doc["agregados"]["ruido"]["leve"]["total"]["sistema"]["execucoes"] == 1


RUIDO_SEEDS = [
    "--fps",
    "3",
    "10",
    "--scenarios",
    "stranger_takes",
    "owner_pulls_neighbour_closer",
    "--noise",
    "--seeds",
    "4",
    "5",
    "--noise-levels",
    "leve",
    "forte",
]


def test_agregado_por_seed_registra_metodo_e_celulas(tmp_path):
    saida = tmp_path / "seeds.json"

    execucao = roda("--output", str(saida), *RUIDO_SEEDS)

    assert execucao.returncode == 0, execucao.stderr
    doc = json.loads(saida.read_text(encoding="utf-8"))
    assert doc["nota_alcance"] == (
        "posições sintéticas; não demonstra detector nem associação calculada"
    )
    assert doc["seeds"] == [4, 5]
    assert list(doc["ruido"]["niveis"]) == ["leve", "forte"]
    assert "t de Student" in doc["intervalo_confianca"]["metodo"]
    assert doc["intervalo_confianca"]["limites"]
    # 2 cenários × 2 fps × (1 sem ruído + 2 níveis × 2 seeds)
    assert doc["execucoes"] == {"cenarios": 2, "por_sistema": 20, "total": 60}

    linhas = doc["agregados"]["por_seed"]
    # 3 variantes × 3 princípios (base, P3, total) × 2 fps × 3 condições
    assert len(linhas) == 54
    chaves = {(r["variante"], r["principio"], r["fps"], r["ruido"]) for r in linhas}
    assert len(chaves) == 54
    assert {r["variante"] for r in linhas} == {"sistema", "baseline", "baseline_dist_media"}
    for r in linhas:
        if r["ruido"] == "sem_ruido":
            assert r["seeds"] == [None]
            assert r["ic_inf"] is None
            assert r["ic_sup"] is None
        else:
            assert r["seeds"] == [4, 5]
            assert 0.0 <= r["ic_inf"] <= r["media"] <= r["ic_sup"] <= 1.0
    total = [r for r in linhas if r["principio"] == "total"]
    assert all(r["execucoes_por_seed"] == [2] * len(r["seeds"]) for r in total)


def test_mesma_seed_da_mesmo_agregado(tmp_path):
    primeira, segunda = tmp_path / "a.json", tmp_path / "b.json"

    for saida in (primeira, segunda):
        assert roda("--output", str(saida), *RUIDO_SEEDS).returncode == 0

    a = json.loads(primeira.read_text(encoding="utf-8"))
    b = json.loads(segunda.read_text(encoding="utf-8"))
    assert a["cenarios"] == b["cenarios"]
    assert a["agregados"] == b["agregados"]


def test_nivel_de_ruido_desconhecido_e_recusado(tmp_path):
    saida = tmp_path / "x.json"

    execucao = roda("--output", str(saida), "--noise", "--noise-levels", "extremo")

    assert execucao.returncode != 0
    assert not saida.exists()


def test_cenario_desconhecido_e_recusado(tmp_path):
    saida = tmp_path / "x.json"

    execucao = roda("--output", str(saida), "--scenarios", "nao_existe")

    assert execucao.returncode != 0
    assert not saida.exists()


def test_sem_execucoes_omite_o_detalhe_e_mantem_agregados(tmp_path):
    completo, resumo = tmp_path / "c.json", tmp_path / "r.json"

    assert roda("--output", str(completo), *RUIDO_SEEDS).returncode == 0
    assert roda("--output", str(resumo), *RUIDO_SEEDS, "--sem-execucoes").returncode == 0

    a = json.loads(completo.read_text(encoding="utf-8"))
    b = json.loads(resumo.read_text(encoding="utf-8"))
    assert a["execucoes_individuais"] is True
    assert b["execucoes_individuais"] is False
    assert all("execucoes" in c for c in a["cenarios"])
    assert not any("execucoes" in c for c in b["cenarios"])
    assert a["agregados"] == b["agregados"]
    assert b["execucoes"] == a["execucoes"]


def test_ablacao_pontua_variantes_sobre_as_mesmas_seeds_e_agrega_a_queda(tmp_path):
    base, abl = tmp_path / "base.json", tmp_path / "abl.json"

    assert roda("--output", str(base), *RUIDO_SEEDS).returncode == 0
    execucao = roda("--output", str(abl), *RUIDO_SEEDS, "--ablacao")
    assert execucao.returncode == 0, execucao.stderr

    a = json.loads(base.read_text(encoding="utf-8"))
    b = json.loads(abl.read_text(encoding="utf-8"))
    assert b["ablacao"] is True
    variantes = b["pontuacao"]["ablacao"]["variantes"]
    palpites_p3 = {"sem_p3", "sem_p3_menor_id", "sem_p3_maior_id", "sem_p3_no_raio"}
    assert set(variantes) == {"sem_p1", "sem_p2"} | palpites_p3
    assert {variantes[v]["principio"] for v in palpites_p3} == {"P3"}
    assert b["execucoes"]["por_sistema"] == a["execucoes"]["por_sistema"]
    # sistema + 6 variantes + 2 baselines
    assert b["execucoes"]["total"] == 9 * b["execucoes"]["por_sistema"]
    run = b["cenarios"][0]["execucoes"][0]
    assert {"sistema", "sem_p1", "sem_p2", "baseline", "baseline_dist_media"} | palpites_p3 <= set(
        run
    )

    # Pontuar as variantes não muda o sistema nem as baselines: mesmas execuções, mesmo resultado.
    for who in ("sistema", "baseline", "baseline_dist_media"):
        assert [r[who] for c in a["cenarios"] for r in c["execucoes"]] == [
            r[who] for c in b["cenarios"] for r in c["execucoes"]
        ]
    rows = {
        (r["variante"], r["principio"], r["fps"], r["ruido"]): r for r in b["agregados"]["ablacao"]
    }
    por_seed = {
        (r["variante"], r["principio"], r["fps"], r["ruido"]): r for r in b["agregados"]["por_seed"]
    }
    ruidosa = rows[("sem_p3", "total", 3.0, "forte")]
    assert ruidosa["n_seeds"] == 2 and ruidosa["seeds"] == [4, 5]
    sistema = por_seed[("sistema", "total", 3.0, "forte")]["taxa_por_seed"]
    sem_p3 = por_seed[("sem_p3", "total", 3.0, "forte")]["taxa_por_seed"]
    assert ruidosa["queda_por_seed"] == [x - y for x, y in zip(sistema, sem_p3, strict=True)]
    limpa = rows[("sem_p3", "total", 3.0, "sem_ruido")]
    assert limpa["n_seeds"] == 1 and limpa["ic_inf"] is None
    assert "ablação" in execucao.stdout


def _secoes(stdout: str) -> list[str]:
    """A primeira linha de cada bloco do resumo de terminal (blocos separados por linha vazia)."""
    linhas = stdout.splitlines()
    return [linhas[0]] + [linhas[i + 1] for i, linha in enumerate(linhas[:-1]) if linha == ""]


def test_resumo_sem_ruido_tem_so_tabela_limpo_e_rodape(tmp_path):
    saida = tmp_path / "limpo.json"

    execucao = roda("--output", str(saida), "--fps", "3", "--scenarios", "stranger_takes")

    assert execucao.returncode == 0, execucao.stderr
    secoes = _secoes(execucao.stdout)
    assert secoes[0].startswith("MODO: sintetico")
    assert secoes[1].startswith("cenário")
    assert secoes[2:] == [
        "corretas por invariante (limpo):",
        f"1 execuções por sistema; JSON em {saida}",
    ]


def test_resumo_com_ruido_e_ablacao_segue_a_ordem_dos_blocos(tmp_path):
    saida = tmp_path / "abl.json"

    execucao = roda(
        "--output",
        str(saida),
        "--fps",
        "3",
        "--scenarios",
        "stranger_takes",
        "--noise",
        "--seeds",
        "7",
        "--noise-levels",
        "leve",
        "forte",
        "--ablacao",
    )

    assert execucao.returncode == 0, execucao.stderr
    secoes = _secoes(execucao.stdout)
    assert secoes[0].startswith("MODO: sintetico")
    assert secoes[2:5] == [
        "corretas por invariante (limpo):",
        "corretas por invariante (ruído leve, seeds [7]):",
        "corretas por invariante (ruído forte, seeds [7]):",
    ]
    assert secoes[5].startswith("taxa média de acerto sobre seeds, IC: ")
    assert secoes[6].startswith("ablação: queda = sistema - variante")
    assert secoes[7:] == [f"3 execuções por sistema; JSON em {saida}"]


def test_ablacao_sem_ruido_e_recusada(tmp_path):
    execucao = roda("--output", str(tmp_path / "x.json"), *SUBCONJUNTO, "--ablacao")

    assert execucao.returncode != 0
    assert "--noise" in execucao.stderr
    assert not (tmp_path / "x.json").exists()
