"""Os números da ablação citados no README e no EVALUATION_HISTORY saem do JSON.

O texto publicado cita `validation/cenarios-ablacao-2026-12-03.json`. Estes
testes recalculam cada número citado a partir do arquivo e exigem que ele
apareça no texto, e que a tabela do README tenha exatamente as linhas do
resultado: se o JSON ou o texto mudar sozinho, o teste falha.
"""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ARQUIVO = "validation/cenarios-ablacao-2026-12-03.json"
ANTERIOR = "validation/cenarios-ablacao-2026-12-02.json"
RUIDOS = ("sem_ruido", "leve", "moderado", "forte")
SECAO_INICIO = "#### Ablation by principle"
SECAO_FIM = "\n## Stack"
HISTORICO_INICIO = "## Ablation by principle: three findings"


def _carrega(nome: str) -> dict:
    return json.loads((ROOT / nome).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def dados() -> dict:
    return _carrega(ARQUIVO)


@pytest.fixture(scope="module")
def celulas(dados) -> dict:
    """(variante, balde, fps, ruído) -> linha de `agregados.ablacao`."""
    return {
        (x["variante"], x["principio"], x["fps"], x["ruido"]): x
        for x in dados["agregados"]["ablacao"]
    }


@pytest.fixture(scope="module")
def readme() -> str:
    texto = (ROOT / "README.md").read_text(encoding="utf-8")
    inicio = texto.index(SECAO_INICIO)
    return texto[inicio : texto.index(SECAO_FIM, inicio)]


@pytest.fixture(scope="module")
def historico() -> str:
    texto = (ROOT / "EVALUATION_HISTORY.md").read_text(encoding="utf-8")
    inicio = texto.index(HISTORICO_INICIO)
    proxima = texto.find("\n## ", inicio + 1)
    return texto[inicio:] if proxima == -1 else texto[inicio:proxima]


def queda(c: dict, sep: str = ",") -> str:
    """`+0.045 [+0.011, +0.080]`; sem intervalo, `+0.091 no CI (1 run)`."""
    if c["ic_inf"] is None:
        return f"{c['queda_media']:+.3f} no CI (1 run)"
    return f"{c['queda_media']:+.3f} [{c['ic_inf']:+.3f}{sep} {c['ic_sup']:+.3f}]"


def linha_tabela(c: dict, rotulo: str) -> str:
    return (
        f"| `{rotulo}` | {c['principio']} | {c['ruido']} | {c['taxa_sistema']:.3f} "
        f"| {c['taxa_variante']:.3f} | {queda(c)} |"
    )


VARIANTES_TABELA = (("sem_p1", "P1"), ("sem_p2", "P2"), ("sem_p3_no_raio", "P3"))


def test_a_tabela_do_readme_tem_exatamente_as_linhas_do_json(readme, celulas):
    esperadas = [
        linha_tabela(celulas[(v, balde, 10.0, ruido)], v)
        for v, proprio in VARIANTES_TABELA
        for balde in (proprio, "total")
        for ruido in RUIDOS
    ]
    no_texto = [ln for ln in readme.splitlines() if ln.startswith("| `sem_")]
    assert no_texto == esperadas
    assert len(no_texto) == 24


def test_a_tabela_nao_usa_mais_a_variante_antiga_como_sem_p3(readme):
    assert "| `sem_p3` |" not in readme


def test_o_readme_cita_o_arquivo_e_o_comando_de_2026_12_03(readme, dados):
    assert f"[`{ARQUIVO}`]({ARQUIVO})" in readme
    assert "cenarios-ablacao-2026-12-02" not in readme
    assert dados["commit"]["sha"][:7] in readme
    assert " ".join(dados["comando"][1:]) in readme
    assert f"schema {dados['schema_version']}" in readme
    assert dados["seeds"] == list(range(10))
    assert dados["fps"] == [3.0, 10.0, 25.0]
    assert len(dados["cenarios"]) == 11
    baldes = {}
    for c in dados["cenarios"]:
        baldes[c["invariant"]] = baldes.get(c["invariant"], 0) + 1
    assert (baldes["P1"], baldes["P2"], baldes["P3"]) == (3, 2, 2)
    assert "(3, 2 and 2 scenarios; small counts)" in readme


def test_a_celula_do_sistema_e_das_baselines_nao_mudou_desde_2026_12_02(dados):
    anterior = _carrega(ANTERIOR)["agregados"]

    def chaves(linhas):
        return {json.dumps(x, sort_keys=True) for x in linhas}

    atual = dados["agregados"]
    assert len(anterior["por_seed"]) == 432
    assert chaves(anterior["por_seed"]) <= chaves(atual["por_seed"])
    assert chaves(anterior["ablacao"]) <= chaves(atual["ablacao"])


def test_totais_sem_ruido_citados_no_readme(readme, celulas):
    p1, p2, p3 = (
        celulas[(v, "total", 10.0, "sem_ruido")]["taxa_variante"]
        for v in ("sem_p1", "sem_p2", "sem_p3_no_raio")
    )
    assert f"(total {p1:.3f}, {p2:.3f}, {p3:.3f} against 1.000;" in readme
    assert all(
        celulas[(v, "total", 10.0, "sem_ruido")]["taxa_sistema"] == 1.0
        for v in ("sem_p1", "sem_p2", "sem_p3_no_raio")
    )


def test_leve_exclui_zero_nas_tres_variantes(celulas):
    """Afirmado no README: sob `leve`, o IC da queda exclui zero (balde e total)."""
    for v, proprio in VARIANTES_TABELA:
        for balde in (proprio, "total"):
            assert celulas[(v, balde, 10.0, "leve")]["ic_inf"] > 0, (v, balde)


def test_moderado_so_sem_p1_nao_se_separa(readme, celulas):
    p1_balde = celulas[("sem_p1", "P1", 10.0, "moderado")]
    p1_total = celulas[("sem_p1", "total", 10.0, "moderado")]
    assert p1_balde["ic_inf"] < 0 < p1_balde["ic_sup"]
    assert p1_total["ic_inf"] < 0 < p1_total["ic_sup"]
    assert f"(drop {queda(p1_balde, ';')} in P1, {queda(p1_total, ';')} in total)" in readme
    for v, proprio in (("sem_p2", "P2"), ("sem_p3_no_raio", "P3")):
        for balde in (proprio, "total"):
            assert celulas[(v, balde, 10.0, "moderado")]["ic_inf"] > 0, (v, balde)


def test_forte_citado_no_readme(readme, celulas):
    # sem_p1: queda exatamente 0 em toda seed, nos três fps, balde P1 e total
    for fps in (3.0, 10.0, 25.0):
        for balde in ("P1", "total"):
            c = celulas[("sem_p1", balde, fps, "forte")]
            assert c["queda_por_seed"] == [0.0] * 10, (fps, balde)
    # sem_p2, balde P2: o IC contém zero a 25 fps e não contém a 3 e 10
    p2_25 = celulas[("sem_p2", "P2", 25.0, "forte")]
    assert p2_25["ic_inf"] < 0 < p2_25["ic_sup"]
    assert celulas[("sem_p2", "P2", 3.0, "forte")]["ic_inf"] > 0
    assert celulas[("sem_p2", "P2", 10.0, "forte")]["ic_inf"] > 0
    assert f"[{p2_25['ic_inf']:+.3f}; {p2_25['ic_sup']:+.3f}]" in readme
    # sem_p3_no_raio: 0 exato a 10 e 25 fps (P3 e total); a 3 fps o IC contém zero
    for fps in (10.0, 25.0):
        for balde in ("P3", "total"):
            assert celulas[("sem_p3_no_raio", balde, fps, "forte")]["queda_por_seed"] == [0.0] * 10
    total_3 = celulas[("sem_p3_no_raio", "total", 3.0, "forte")]
    p3_3 = celulas[("sem_p3_no_raio", "P3", 3.0, "forte")]
    for c in (total_3, p3_3):
        assert c["ic_inf"] < 0 < c["ic_sup"]
    assert f"total {queda(total_3, ';')}" in readme
    assert f"P3 bucket {queda(p3_3, ';')}" in readme


def test_a_variante_antiga_citada_no_readme(readme, celulas):
    antiga = celulas[("sem_p3", "total", 10.0, "forte")]
    nova = celulas[("sem_p3_no_raio", "total", 10.0, "forte")]
    frase = f"`sem_p3` total drop at 10 fps under `forte` is {queda(antiga, ';')}, against "
    assert frase + f"{queda(nova, ';')} for `sem_p3_no_raio`" in readme


def test_desempate_por_id_nao_muda_nenhuma_celula(celulas):
    """72 células = 6 baldes x 3 fps x 4 condições de ruído."""
    chaves = {k[1:] for k in celulas}
    assert len(chaves) == 72
    for v in ("sem_p3_menor_id", "sem_p3_maior_id"):
        assert all(
            celulas[(v, *k)]["queda_por_seed"] == celulas[("sem_p3", *k)]["queda_por_seed"]
            for k in chaves
        )
    diferem = [
        k
        for k in chaves
        if celulas[("sem_p3_no_raio", *k)]["queda_por_seed"]
        != celulas[("sem_p3", *k)]["queda_por_seed"]
    ]
    assert len(diferem) == 21
    assert all(k[2] != "sem_ruido" for k in diferem)


def test_historico_numeros_dos_achados(historico, celulas):
    # achado 2: o total sem ruído é igual nas quatro variantes, em cada fps
    for fps in (3.0, 10.0, 25.0):
        taxas = {
            celulas[(v, "total", fps, "sem_ruido")]["taxa_variante"]
            for v in ("sem_p3", "sem_p3_menor_id", "sem_p3_maior_id", "sem_p3_no_raio")
        }
        assert len(taxas) == 1
    total = celulas[("sem_p3", "total", 10.0, "sem_ruido")]
    assert f"{total['taxa_variante']:.3f} against 1.000" in historico
    assert "72 cells" in historico
    assert "21 of the 72" in historico
    # tabela a 10 fps: balde P3 e total, as duas regras de palpite
    for balde in ("P3", "total"):
        for ruido in RUIDOS:
            no_raio = celulas[("sem_p3_no_raio", balde, 10.0, ruido)]
            antiga = celulas[("sem_p3", balde, 10.0, ruido)]
            assert f"| {balde} | {ruido} | {queda(no_raio)} | {queda(antiga)} |" in historico
    # achado 3: no balde P3, sem_p2 tem queda +0.500 sem ruído e sob `leve`, nos três fps
    for fps in (3.0, 10.0, 25.0):
        for ruido in ("sem_ruido", "leve"):
            assert celulas[("sem_p2", "P3", fps, ruido)]["queda_media"] == pytest.approx(0.5)
    assert "+0.500" in historico
    assert "432 per-seed cells" in historico


def test_historico_cita_o_arquivo_e_o_commit(historico, dados):
    assert "hold 3, 2 and 2 scenarios" in historico
    assert "11 scenarios" in historico
    assert f"`{ARQUIVO}`" in historico
    assert dados["commit"]["sha"][:7] in historico


def test_o_readme_aponta_para_o_historico(readme):
    assert "(EVALUATION_HISTORY.md#ablation-by-principle-three-findings)" in readme
