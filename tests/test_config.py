import json
import math
from dataclasses import FrozenInstanceError, fields

import pytest

from custody_watch import alerts, bag_registry, custody, flags, party
from custody_watch.config import (
    SAFE_BOUNDS,
    Config,
    FlagConfig,
    UnsafeValueError,
    load_config,
)


def test_defaults_batem_com_as_constantes_dos_modulos():
    """Trava a igualdade entre config e constantes.

    Sem este teste os dois lugares divergem em silêncio, e o sistema passa a
    se comportar diferente conforme quem chamou passou config ou não.
    """
    default = Config()

    assert default.party.proximity_m == party.PROXIMITY_M
    assert default.party.late_join_extent_m == party.LATE_JOIN_EXTENT_M
    assert default.party.min_extent_m == party.MIN_EXTENT_M
    assert default.party.min_overlap_samples == party.MIN_OVERLAP_SAMPLES
    assert default.party.min_overlap_s == party.MIN_OVERLAP_S
    assert default.party.max_gap_s == party.MAX_GAP_S
    assert default.party.time_tolerance_s == party.TIME_TOLERANCE_S

    assert default.custody.unattended_distance_m == custody.UNATTENDED_DISTANCE_M
    assert default.custody.unattended_time_s == custody.UNATTENDED_TIME_S

    assert default.registry.moved_threshold_m == bag_registry.MOVED_THRESHOLD_M
    assert default.registry.ambiguity_radius_m == bag_registry.AMBIGUITY_RADIUS_M

    assert default.flags.tau_s == flags.TAU_S
    assert default.alerts.clip_margin_s == alerts.CLIP_MARGIN_S


def test_todo_limiar_perigoso_tem_faixa_declarada():
    """Um limiar sem faixa é um limiar que ninguém pensou em proteger."""
    protegidos = {
        "party.late_join_extent_m",
        "party.min_extent_m",
        "party.proximity_m",
        "party.time_tolerance_s",
        "party.min_overlap_s",
        "party.max_gap_s",
        "custody.unattended_distance_m",
        "custody.unattended_time_s",
        "registry.moved_threshold_m",
        "flags.tau_s",
    }
    assert protegidos <= set(SAFE_BOUNDS)


def test_toda_faixa_tem_razao_escrita():
    for chave, bounds in SAFE_BOUNDS.items():
        assert bounds.reason.strip(), f"{chave} tem faixa sem razão declarada"
        assert bounds.minimum < bounds.maximum


def test_defaults_ficam_dentro_das_proprias_faixas():
    """Se um default viola a própria faixa, um dos dois está errado."""
    default = Config()
    for chave, bounds in SAFE_BOUNDS.items():
        secao, campo = chave.split(".")
        valor = getattr(getattr(default, secao), campo)
        assert bounds.minimum <= valor <= bounds.maximum, f"default de {chave} fora da faixa"


def test_carrega_json_parcial_e_mescla_com_defaults(tmp_path):
    caminho = tmp_path / "c.json"
    caminho.write_text(json.dumps({"custody": {"unattended_time_s": 30.0}}), encoding="utf-8")

    config = load_config(caminho)

    assert config.custody.unattended_time_s == 30.0
    assert config.custody.unattended_distance_m == Config().custody.unattended_distance_m
    assert config.party.late_join_extent_m == Config().party.late_join_extent_m


def test_valor_fora_da_faixa_e_rejeitado(tmp_path):
    caminho = tmp_path / "c.json"
    caminho.write_text(json.dumps({"party": {"late_join_extent_m": 0.5}}), encoding="utf-8")

    with pytest.raises(UnsafeValueError) as erro:
        load_config(caminho)

    assert "late_join_extent_m" in str(erro.value)
    assert "0.5" in str(erro.value)


def test_mensagem_de_erro_cita_o_ataque_que_o_limite_previne(tmp_path):
    """Erro de config é documentação. 'Fora da faixa' não ensina nada."""
    caminho = tmp_path / "c.json"
    caminho.write_text(json.dumps({"party": {"min_extent_m": 0.0}}), encoding="utf-8")

    with pytest.raises(UnsafeValueError) as erro:
        load_config(caminho)

    assert SAFE_BOUNDS["party.min_extent_m"].reason in str(erro.value)


def test_override_explicito_e_aceito(tmp_path):
    caminho = tmp_path / "c.json"
    caminho.write_text(
        json.dumps(
            {
                "party": {
                    "late_join_extent_m": {
                        "value": 2.0,
                        "unsafe_override": "portão 12 tem campo de só 4m, medido em 2026-09-01",
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    config = load_config(caminho)

    assert config.party.late_join_extent_m == 2.0


def test_override_sem_justificativa_e_rejeitado(tmp_path):
    caminho = tmp_path / "c.json"
    caminho.write_text(
        json.dumps({"party": {"late_join_extent_m": {"value": 2.0, "unsafe_override": "  "}}}),
        encoding="utf-8",
    )

    with pytest.raises(UnsafeValueError, match="justificativa"):
        load_config(caminho)


def test_override_exige_justificativa_com_substancia(tmp_path):
    """'ok' não é justificativa. O campo existe para deixar rastro."""
    caminho = tmp_path / "c.json"
    caminho.write_text(
        json.dumps({"party": {"late_join_extent_m": {"value": 2.0, "unsafe_override": "ok"}}}),
        encoding="utf-8",
    )

    with pytest.raises(UnsafeValueError, match="justificativa"):
        load_config(caminho)


@pytest.mark.parametrize("valor", [1, 900], ids=["fora-da-faixa", "na-faixa"])
@pytest.mark.parametrize(
    "override", [123, 1.5, True, False, ["ensaio de bancada autorizado"], {"motivo": "ensaio"}]
)
def test_override_que_nao_e_texto_e_recusado(tmp_path, override, valor):
    """`true` ou um número não dizem quem afrouxou o limite nem por quê.

    Fora da faixa, isto chegava a `override.strip()` e saía como
    `AttributeError`, que `watch` e `serve` não tratam.
    """
    caminho = tmp_path / "c.json"
    caminho.write_text(
        json.dumps({"flags": {"tau_s": {"value": valor, "unsafe_override": override}}}),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError, match=r"flags\.tau_s: unsafe_override precisa ser texto com a justificativa"
    ):
        load_config(caminho)


def test_override_dentro_da_faixa_nao_precisa_de_justificativa(tmp_path):
    caminho = tmp_path / "c.json"
    caminho.write_text(json.dumps({"party": {"late_join_extent_m": 6.0}}), encoding="utf-8")

    assert load_config(caminho).party.late_join_extent_m == 6.0


@pytest.mark.parametrize("tau_s", [0, 0.0, -1.0, math.nan, math.inf, -math.inf])
def test_tau_s_sem_sentido_e_recusado_mesmo_com_override(tmp_path, tau_s):
    """Override assume risco, não divisão por zero.

    `tau_s` divide a idade da flag e multiplica o prazo da fila: zero derrubava
    o score com `ZeroDivisionError`, e negativo dava prazo negativo.
    """
    caminho = tmp_path / "c.json"
    caminho.write_text(
        json.dumps(
            {
                "flags": {
                    "tau_s": {
                        "value": tau_s,
                        "unsafe_override": "ensaio de bancada com decaimento extremo",
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"flags\.tau_s deve ser positivo e finito"):
        load_config(caminho)


@pytest.mark.parametrize("tau_s", [0.0, -1.0, math.nan, math.inf])
def test_tau_s_sem_sentido_e_recusado_sem_passar_pelo_json(tau_s):
    """Quem monta a config em código não passa por `load_config`."""
    with pytest.raises(ValueError, match=r"flags\.tau_s deve ser positivo e finito"):
        FlagConfig(tau_s=tau_s)


@pytest.mark.parametrize("tau_s", [5.0, 86400.0])
def test_tau_s_fora_da_faixa_mas_positivo_segue_aceito_com_override(tmp_path, tau_s):
    caminho = tmp_path / "c.json"
    caminho.write_text(
        json.dumps(
            {
                "flags": {
                    "tau_s": {
                        "value": tau_s,
                        "unsafe_override": "ensaio de bancada com decaimento extremo",
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    assert load_config(caminho).flags.tau_s == tau_s


PESOS = ["weight_n1", "weight_n2", "weight_n3"]


@pytest.mark.parametrize("com_override", [False, True])
@pytest.mark.parametrize("peso", [-5, -0.001, math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("campo", PESOS)
def test_peso_sem_sentido_e_recusado_na_carga(tmp_path, campo, peso, com_override):
    """O score é soma de pesos, e a fila ordena por ele.

    Peso negativo faz a flag mais grave empurrar a pessoa para o fim da fila, e
    NaN não se compara: a ordem passa a depender da ordem de chegada.
    """
    valor = (
        {"value": peso, "unsafe_override": "ensaio de bancada com peso extremo"}
        if com_override
        else peso
    )
    caminho = tmp_path / "c.json"
    caminho.write_text(json.dumps({"flags": {campo: valor}}), encoding="utf-8")

    with pytest.raises(ValueError, match=rf"flags\.{campo} deve ser não negativo e finito"):
        load_config(caminho)


@pytest.mark.parametrize("peso", [-1.0, math.nan, math.inf])
@pytest.mark.parametrize("campo", PESOS)
def test_peso_sem_sentido_e_recusado_sem_passar_pelo_json(campo, peso):
    with pytest.raises(ValueError, match=rf"flags\.{campo} deve ser não negativo e finito"):
        FlagConfig(**{campo: peso})


@pytest.mark.parametrize("campo", PESOS)
def test_peso_zero_segue_aceito(tmp_path, campo):
    """Zero tira o nível do score sem inverter a ordem da fila."""
    caminho = tmp_path / "c.json"
    caminho.write_text(json.dumps({"flags": {campo: 0}}), encoding="utf-8")

    assert getattr(load_config(caminho).flags, campo) == 0


TODO_CAMPO = [
    f"{secao.name}.{campo.name}"
    for secao in fields(Config)
    for campo in fields(getattr(Config(), secao.name))
]


@pytest.mark.parametrize("com_override", [False, True])
@pytest.mark.parametrize(
    "valor", [math.nan, math.inf, -math.inf, 10**400, -(10**400)], ids=lambda v: str(v)[:4]
)
@pytest.mark.parametrize("chave", TODO_CAMPO)
def test_valor_nao_finito_e_recusado_em_todo_campo(tmp_path, chave, valor, com_override):
    """Override assume o risco de um valor; NaN e infinito não são valor.

    Limiar NaN faz toda comparação dar falso, e a regra some sem erro. O inteiro
    que não cabe em float passava pela faixa e derrubava a conta mais adiante.
    A mensagem não pode sugerir um override que também seria recusado.
    """
    secao, campo = chave.split(".")
    bruto = (
        {"value": valor, "unsafe_override": "ensaio de bancada com valor extremo"}
        if com_override
        else valor
    )
    caminho = tmp_path / "c.json"
    caminho.write_text(json.dumps({secao: {campo: bruto}}), encoding="utf-8")

    with pytest.raises(ValueError, match=rf"{chave} deve ser .*finito") as erro:
        load_config(caminho)

    assert "unsafe_override não libera" in str(erro.value)
    assert len(str(erro.value).removeprefix(f"{caminho}: ")) < 200


@pytest.mark.parametrize("campo", ["tau_s", *PESOS])
def test_inteiro_que_nao_cabe_em_float_e_recusado_sem_passar_pelo_json(campo):
    with pytest.raises(ValueError, match=rf"flags\.{campo} deve ser .*finito"):
        FlagConfig(**{campo: 10**400})


def test_secao_desconhecida_e_rejeitada(tmp_path):
    caminho = tmp_path / "c.json"
    caminho.write_text(json.dumps({"partyy": {"proximity_m": 2.0}}), encoding="utf-8")

    with pytest.raises(ValueError, match="seção desconhecida"):
        load_config(caminho)


def test_campo_desconhecido_e_rejeitado(tmp_path):
    """Typo silencioso vira config ignorada, que vira comportamento surpresa."""
    caminho = tmp_path / "c.json"
    caminho.write_text(json.dumps({"party": {"proximity_metros": 2.0}}), encoding="utf-8")

    with pytest.raises(ValueError, match="campo desconhecido"):
        load_config(caminho)


def test_json_malformado_diz_o_arquivo_e_continua_decode_error(tmp_path):
    caminho = tmp_path / "c.json"
    caminho.write_text('{"a": ', encoding="utf-8")

    with pytest.raises(json.JSONDecodeError) as erro:
        load_config(caminho)

    assert str(erro.value) == f"{caminho}: Expecting value: line 1 column 7 (char 6)"


def test_arquivo_inexistente_falha_alto(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nao_existe.json")


def test_config_de_exemplo_do_repositorio_carrega():
    """`config/default.json` precisa ser válido, senão é documentação mentirosa."""
    from pathlib import Path

    raiz = Path(__file__).resolve().parent.parent
    assert load_config(raiz / "config" / "default.json") == Config()


def test_config_e_imutavel():
    """A exceção certa tem nome.

    `pytest.raises(Exception)` passaria também se a atribuição falhasse por um
    typo no nome do campo — afirmaria imutabilidade sem testá-la.
    """
    config = Config()
    with pytest.raises(FrozenInstanceError):
        config.party.proximity_m = 99.0


def test_max_occlusion_curto_demais_e_recusado(tmp_path):
    """Abaixo de 5s, alguém parado em frente à bagagem apaga a custódia e o
    falso alarme de retirada volta — que é o defeito que este limiar existe
    para fechar."""
    caminho = tmp_path / "c.json"
    caminho.write_text(json.dumps({"custody": {"max_occlusion_s": 2.0}}), encoding="utf-8")

    with pytest.raises(UnsafeValueError, match="custody.max_occlusion_s"):
        load_config(caminho)


def test_max_occlusion_longo_demais_e_recusado(tmp_path):
    caminho = tmp_path / "c.json"
    caminho.write_text(json.dumps({"custody": {"max_occlusion_s": 600.0}}), encoding="utf-8")

    with pytest.raises(UnsafeValueError, match="custody.max_occlusion_s"):
        load_config(caminho)


def test_erro_de_max_occlusion_nomeia_o_ataque(tmp_path):
    """Mensagem de erro de config é documentação: precisa dizer o que o limite
    previne, não só que o número é inválido."""
    caminho = tmp_path / "c.json"
    caminho.write_text(json.dumps({"custody": {"max_occlusion_s": 600.0}}), encoding="utf-8")

    with pytest.raises(UnsafeValueError) as erro:
        load_config(caminho)

    assert SAFE_BOUNDS["custody.max_occlusion_s"].reason in str(erro.value)


def test_limiar_de_oclusao_tem_faixa_segura(tmp_path):
    """A 5 quadros esse limiar disparava um N3 falso contra quem passava na
    frente da bagagem. Limiar relevante a ataque precisa de faixa declarada.

    Em segundos desde `test_oclusao_fps.py`: os extremos são os de antes, 1 e
    200 quadros, lidos a 25 fps."""
    caminho = tmp_path / "c.json"

    caminho.write_text(
        json.dumps({"pipeline": {"missing_before_occluded_s": 0.04}}), encoding="utf-8"
    )
    with pytest.raises(UnsafeValueError, match="missing_before_occluded_s"):
        load_config(caminho)

    caminho.write_text(
        json.dumps({"pipeline": {"missing_before_occluded_s": 8.0}}), encoding="utf-8"
    )
    with pytest.raises(UnsafeValueError, match="missing_before_occluded_s"):
        load_config(caminho)


def test_nome_antigo_de_missing_frames_falha_alto(tmp_path):
    """Renomear campo é melhor que manter nome que descreve comportamento
    removido. load_config já recusa campo desconhecido, então a renomeação
    não passa em silêncio."""
    caminho = tmp_path / "c.json"
    caminho.write_text(
        json.dumps({"pipeline": {"missing_frames_before_removal": 5}}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="campo desconhecido"):
        load_config(caminho)


def test_carry_confirm_curto_demais_e_recusado(tmp_path):
    """Abaixo de 0.2s um único salto de projeção declara furto contra quem
    estiver por perto — é o defeito que o projeto fechou na porta do
    desaparecimento e reabriria na do movimento."""
    caminho = tmp_path / "c.json"
    caminho.write_text(json.dumps({"custody": {"carry_confirm_s": 0.04}}), encoding="utf-8")

    with pytest.raises(UnsafeValueError, match="custody.carry_confirm_s"):
        load_config(caminho)


def test_carry_confirm_longo_demais_e_recusado(tmp_path):
    caminho = tmp_path / "c.json"
    caminho.write_text(json.dumps({"custody": {"carry_confirm_s": 60.0}}), encoding="utf-8")

    with pytest.raises(UnsafeValueError, match="custody.carry_confirm_s"):
        load_config(caminho)


def test_erro_de_carry_confirm_nomeia_o_ataque(tmp_path):
    caminho = tmp_path / "c.json"
    caminho.write_text(json.dumps({"custody": {"carry_confirm_s": 60.0}}), encoding="utf-8")

    with pytest.raises(UnsafeValueError) as erro:
        load_config(caminho)

    assert SAFE_BOUNDS["custody.carry_confirm_s"].reason in str(erro.value)


@pytest.mark.parametrize(
    ("dados", "tipo", "motivo"),
    [
        (
            {"pipeline": {"min_bag_height_px": "9"}},
            ValueError,
            "pipeline.min_bag_height_px: valor deve ser numérico, recebido '9'",
        ),
        ({"party": {"proximity_m": {}}}, ValueError, "party.proximity_m: objeto de config precisa"),
        ({"flags": {"weight_n1": -1}}, ValueError, "flags.weight_n1"),
        ({"custody": {"carry_confirm_s": 60}}, UnsafeValueError, "custody.carry_confirm_s = 60"),
        (
            {"custody": {"carry_confirm_s": {"value": 60, "unsafe_override": "ok"}}},
            UnsafeValueError,
            "custody.carry_confirm_s = 60: unsafe_override exige justificativa",
        ),
        ([], ValueError, "raiz do JSON deve ser um objeto"),
        ({"nada": {}}, ValueError, "seção desconhecida 'nada'"),
        ({"flags": 1}, ValueError, "seção 'flags' deve ser um objeto"),
        ({"flags": {"nada": 1}}, ValueError, "campo desconhecido flags.'nada'"),
        (
            {"pipeline": {"merge_every_frames": 25}},
            ValueError,
            "campo retirado 'pipeline.merge_every_frames'",
        ),
    ],
    ids=[
        "tipo",
        "objeto-sem-valor",
        "dominio",
        "faixa",
        "justificativa",
        "raiz",
        "secao",
        "forma-da-secao",
        "campo",
        "campo-retirado",
    ],
)
def test_recusa_diz_o_arquivo_uma_vez_e_preserva_o_tipo(tmp_path, dados, tipo, motivo):
    caminho = tmp_path / "c.json"
    caminho.write_text(json.dumps(dados), encoding="utf-8")

    with pytest.raises(ValueError) as erro:
        load_config(caminho)

    assert type(erro.value) is tipo
    assert str(erro.value).startswith(f"{caminho}: {motivo}")
    assert str(erro.value).count(str(caminho)) == 1
