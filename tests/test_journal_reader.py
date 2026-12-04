"""Contrato de leitura estrita e recuperação limitada do journal."""

import inspect
import json
import warnings
from pathlib import Path

import pytest

from custody_watch import journal_reader
from custody_watch.events import Event, EventKind
from custody_watch.journal_reader import JournalFormatError, iter_journal


def envelope(sequence=0, kind="segment_start", segment_id="segment_0", **changes):
    payload = (
        Event(EventKind.BAG_APPEARED, 0.0, 1.0, None, 4, None, {"m": 0.5}).to_dict()
        if kind == "event"
        else {"reason": "start" if kind == "segment_start" else "user_stop"}
    )
    result = {
        "schema_version": 1,
        "session_id": "session_0",
        "segment_id": segment_id,
        "sequence": sequence,
        "kind": kind,
        "payload": payload,
    }
    result.update(changes)
    return result


def write_part(directory, number, records, *, tail=b""):
    path = directory / f"{number:06d}.jsonl"
    path.write_bytes(b"".join((json.dumps(record) + "\n").encode() for record in records) + tail)
    return path


@pytest.mark.parametrize(
    "fields",
    [
        {"local_monotonic_s": True},
        {"local_monotonic_s": float("nan")},
        {"gap_start_s": "100"},
        {"gap_end_s": 110.0},
        {"gap_start_s": 110.0, "gap_end_s": 100.0},
    ],
)
def test_lifecycle_recusa_relogio_ou_lacuna_invalidos(tmp_path, fields):
    write_part(tmp_path, 0, [envelope(payload={"reason": "start", **fields})])
    with pytest.raises(JournalFormatError):
        list(iter_journal(tmp_path))


def test_multiplas_partes_continuam_segmento_e_permitem_reconexao(tmp_path):
    records = [
        envelope(),
        envelope(1, "event"),
        envelope(2, "segment_interrupted", payload={"reason": "read_failed"}),
        envelope(3, segment_id="segment_1", payload={"reason": "reconnected"}),
        envelope(4, "event", "segment_1"),
        envelope(5, "segment_end", "segment_1"),
    ]
    write_part(tmp_path, 0, records[:1])
    write_part(tmp_path, 1, records[1:4])
    write_part(tmp_path, 2, records[4:])
    diagnostics = []
    assert list(iter_journal(str(tmp_path), diagnostics=diagnostics)) == records
    assert diagnostics == []


def test_writer_ainda_ativo_retorna_prefixo_e_diagnostico(tmp_path):
    records = [envelope(), envelope(1, "event")]
    write_part(tmp_path, 0, records)
    diagnostics = []
    assert list(iter_journal(tmp_path, diagnostics=diagnostics)) == records
    assert len(diagnostics) == 1
    assert "segment_0" in diagnostics[0]


@pytest.mark.parametrize("tail", [b'{"schema', b"{}", b"\xff"])
def test_fragmento_final_sem_lf_e_ignorado_mesmo_se_json_valido(tmp_path, tail):
    records = [envelope(), envelope(1, "segment_end")]
    write_part(tmp_path, 0, records, tail=tail)
    diagnostics = []
    assert list(iter_journal(tmp_path, diagnostics=diagnostics)) == records
    assert len(diagnostics) == 1
    assert "000000.jsonl:3" in diagnostics[0]
    with pytest.raises(JournalFormatError, match=r"000000.jsonl:3"):
        list(iter_journal(tmp_path, recover_truncated_tail=False))


def test_fragmento_sem_lf_em_parte_anterior_falha(tmp_path):
    write_part(tmp_path, 0, [envelope()], tail=b"{}")
    write_part(tmp_path, 1, [envelope(1, "segment_end")])
    with pytest.raises(JournalFormatError, match=r"000000.jsonl:2"):
        list(iter_journal(tmp_path))


@pytest.mark.parametrize("line", [b"{invalido}\n", b"\n", b"\xff\n"])
def test_corrupcao_com_lf_nao_e_descartada(tmp_path, line):
    write_part(tmp_path, 0, [envelope()], tail=line)
    with pytest.raises(JournalFormatError, match=r"000000.jsonl:2"):
        list(iter_journal(tmp_path))


def test_corrupcao_no_meio_interrompe_apos_prefixo_valido(tmp_path):
    part = write_part(tmp_path, 0, [envelope()], tail=b"{invalido}\n")
    with part.open("ab") as handle:
        handle.write((json.dumps(envelope(1, "segment_end")) + "\n").encode())
    reader = iter_journal(tmp_path)
    assert next(reader) == envelope()
    with pytest.raises(JournalFormatError, match=r"000000.jsonl:2"):
        next(reader)


@pytest.mark.parametrize(
    "records",
    [
        [envelope(), envelope(0, "event")],
        [envelope(), envelope(2, "event")],
        [envelope(1)],
        [envelope(), envelope(1, "event", session_id="different")],
        [envelope(0, "event")],
        [envelope(), envelope(1, "segment_end"), envelope(2, "event")],
        [envelope(), envelope(1, "segment_end"), envelope(2)],
        [envelope(), envelope(1, segment_id="other")],
        [envelope(), envelope(1, "event", segment_id="other")],
        [envelope(), envelope(1, "segment_end", segment_id="other")],
    ],
)
def test_estado_sequencia_sessao_e_segmentos_invalidos(tmp_path, records):
    write_part(tmp_path, 0, records)
    with pytest.raises(JournalFormatError, match=r"000000.jsonl:\d+"):
        list(iter_journal(tmp_path))


@pytest.mark.parametrize(
    "changes",
    [
        {"schema_version": True},
        {"schema_version": 2},
        {"schema_version": 1.0},
        {"sequence": True},
        {"sequence": -1},
        {"session_id": "com espaço"},
        {"segment_id": "x" * 65},
        {"session_id": None},
        {"kind": []},
        {"kind": "unknown"},
        {"payload": []},
        {"payload": {"reason": "read_failed"}},
        {"payload": {"reason": "start", "extra": 1}},
        {"extra": 1},
    ],
)
def test_envelope_e_lifecycle_exigem_contrato(tmp_path, changes):
    write_part(tmp_path, 0, [envelope(**changes)])
    with pytest.raises(JournalFormatError, match=r"000000.jsonl:1"):
        list(iter_journal(tmp_path))


@pytest.mark.parametrize(
    "field,value",
    [
        ("kind", "desconhecido"),
        ("kind", []),
        ("t_start", -1),
        ("t_start", True),
        ("t_start", "0"),
        ("t_end", -1),
        ("t_end", float("nan")),
        ("t_end", float("inf")),
        ("subject", True),
        ("bag", True),
        ("party", 1.5),
        ("evidence", []),
        ("evidence", {"nested": [float("inf")]}),
    ],
)
def test_evento_valida_tipos_tempos_ids_e_evidencia(tmp_path, field, value):
    event_record = envelope(1, "event")
    event_record["payload"][field] = value
    write_part(tmp_path, 0, [envelope(), event_record])
    with pytest.raises(JournalFormatError, match=r"000000.jsonl:2"):
        list(iter_journal(tmp_path))


@pytest.mark.parametrize(
    "missing", ["kind", "t_start", "t_end", "subject", "bag", "party", "evidence"]
)
def test_evento_exige_todos_os_campos(tmp_path, missing):
    event_record = envelope(1, "event")
    del event_record["payload"][missing]
    write_part(tmp_path, 0, [envelope(), event_record])
    with pytest.raises(JournalFormatError, match=r"000000.jsonl:2"):
        list(iter_journal(tmp_path))


def test_bag_apontada_pelo_operador_preserva_id_negativo(tmp_path):
    event_record = envelope(1, "event")
    event_record["payload"]["bag"] = -1
    event_record["payload"]["evidence"] = {"origem": "operador"}
    records = [envelope(), event_record, envelope(2, "segment_end")]
    write_part(tmp_path, 0, records)
    assert list(iter_journal(tmp_path)) == records


@pytest.mark.parametrize(
    "line",
    [
        '{"schema_version":1,"schema_version":1}',
        json.dumps(envelope()).replace('"reason": "start"', '"reason":"start","reason":"start"'),
        json.dumps(envelope()).replace('"reason": "start"', '"reason":1e999'),
    ],
)
def test_chaves_duplicadas_e_overflow_json_falham(tmp_path, line):
    (tmp_path / "000000.jsonl").write_text(line + "\n", encoding="utf-8")
    with pytest.raises(JournalFormatError, match=r"000000.jsonl:1"):
        list(iter_journal(tmp_path))


@pytest.mark.parametrize("numbers", [[], [1], [0, 2]])
def test_partes_ausentes_ou_com_lacunas_falham(tmp_path, numbers):
    for number in numbers:
        write_part(tmp_path, number, [])
    with pytest.raises(JournalFormatError):
        list(iter_journal(tmp_path))


def test_ultima_parte_renomeada_e_rejeitada(tmp_path):
    write_part(tmp_path, 0, [envelope()])
    renamed_part = write_part(tmp_path, 1, [envelope(1, "segment_end")])
    renamed_part.rename(tmp_path / "parte_final.jsonl")
    with pytest.raises(JournalFormatError, match=r"parte_final.jsonl"):
        list(iter_journal(tmp_path))


def test_arquivos_que_nao_sao_jsonl_podem_ser_ignorados(tmp_path):
    records = [envelope(), envelope(1, "segment_end")]
    write_part(tmp_path, 0, records)
    (tmp_path / "README.txt").write_text("nota local", encoding="utf-8")
    assert list(iter_journal(tmp_path)) == records


def test_fragmento_sem_coletor_emite_warning_com_mesmo_diagnostico(tmp_path):
    records = [envelope(), envelope(1, "segment_end")]
    write_part(tmp_path, 0, records, tail=b"{fragmento")
    diagnostics = []
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        assert list(iter_journal(tmp_path, diagnostics=diagnostics)) == records
    assert emitted == []
    with pytest.warns(UserWarning, match=r"000000.jsonl:3") as recovered:
        assert list(iter_journal(tmp_path)) == records
    assert len(recovered) == 1
    assert str(recovered[0].message) == diagnostics[0]


def test_leitura_incremental_nao_materializa_arquivos(tmp_path, monkeypatch):
    records = [envelope(), envelope(1, "segment_end")]
    write_part(tmp_path, 0, records)

    def forbidden(*args, **kwargs):
        raise AssertionError("Leitura integral proibida")

    monkeypatch.setattr(Path, "read_text", forbidden)
    monkeypatch.setattr(Path, "read_bytes", forbidden)
    reader = iter_journal(tmp_path)
    assert next(reader) == records[0]
    assert list(reader) == records[1:]


# Caracterização do leitor: fixa mensagens, ordem e efeitos observáveis antes de refatorar.


def write_marker(directory, first_part, first_sequence, open_segment):
    marker = {
        "schema_version": 1,
        "first_part": first_part,
        "first_sequence": first_sequence,
        "open_segment": open_segment,
    }
    (directory / "retention.json").write_text(json.dumps(marker), encoding="utf-8")


def read_until_error(reader):
    collected = []
    with pytest.raises(JournalFormatError) as raised:
        for record in reader:
            collected.append(record)
    return collected, raised.value


@pytest.mark.parametrize(
    "records,message",
    [
        ([envelope(), envelope(0, "event")], "000000.jsonl:2: sequence esperada: 1"),
        ([envelope(), envelope(2, "event")], "000000.jsonl:2: sequence esperada: 1"),
        ([envelope(1)], "000000.jsonl:1: sequence esperada: 0"),
        (
            [envelope(), envelope(1, "event", session_id="different")],
            "000000.jsonl:2: session_id divergente",
        ),
        ([envelope(0, "event")], "000000.jsonl:1: registro sem segment_start compatível"),
        (
            [envelope(), envelope(1, "segment_end"), envelope(2, "event")],
            "000000.jsonl:3: registro sem segment_start compatível",
        ),
        (
            [envelope(), envelope(1, "segment_end"), envelope(2)],
            "000000.jsonl:3: segment_id reutilizado",
        ),
        (
            [envelope(), envelope(1, segment_id="other")],
            "000000.jsonl:2: segment_start antes do fechamento anterior",
        ),
        (
            [envelope(), envelope(1, "event", segment_id="other")],
            "000000.jsonl:2: registro sem segment_start compatível",
        ),
        (
            [envelope(), envelope(1, "segment_end", segment_id="other")],
            "000000.jsonl:2: registro sem segment_start compatível",
        ),
    ],
)
def test_caracteriza_mensagem_e_prefixo_entregue_antes_do_erro_de_estado(
    tmp_path, records, message
):
    write_part(tmp_path, 0, records)
    collected, error = read_until_error(iter_journal(tmp_path))
    assert str(error) == message
    assert type(error.__cause__) is ValueError
    line = int(message.split(":")[1])
    assert collected == records[: line - 1]


def test_caracteriza_erro_de_decodificacao_encadeia_causa(tmp_path):
    write_part(tmp_path, 0, [envelope()], tail=b"\xff\n")
    collected, error = read_until_error(iter_journal(tmp_path))
    assert collected == [envelope()]
    assert str(error).startswith("000000.jsonl:2: ")
    assert isinstance(error.__cause__, UnicodeError)


def test_caracteriza_json_profundo_vira_erro_de_formato(tmp_path):
    depth = 200_000
    (tmp_path / "000000.jsonl").write_bytes(b"[" * depth + b"]" * depth + b"\n")
    _, error = read_until_error(iter_journal(tmp_path))
    assert str(error).startswith("000000.jsonl:1: ")
    assert isinstance(error.__cause__, RecursionError)


@pytest.mark.parametrize(
    "names,message",
    [
        (["000000.jsonl", "000002.jsonl"], "000002.jsonl: parte ausente: 000001.jsonl"),
        (["000001.jsonl"], "000001.jsonl: parte ausente: 000000.jsonl"),
        (["000000.JSONL"], "000000.JSONL: nome de parte inválido"),
        (["0000000.jsonl"], "0000000.jsonl: nome de parte inválido"),
        (["000000.jsonl", "000002.jsonl", "x.jsonl"], "x.jsonl: nome de parte inválido"),
    ],
)
def test_caracteriza_mensagens_de_partes(tmp_path, names, message):
    for name in names:
        (tmp_path / name).write_bytes(b"")
    _, error = read_until_error(iter_journal(tmp_path))
    assert str(error) == message
    assert error.__cause__ is None


def test_caracteriza_diretorio_sem_partes(tmp_path):
    (tmp_path / "README.txt").write_text("nota", encoding="utf-8")
    _, error = read_until_error(iter_journal(tmp_path))
    assert str(error) == f"{tmp_path}: nenhuma parte do journal encontrada"


def test_caracteriza_erros_so_aparecem_ao_iterar(tmp_path):
    missing = iter_journal(tmp_path / "nao_existe")
    empty = iter_journal(tmp_path)
    with pytest.raises(FileNotFoundError):
        next(missing)
    with pytest.raises(JournalFormatError, match="nenhuma parte"):
        next(empty)


def test_caracteriza_parte_unica_vazia(tmp_path):
    write_part(tmp_path, 0, [])
    diagnostics = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert list(iter_journal(tmp_path, diagnostics=diagnostics)) == []
        assert list(iter_journal(tmp_path)) == []
    assert diagnostics == []


def test_caracteriza_segmento_aberto_cita_ultima_linha_lida(tmp_path):
    records = [envelope(), envelope(1, "event")]
    write_part(tmp_path, 0, records)
    diagnostics = []
    assert list(iter_journal(tmp_path, diagnostics=diagnostics)) == records
    assert diagnostics == ["000000.jsonl:2: segmento incompleto: segment_0"]


def test_caracteriza_ultima_parte_vazia_mantem_local_da_parte_anterior(tmp_path):
    write_part(tmp_path, 0, [envelope()])
    write_part(tmp_path, 1, [])
    diagnostics = []
    assert list(iter_journal(tmp_path, diagnostics=diagnostics)) == [envelope()]
    assert diagnostics == ["000000.jsonl:1: segmento incompleto: segment_0"]


def test_caracteriza_ordem_dos_diagnosticos_com_fragmento_e_segmento_aberto(tmp_path):
    records = [envelope(), envelope(1, "event")]
    write_part(tmp_path, 0, records, tail=b'{"x"')
    diagnostics = []
    assert list(iter_journal(tmp_path, diagnostics=diagnostics)) == records
    assert diagnostics == [
        "000000.jsonl:3: fragmento final sem LF ignorado",
        "000000.jsonl:3: segmento incompleto: segment_0",
    ]


def test_caracteriza_linha_incompleta_sem_recuperacao(tmp_path):
    write_part(tmp_path, 0, [envelope()], tail=b"{}")
    collected, error = read_until_error(iter_journal(tmp_path, recover_truncated_tail=False))
    assert collected == [envelope()]
    assert str(error) == "000000.jsonl:2: linha incompleta sem LF"
    assert error.__cause__ is None


def test_caracteriza_segmento_aberto_sem_coletor_nao_avisa(tmp_path):
    records = [envelope(), envelope(1, "event")]
    write_part(tmp_path, 0, records)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert list(iter_journal(tmp_path)) == records


def test_caracteriza_warning_de_fragmento_atribuido_a_iter_journal(tmp_path):
    write_part(tmp_path, 0, [envelope(), envelope(1, "segment_end")], tail=b"{")
    with pytest.warns(UserWarning) as recovered:
        list(iter_journal(tmp_path))
    [warning] = recovered
    lines, start = inspect.getsourcelines(iter_journal)
    assert warning.filename == journal_reader.__file__
    assert start <= warning.lineno < start + len(lines)


def test_caracteriza_partes_sao_capturadas_no_inicio(tmp_path):
    write_part(tmp_path, 0, [envelope(), envelope(1, "segment_end")])
    reader = iter_journal(tmp_path)
    assert next(reader) == envelope()
    write_part(tmp_path, 1, [envelope(2, segment_id="segment_1")])
    assert list(reader) == [envelope(1, "segment_end")]


def test_caracteriza_prefixo_expurgado_com_sobra_e_segmento_aberto(tmp_path):
    (tmp_path / "000000.jsonl").write_bytes(b"lixo que nao e lido\n")
    records = [envelope(2, "event"), envelope(3, "segment_end")]
    write_part(tmp_path, 1, records, tail=b"{")
    write_marker(tmp_path, 1, 2, "segment_0")
    diagnostics = []
    assert list(iter_journal(tmp_path, diagnostics=diagnostics)) == records
    assert diagnostics == [
        "prefixo expurgado: partes 0-0, sequências 0-1",
        "1 parte(s) expurgada(s) aguardando remoção",
        "000001.jsonl:3: fragmento final sem LF ignorado",
    ]


def test_caracteriza_prefixo_sem_sobra_e_sessao_livre_na_primeira_linha(tmp_path):
    records = [envelope(5, session_id="outra"), envelope(6, "segment_end", session_id="outra")]
    write_part(tmp_path, 2, records)
    write_marker(tmp_path, 2, 5, None)
    diagnostics = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert list(iter_journal(tmp_path, diagnostics=diagnostics)) == records
        assert list(iter_journal(tmp_path)) == records
    assert diagnostics == ["prefixo expurgado: partes 0-1, sequências 0-4"]


def test_caracteriza_prefixo_sem_linhas_reporta_segmento_aberto_na_parte(tmp_path):
    write_part(tmp_path, 1, [])
    write_marker(tmp_path, 1, 3, "segment_0")
    diagnostics = []
    assert list(iter_journal(tmp_path, diagnostics=diagnostics)) == []
    assert diagnostics == [
        "prefixo expurgado: partes 0-0, sequências 0-2",
        "000001.jsonl: segmento incompleto: segment_0",
    ]


@pytest.mark.parametrize(
    "open_segment,records,message",
    [
        (
            "segment_0",
            [envelope(2, "segment_end"), envelope(3)],
            "000001.jsonl:2: segment_id reutilizado",
        ),
        (
            "segment_0",
            [envelope(2, segment_id="segment_1")],
            "000001.jsonl:1: segment_start antes do fechamento anterior",
        ),
        (None, [envelope(2, "event")], "000001.jsonl:1: registro sem segment_start compatível"),
        ("segment_0", [envelope(1, "event")], "000001.jsonl:1: sequence esperada: 2"),
    ],
)
def test_caracteriza_estado_retomado_do_prefixo(tmp_path, open_segment, records, message):
    write_part(tmp_path, 1, records)
    write_marker(tmp_path, 1, 2, open_segment)
    _, error = read_until_error(iter_journal(tmp_path, diagnostics=[]))
    assert str(error) == message


@pytest.mark.parametrize(
    "numbers,message",
    [
        ([0, 1], "nenhuma parte do journal encontrada"),
        ([3], "000003.jsonl: parte ausente: 000002.jsonl"),
    ],
)
def test_caracteriza_partes_com_prefixo(tmp_path, numbers, message):
    for number in numbers:
        write_part(tmp_path, number, [])
    write_marker(tmp_path, 2, 4, None)
    _, error = read_until_error(iter_journal(tmp_path, diagnostics=[]))
    assert str(error).endswith(message)


# --- caracterização de _validate_envelope (via validate_record) ----------------
# Travam mensagens e a ordem das validações antes da refatoração (S3776).


def _validar(record):
    with pytest.raises(ValueError) as erro:
        journal_reader.validate_record(record)
    return str(erro.value)


def _lifecycle(kind="segment_start", **payload):
    base = {"reason": "start" if kind == "segment_start" else "user_stop"}
    return envelope(kind=kind, payload={**base, **payload})


def test_envelope_valido_nao_levanta_para_evento_e_para_cada_lifecycle():
    journal_reader.validate_record(envelope(kind="event"))
    journal_reader.validate_record(envelope(kind="segment_start"))
    journal_reader.validate_record(envelope(kind="segment_end"))
    journal_reader.validate_record(
        envelope(kind="segment_interrupted", payload={"reason": "source_stale"})
    )


def test_lifecycle_aceita_todos_os_campos_opcionais_e_lacuna_de_largura_zero():
    journal_reader.validate_record(_lifecycle(local_monotonic_s=1, gap_start_s=2.5, gap_end_s=2.5))
    journal_reader.validate_record(_lifecycle(gap_start_s=3.0))


@pytest.mark.parametrize(
    "registro",
    [
        [],
        "envelope",
        None,
        {k: v for k, v in envelope().items() if k != "payload"},
        {**envelope(), "extra": 1},
        {**{k: v for k, v in envelope().items() if k != "payload"}, "extra": 1},
    ],
    ids=["lista", "texto", "none", "sem_campo", "campo_extra", "sem_payload_e_com_extra"],
)
def test_envelope_com_campos_incompativeis(registro):
    assert _validar(registro) == "campos do envelope incompatíveis"


@pytest.mark.parametrize("valor", [2, 0, True, 1.0, "1", None])
def test_schema_version_deve_ser_o_inteiro_1(valor):
    assert _validar(envelope(schema_version=valor)) == "schema_version deve ser o inteiro 1"


@pytest.mark.parametrize("campo", ["session_id", "segment_id"])
@pytest.mark.parametrize("valor", ["", "a b", "a/b", "x" * 65, 5, None, ["a"]])
def test_slug_invalido_nomeia_o_campo(campo, valor):
    assert _validar(envelope(**{campo: valor})) == f"slug inválido: {campo}"


def test_slug_no_limite_de_64_caracteres_e_valido():
    journal_reader.validate_record(envelope(session_id="x" * 64, segment_id="A-z_0"))


@pytest.mark.parametrize("valor", [-1, True, 1.0, "0", None])
def test_sequence_deve_ser_inteiro_nao_negativo(valor):
    assert _validar(envelope(sequence=valor)) == "sequence deve ser inteiro não negativo"


@pytest.mark.parametrize("valor", ["segment", "", None, 3, ["event"], {"k": 1}])
def test_kind_de_registro_desconhecido(valor):
    assert _validar(envelope(kind=valor)) == "kind de registro desconhecido"


@pytest.mark.parametrize("payload", [[], "x", None, 1])
def test_payload_deve_ser_objeto(payload):
    assert _validar(envelope(payload=payload)) == "payload deve ser objeto JSON"
    assert _validar(envelope(kind="event", payload=payload)) == "payload deve ser objeto JSON"


def test_ordem_das_validacoes_do_envelope():
    """Com vários defeitos, vale o primeiro da fila: campos, schema_version,
    session_id, segment_id, sequence, kind, tipo do payload, conteúdo."""
    registro = {
        "schema_version": 2,
        "session_id": "a b",
        "segment_id": "c d",
        "sequence": -1,
        "kind": "desconhecido",
        "payload": [],
    }
    correcoes = [
        ("schema_version", 1, "schema_version deve ser o inteiro 1"),
        ("session_id", "ok", "slug inválido: session_id"),
        ("segment_id", "ok", "slug inválido: segment_id"),
        ("sequence", 0, "sequence deve ser inteiro não negativo"),
        ("kind", "segment_start", "kind de registro desconhecido"),
        ("payload", {"reason": "start"}, "payload deve ser objeto JSON"),
    ]
    for campo, valor_bom, mensagem in correcoes:
        assert _validar(registro) == mensagem
        registro[campo] = valor_bom
    journal_reader.validate_record(registro)


def test_kind_desconhecido_vem_antes_do_tipo_do_payload():
    assert _validar(envelope(kind="x", payload=[])) == "kind de registro desconhecido"


def test_campos_do_envelope_vem_antes_de_valor_nao_finito():
    """`_check_finite` roda antes de tudo, inclusive da checagem de campos."""
    assert _validar({"x": float("nan")}) == "número JSON não finito"
    assert _validar(envelope(payload={"reason": "start", "gap_start_s": float("inf")})) == (
        "número JSON não finito"
    )


def test_evento_delega_o_payload_a_validacao_de_evento():
    evento = envelope(kind="event")["payload"]
    assert _validar(envelope(kind="event", payload={})) == "evento sem campos obrigatórios"
    assert _validar(envelope(kind="event", payload={**evento, "kind": "nope"})) == (
        "kind de evento desconhecido"
    )
    assert _validar(envelope(kind="event", payload={**evento, "evidence": []})) == (
        "evidence deve ser objeto JSON"
    )


def test_evento_nao_passa_pela_regra_de_reason():
    evento = envelope(kind="event")["payload"]
    journal_reader.validate_record(envelope(kind="event", payload={**evento, "reason": 3}))


@pytest.mark.parametrize(
    ("kind", "payload"),
    [
        ("segment_start", {}),
        ("segment_start", {"gap_start_s": 1.0}),
        ("segment_start", {"reason": "start", "extra": 1}),
        ("segment_start", {"reason": 1}),
        ("segment_start", {"reason": None}),
        ("segment_start", {"reason": "user_stop"}),
        ("segment_end", {"reason": "start"}),
        ("segment_end", {"reason": "read_failed"}),
        ("segment_interrupted", {"reason": "end_of_file"}),
    ],
)
def test_reason_incompativel_com_o_lifecycle(kind, payload):
    assert _validar(envelope(kind=kind, payload=payload)) == "reason incompatível com o lifecycle"


@pytest.mark.parametrize("reason", ["start", "reconnected"])
def test_reasons_validos_de_segment_start(reason):
    journal_reader.validate_record(envelope(payload={"reason": reason}))


@pytest.mark.parametrize("campo", ["local_monotonic_s", "gap_start_s", "gap_end_s"])
@pytest.mark.parametrize("valor", [True, "1", None, [1], {"a": 1}])
def test_tempo_do_lifecycle_deve_ser_numero(campo, valor):
    payload = {"reason": "start", "gap_start_s": 0.0, campo: valor}
    if campo == "gap_start_s":
        payload = {"reason": "start", campo: valor}
    assert _validar(envelope(payload=payload)) == f"{campo} deve ser numérico finito"


def test_tempos_do_lifecycle_sao_checados_na_ordem_dos_campos():
    payload = {
        "reason": "start",
        "gap_end_s": "x",
        "gap_start_s": "y",
        "local_monotonic_s": "z",
    }
    assert _validar(envelope(payload=payload)) == "local_monotonic_s deve ser numérico finito"
    del payload["local_monotonic_s"]
    assert _validar(envelope(payload=payload)) == "gap_start_s deve ser numérico finito"
    del payload["gap_start_s"]
    assert _validar(envelope(payload=payload)) == "gap_end_s deve ser numérico finito"


@pytest.mark.parametrize(
    "extra",
    [{"gap_end_s": 5.0}, {"gap_start_s": 5.0, "gap_end_s": 4.99}],
)
def test_gap_end_exige_gap_start_anterior(extra):
    assert _validar(_lifecycle(**extra)) == "gap_end_s exige gap_start_s anterior"


def test_tipo_do_tempo_vem_antes_da_comparacao_da_lacuna():
    payload = {"reason": "start", "gap_start_s": 9.0, "gap_end_s": "1"}
    assert _validar(envelope(payload=payload)) == "gap_end_s deve ser numérico finito"


def test_reason_vem_antes_dos_tempos():
    payload = {"reason": "user_stop", "local_monotonic_s": "x"}
    assert _validar(envelope(payload=payload)) == "reason incompatível com o lifecycle"


def test_o_leitor_envolve_a_mensagem_do_envelope_com_o_local(tmp_path):
    write_part(tmp_path, 0, [envelope(schema_version=2)])
    with pytest.raises(JournalFormatError, match=r"000000\.jsonl:1: schema_version deve ser"):
        list(iter_journal(tmp_path))
