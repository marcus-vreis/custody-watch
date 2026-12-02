"""#139: expurgo opcional do journal e do arquivo terminal, com relógio injetado.

Invariantes travados aqui: sem política nada muda; parte aberta (a última de
cada sessão) nunca sai; arquivo terminal de segmento em andamento nunca sai;
expurgo interrompido e reexecutado não corrompe nem apaga a mais; o log não
carrega conteúdo de evento nem identificador de pessoa ou bagagem.
"""

import json
import math
import os
import shutil

import pytest

from custody_watch.bag_registry import BagRegistry
from custody_watch.event_journal import JournalWriter
from custody_watch.events import Event, EventKind
from custody_watch.journal_reader import JournalFormatError, iter_journal
from custody_watch.journal_retention import (
    RETENTION_LOG,
    RetentionPolicy,
    apply_purge,
    main,
    plan_purge,
    purge_journal,
)
from custody_watch.terminal_bag_archive import TerminalBagArchive
from custody_watch.types import BagState, Observation, Point

FUTURO = 4.0e9  # bem depois de qualquer mtime real: tudo é "velho"
SUBJECT, BAG = 123456789, 987654321


def evento(t=1.0):
    return Event(EventKind.BAG_OWNED, t, t, SUBJECT, BAG, 1, {"origem": "operador"})


def sessao(root, sid, *, eventos=7, por_parte=2, fechar=True, t0=None, passo=100.0):
    writer = JournalWriter(root, session_id=sid, max_records_per_file=por_parte)
    for t in range(eventos):
        assert writer.emit(evento(float(t)))
    if fechar:
        writer.close()
    if t0 is not None:
        envelhece(writer.directory, t0, passo)
    return writer


def envelhece(directory, t0, passo=100.0):
    for path in sorted(directory.glob("*.jsonl")):
        instante = t0 + int(path.stem) * passo
        os.utime(path, (instante, instante))


def arvore(root):
    """Nomes e bytes de tudo sob root: igualdade prova que nada mudou."""
    return {
        str(path.relative_to(root)): path.read_bytes() if path.is_file() else None
        for path in sorted(root.rglob("*"))
    }


def partes(directory):
    return sorted(path.name for path in directory.glob("*.jsonl"))


def sequencias(directory):
    return [row["sequence"] for row in iter_journal(directory, diagnostics=[])]


def arquivo_terminal(directory, segment, bag_id, track):
    """Arquivo do segmento com um tombstone e um alias de track confirmados."""
    archive = TerminalBagArchive(directory / f"terminal-{segment}.sqlite")
    registry = BagRegistry(terminal_archive=archive)
    bag = registry.observe(Observation(bag_id, "suitcase", Point(1, 2), 3))
    bag.state = BagState.RETIRADA_DONO
    registry.link_track(track, bag_id)
    assert registry.archive_terminal_bags() == 1
    assert archive.canonical(track) == bag_id
    return archive


# --- política desligada --------------------------------------------------------


def test_sem_politica_nada_e_lido_nem_escrito(tmp_path):
    sessao(tmp_path, "s1", t0=1000.0)
    antes = arvore(tmp_path)

    report = purge_journal(tmp_path, RetentionPolicy(), clock=lambda: FUTURO)

    assert RetentionPolicy().enabled is False
    assert report["enabled"] is False
    assert report["parts_removed"] == 0
    assert report["archives_removed"] == 0
    assert arvore(tmp_path) == antes
    assert not (tmp_path / RETENTION_LOG).exists()


def test_cli_exige_uma_politica_explicita(tmp_path, capsys):
    sessao(tmp_path, "s1")
    antes = arvore(tmp_path)

    with pytest.raises(SystemExit) as erro:
        main([str(tmp_path)])

    assert erro.value.code == 2
    assert arvore(tmp_path) == antes


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_age_s": 0},
        {"max_age_s": -1.0},
        {"max_age_s": math.nan},
        {"max_age_s": math.inf},
        {"max_age_s": True},
        {"max_age_s": "1"},
        {"max_bytes": 0},
        {"max_bytes": 1.5},
        {"max_bytes": True},
    ],
)
def test_politica_rejeita_valores_invalidos(kwargs):
    with pytest.raises(ValueError):
        RetentionPolicy(**kwargs)


# --- partes fechadas e parte aberta -------------------------------------------


def test_idade_remove_so_prefixo_fechado_e_leitor_continua(tmp_path):
    writer = sessao(tmp_path, "s1", t0=1000.0)  # 9 registros, partes 0..4
    assert partes(writer.directory) == [f"{i:06d}.jsonl" for i in range(5)]

    report = purge_journal(tmp_path, RetentionPolicy(max_age_s=250), clock=lambda: 1450.0)

    # mtimes 1000..1400; idade >= 250 até a parte 2 (1200).
    assert partes(writer.directory) == ["000003.jsonl", "000004.jsonl"]
    assert report["parts_removed"] == 3
    [entrada] = report["sessions"]
    assert entrada["parts"] == [0, 2]
    assert entrada["sequences"] == [0, 5]
    diagnostics = []
    rows = list(iter_journal(writer.directory, diagnostics=diagnostics))
    assert [row["sequence"] for row in rows] == [6, 7, 8]
    assert rows[-1]["kind"] == "segment_end"
    assert any("expurgad" in message for message in diagnostics)


def test_ultima_parte_nunca_sai_mesmo_expirada(tmp_path):
    writer = sessao(tmp_path, "s1")

    purge_journal(tmp_path, RetentionPolicy(max_age_s=1), clock=lambda: FUTURO)

    assert partes(writer.directory) == ["000004.jsonl"]
    assert sequencias(writer.directory) == [8]


def test_nunca_remove_parte_aberta_de_writer_vivo(tmp_path):
    writer = sessao(tmp_path, "vivo", fechar=False)  # 8 registros, partes 0..3, 3 aberta
    try:
        report = purge_journal(
            tmp_path, RetentionPolicy(max_age_s=1, max_bytes=1), clock=lambda: FUTURO
        )

        assert partes(writer.directory) == ["000003.jsonl"]
        assert report["errors"] == []
        assert writer.emit(evento(99.0))  # roda para a parte 4 sem falhar
    finally:
        writer.close()
    assert writer.snapshot()["state"] == "closed"
    assert sequencias(writer.directory) == [6, 7, 8, 9]


def test_parte_que_fecha_durante_o_expurgo_nao_entra(tmp_path):
    writer = sessao(tmp_path, "vivo", fechar=False)
    try:
        plan = plan_purge(tmp_path, RetentionPolicy(max_age_s=1), clock=lambda: FUTURO)
        assert writer.emit(evento(50.0))  # fecha a parte 3 depois do plano
        assert writer.emit(evento(51.0))
        apply_purge(plan)

        assert partes(writer.directory) == ["000003.jsonl", "000004.jsonl"]
    finally:
        writer.close()
    assert sequencias(writer.directory)[0] == 6


# --- relógio, tamanho e journal vazio -----------------------------------------


def test_relogio_atras_dos_arquivos_desliga_idade(tmp_path):
    writer = sessao(tmp_path, "s1", t0=1000.0)
    purge_journal(tmp_path, RetentionPolicy(max_age_s=250), clock=lambda: 1450.0)
    restantes = partes(writer.directory)
    antes = arvore(writer.directory)

    report = purge_journal(tmp_path, RetentionPolicy(max_age_s=1), clock=lambda: 900.0)

    assert report["clock_behind"] is True
    assert report["parts_removed"] == 0
    assert partes(writer.directory) == restantes
    assert arvore(writer.directory) == antes


def test_limite_menor_que_uma_parte_remove_fechadas_e_reporta(tmp_path):
    writer = sessao(tmp_path, "s1")

    report = purge_journal(tmp_path, RetentionPolicy(max_bytes=1), clock=lambda: FUTURO)

    assert partes(writer.directory) == ["000004.jsonl"]
    assert report["limit_unmet"] is True
    assert report["disk_bytes_after"] == (writer.directory / "000004.jsonl").stat().st_size
    assert report["disk_bytes_before"] > report["disk_bytes_after"]


def test_tamanho_remove_mais_antigo_primeiro_entre_sessoes(tmp_path):
    antiga = sessao(tmp_path, "antiga", t0=1000.0)
    nova = sessao(tmp_path, "nova", t0=5000.0)
    total = sum(path.stat().st_size for path in tmp_path.rglob("*.jsonl"))
    duas = sum((antiga.directory / f"00000{i}.jsonl").stat().st_size for i in (0, 1))

    report = purge_journal(tmp_path, RetentionPolicy(max_bytes=total - duas), clock=lambda: 9000.0)

    assert partes(antiga.directory) == [f"{i:06d}.jsonl" for i in range(2, 5)]
    assert len(partes(nova.directory)) == 5
    assert report["limit_unmet"] is False
    assert report["disk_bytes_after"] == total - duas


def test_journal_vazio_e_diretorio_ausente(tmp_path):
    report = purge_journal(tmp_path, RetentionPolicy(max_age_s=1), clock=lambda: FUTURO)
    assert report["parts_removed"] == 0
    assert report["disk_bytes_before"] == report["disk_bytes_after"] == 0

    with pytest.raises(FileNotFoundError):
        purge_journal(tmp_path / "nao-existe", RetentionPolicy(max_age_s=1))


def test_dry_run_planeja_sem_apagar_nem_registrar(tmp_path):
    sessao(tmp_path, "s1")
    antes = arvore(tmp_path)

    report = purge_journal(
        tmp_path, RetentionPolicy(max_age_s=1), clock=lambda: FUTURO, dry_run=True
    )

    assert report["dry_run"] is True
    assert report["parts_removed"] == 4
    assert arvore(tmp_path) == antes


# --- interrupção ---------------------------------------------------------------


def test_expurgo_interrompido_e_reexecutado_nao_corrompe_nem_apaga_a_mais(tmp_path):
    referencia, interrompido = tmp_path / "ref", tmp_path / "int"
    for root in (referencia, interrompido):
        root.mkdir()
    sessao(referencia, "a", t0=1000.0)
    sessao(referencia, "b", t0=1000.0, eventos=3)
    shutil.copytree(referencia, interrompido, dirs_exist_ok=True)
    politica = RetentionPolicy(max_age_s=250)

    purge_journal(referencia, politica, clock=lambda: 1450.0)

    chamadas = []

    def remove_e_cai(path):
        if chamadas:
            raise KeyboardInterrupt  # processo morto depois da primeira remoção
        chamadas.append(path)
        os.unlink(path)

    plan = plan_purge(interrompido, politica, clock=lambda: 1450.0)
    with pytest.raises(KeyboardInterrupt):
        apply_purge(plan, remove=remove_e_cai)
    for sid in ("a", "b"):
        assert sequencias(interrompido / sid)  # legível no meio do caminho

    purge_journal(interrompido, politica, clock=lambda: 1450.0)

    def estado(root):
        return {k: v for k, v in arvore(root).items() if k != RETENTION_LOG}

    assert estado(interrompido) == estado(referencia)
    linhas = [
        json.loads(line) for line in (interrompido / RETENTION_LOG).read_text("utf-8").splitlines()
    ]
    assert [linha["phase"] for linha in linhas] == ["planned", "planned", "completed"]


# --- arquivo terminal e aliases -------------------------------------------------


def _duas_custodias(tmp_path):
    """Segmento A encerrado; B em andamento, com início em parte expurgável."""
    writer = JournalWriter(tmp_path, session_id="s", max_records_per_file=2)
    seg_a = writer.segment_id
    arquivo_terminal(writer.directory, seg_a, -1, 77)
    assert writer.emit(evento(1.0))
    assert writer.finish_segment()
    seg_b = writer.start_segment()
    archive_b = arquivo_terminal(writer.directory, seg_b, -2, 88)
    for t in range(5):
        assert writer.emit(evento(float(t)))
    return writer, seg_a, seg_b, archive_b


def test_arquivo_de_custodia_em_andamento_e_seus_aliases_sobrevivem(tmp_path):
    writer, seg_a, seg_b, archive_b = _duas_custodias(tmp_path)
    try:
        report = purge_journal(tmp_path, RetentionPolicy(max_age_s=1), clock=lambda: FUTURO)

        # O alias 88 aponta para a bagagem cujos eventos estavam no trecho expurgado.
        assert not (writer.directory / f"terminal-{seg_a}.sqlite").exists()
        assert (writer.directory / f"terminal-{seg_b}.sqlite").exists()
        assert archive_b.canonical(88) == -2
        assert archive_b.get(-2).state is BagState.RETIRADA_DONO
        assert archive_b.counts() == {"bags": 1, "bag_links": 1}
        assert report["archives_removed"] == 1
        assert partes(writer.directory) == ["000004.jsonl"]
        marker = json.loads((writer.directory / "retention.json").read_text("utf-8"))
        assert marker["open_segment"] == seg_b
        assert writer.emit(evento(9.0))
    finally:
        writer.close()
    rows = list(iter_journal(writer.directory, diagnostics=[]))
    assert {row["segment_id"] for row in rows} == {seg_b}


def test_arquivo_de_segmento_aberto_sobrevive_ao_limite_de_tamanho(tmp_path):
    writer, seg_a, seg_b, _ = _duas_custodias(tmp_path)
    try:
        report = purge_journal(tmp_path, RetentionPolicy(max_bytes=1), clock=lambda: FUTURO)
        assert (writer.directory / f"terminal-{seg_b}.sqlite").exists()
        assert report["limit_unmet"] is True
    finally:
        writer.close()
    # Encerrado o segmento B, o arquivo dele vira histórico e pode sair.
    purge_journal(tmp_path, RetentionPolicy(max_bytes=1), clock=lambda: FUTURO)
    assert not (writer.directory / f"terminal-{seg_b}.sqlite").exists()


def test_sidecar_sqlite_impede_remover_o_arquivo(tmp_path):
    writer, seg_a, _, _ = _duas_custodias(tmp_path)
    writer.close()
    sidecar = writer.directory / f"terminal-{seg_a}.sqlite-journal"
    sidecar.write_bytes(b"")

    report = purge_journal(tmp_path, RetentionPolicy(max_age_s=1), clock=lambda: FUTURO)

    assert (writer.directory / f"terminal-{seg_a}.sqlite").exists()
    assert report["archives_skipped"] == 1


def test_arquivo_novo_de_segmento_aberto_nao_expira_por_idade(tmp_path):
    writer, _, seg_b, _ = _duas_custodias(tmp_path)
    try:
        path = writer.directory / f"terminal-{seg_b}.sqlite"
        os.utime(path, (1.0, 1.0))
        purge_journal(tmp_path, RetentionPolicy(max_age_s=1), clock=lambda: FUTURO)
        assert path.exists()
    finally:
        writer.close()


# --- log e marcador -----------------------------------------------------------


def test_log_registra_contagem_e_intervalo_sem_conteudo(tmp_path):
    writer, seg_a, seg_b, _ = _duas_custodias(tmp_path)
    writer.close()
    envelhece(writer.directory, 1000.0)

    purge_journal(tmp_path, RetentionPolicy(max_age_s=1), clock=lambda: FUTURO)

    texto = (tmp_path / RETENTION_LOG).read_text("utf-8")
    for proibido in (str(SUBJECT), str(BAG), "operador", "payload", "evidence", seg_a, seg_b):
        assert proibido not in texto
    for linha in map(json.loads, texto.splitlines()):
        assert set(linha) == {
            "schema_version",
            "run_id",
            "phase",
            "clock_s",
            "policy",
            "clock_behind",
            "limit_unmet",
            "parts_removed",
            "archives_removed",
            "archives_skipped",
            "bytes_removed",
            "disk_bytes_before",
            "disk_bytes_after",
            "sessions",
            "archives",
            "errors",
        }
        for entrada in linha["sessions"]:
            assert set(entrada) == {
                "session_id",
                "parts_removed",
                "parts",
                "sequences",
                "mtime",
                "bytes",
                "leftover_parts",
            }
        assert set(linha["archives"]) == {"removed", "bytes", "mtime"}
    final = json.loads(texto.splitlines()[-1])
    assert final["phase"] == "completed"
    assert final["parts_removed"] == 4
    assert final["sessions"][0]["parts"] == [0, 3]
    assert final["sessions"][0]["mtime"] == [1000.0, 1300.0]
    assert final["archives"]["removed"] == 2


@pytest.mark.parametrize(
    "conteudo",
    [
        "{",
        "[]",
        '{"schema_version": 1}',
        '{"schema_version": 1, "first_part": 1, "first_sequence": 2, "open_segment": null, "x": 1}',
        '{"schema_version": 2, "first_part": 1, "first_sequence": 2, "open_segment": null}',
        '{"schema_version": 1, "first_part": 0, "first_sequence": 0, "open_segment": null}',
        '{"schema_version": 1, "first_part": true, "first_sequence": 2, "open_segment": null}',
        '{"schema_version": 1, "first_part": 3, "first_sequence": 1, "open_segment": null}',
        '{"schema_version": 1, "first_part": 1, "first_sequence": 2, "open_segment": "a b"}',
        '{"schema_version": 1, "first_part": 1, "first_part": 1, "first_sequence": 2, '
        '"open_segment": null}',
        " " * 5000,
    ],
)
def test_marcador_invalido_e_rejeitado_e_bloqueia_expurgo(tmp_path, conteudo):
    writer = sessao(tmp_path, "s1")
    (writer.directory / "retention.json").write_text(conteudo, "utf-8")
    antes = partes(writer.directory)

    with pytest.raises(JournalFormatError):
        list(iter_journal(writer.directory, diagnostics=[]))
    report = purge_journal(tmp_path, RetentionPolicy(max_age_s=1), clock=lambda: FUTURO)

    assert partes(writer.directory) == antes
    assert report["errors"] == [{"session_id": "s1", "code": "invalid_journal"}]


def test_marcador_que_nao_bate_com_a_sequencia_e_erro(tmp_path):
    writer = sessao(tmp_path, "s1")
    purge_journal(tmp_path, RetentionPolicy(max_age_s=1), clock=lambda: FUTURO)
    marker = writer.directory / "retention.json"
    data = json.loads(marker.read_text("utf-8"))
    marker.write_text(json.dumps(data | {"first_sequence": data["first_sequence"] - 1}), "utf-8")

    with pytest.raises(JournalFormatError):
        list(iter_journal(writer.directory, diagnostics=[]))


def test_sem_marcador_parte_inicial_ausente_continua_erro(tmp_path):
    writer = sessao(tmp_path, "s1")
    (writer.directory / "000000.jsonl").unlink()

    with pytest.raises(JournalFormatError):
        list(iter_journal(writer.directory, diagnostics=[]))


def test_cli_aplica_politica_e_imprime_resumo(tmp_path, capsys):
    writer = sessao(tmp_path, "s1", t0=1000.0)

    assert main([str(tmp_path), "--max-age-days", "0.0001"]) == 0

    resumo = json.loads(capsys.readouterr().out)
    assert resumo["parts_removed"] == 4
    assert partes(writer.directory) == ["000004.jsonl"]
