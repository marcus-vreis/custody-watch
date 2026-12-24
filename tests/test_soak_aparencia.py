"""Soak com aparência sintética (#192): medida do estado de re-ID, sem mudar política.

`--appearance` só dá assinatura aos tracks de pessoa; movimento, ids e quadros são os
mesmos. A medida em bytes e a tabela por coleção são determinísticas por seed.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from custody_watch.reid import SIGNATURE_SIZE, similarity
from custody_watch.session_probe import synthetic_frames

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_aparencia", ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def soak():
    return _load("soak_session.py")


@pytest.fixture(scope="module")
def report():
    return _load("soak_appearance_report.py")


def _frames(n, seed=7):
    return list(synthetic_frames(n, seed=seed))


def test_movimento_ids_e_quadros_nao_mudam(soak):
    base = _frames(300)
    com = list(soak.with_appearance(iter(base), 7))
    assert len(com) == len(base)
    for a, b in zip(base, com, strict=True):
        assert (a.index, a.t, a.dropped, a.quiet, a.occluded) == (
            b.index,
            b.t,
            b.dropped,
            b.quiet,
            b.occluded,
        )
        assert [(d.track_id, d.cls, d.bbox) for d in a.tracked] == [
            (d.track_id, d.cls, d.bbox) for d in b.tracked
        ]


def test_so_pessoa_recebe_assinatura_e_a_que_ja_existia_fica(soak):
    base = _frames(100)
    com = list(soak.with_appearance(iter(base), 7))
    originais = {d.track_id: d.appearance for f in base for d in f.tracked if d.appearance}
    assert len(originais) == 1  # o track de um quadro por ciclo
    for frame in com:
        for det in frame.tracked:
            if det.cls == "person":
                assert det.appearance is not None
                assert len(det.appearance.signature) == SIGNATURE_SIZE
                if det.track_id in originais:
                    assert det.appearance == originais[det.track_id]
                    assert det.appearance is not originais[det.track_id]
            else:
                assert det.appearance is None


def test_assinatura_deterministica_por_seed(soak):
    def sigs(seed):
        return [
            d.appearance.signature
            for f in soak.with_appearance(iter(_frames(150, seed=seed)), seed)
            for d in f.tracked
            if d.cls == "person"
        ]

    first = sigs(7)
    assert sigs(7) == first
    assert sigs(8) != first


def test_mesma_pessoa_parece_igual_e_pessoas_distintas_nao(soak):
    por_track = {}
    for frame in soak.with_appearance(iter(_frames(250)), 7):
        for det in frame.tracked:
            if det.cls == "person" and det.track_id % 10 == 1:
                por_track.setdefault(det.track_id, []).append(det.appearance)
    a, b = list(por_track.values())[:2]
    assert min(similarity(a[0], x) for x in a) > 0.9
    assert max(similarity(a[0], x) for x in b) < 0.8
    # objetos novos por quadro, como `describe` faria
    assert a[0] is not a[1]
    assert a[0].signature is not a[1].signature


def test_deep_sizeof_conta_cada_objeto_uma_vez(soak):
    shared = tuple(float(i) + 0.5 for i in range(48))
    one = soak.deep_sizeof([shared])
    two = soak.deep_sizeof([shared, shared])
    assert two - one == sys.getsizeof([shared, shared]) - sys.getsizeof([shared])
    distinct = soak.deep_sizeof([tuple(float(i) + 0.25 for i in range(48)) for _ in range(2)])
    assert distinct > one + 48 * sys.getsizeof(0.5)


def _run(soak, monkeypatch, out, *extra):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(ROOT / "scripts" / "soak_session.py"),
            "--output",
            str(out),
            "--frames",
            "600",
            *extra,
        ],
    )
    assert soak.main() == 0
    return json.loads((out / "summary.json").read_text(encoding="utf-8"))


def test_soak_com_aparencia_carrega_amostras_e_e_deterministico(soak, monkeypatch, tmp_path):
    sem = _run(soak, monkeypatch, tmp_path / "sem")
    a = _run(soak, monkeypatch, tmp_path / "a", "--appearance")
    b = _run(soak, monkeypatch, tmp_path / "b", "--appearance")
    assert sem["appearance"] is False
    assert a["appearance"] is True
    assert a["last_snapshot"]["counts"] == b["last_snapshot"]["counts"]
    assert a["collection_bytes"] == b["collection_bytes"]
    assert (
        a["last_snapshot"]["counts"]["appearance_samples"]
        > sem["last_snapshot"]["counts"]["appearance_samples"]
    )
    # janelas com amostra pesam mais por entrada que as sem amostra
    assert (
        a["collection_bytes"]["linker_windows"]["bytes_per_entry"]
        > 10 * sem["collection_bytes"]["linker_windows"]["bytes_per_entry"]
    )
    assert "group_members" not in a["collection_bytes"]


def test_com_arquivo_janela_com_amostra_tem_teto(soak, monkeypatch, tmp_path):
    # 4000 quadros = 800 s simulados, bem além de alias_idle_s (60 s)
    def run(out, *extra):
        monkeypatch.setattr(
            sys,
            "argv",
            [str(ROOT / "scripts" / "soak_session.py"), "--output", str(out), "--frames", "4000"]
            + list(extra),
        )
        assert soak.main() == 0
        return json.loads((out / "summary.json").read_text(encoding="utf-8"))

    sem = run(tmp_path / "sem", "--archive-terminal-bags")
    com = run(tmp_path / "com", "--archive-terminal-bags", "--appearance")
    cs, cc = sem["last_snapshot"]["counts"], com["last_snapshot"]["counts"]
    assert cs["linker_windows"] < 5  # sem amostra: janelas ociosas vão ao arquivo
    # Com amostra saem sem a assinatura, até alias_idle_s + max_gap_s + max_settle_s
    # (90,5 s) depois do último uso: uma pessoa por ciclo de 20 s. Antes ficavam as 40.
    assert cc["linker_windows"] <= 5
    assert cc["linker_pending"] <= 4
    assert cc["events_total"] == cs["events_total"]


def test_relatorio_deterministico_por_seed(soak, report, monkeypatch, tmp_path):
    dirs = {}
    for aparencia in (False, True):
        for arquivo in (False, True):
            name = (
                f"{'com' if aparencia else 'sem'}_aparencia_{'com' if arquivo else 'sem'}_arquivo"
            )
            extra = (["--appearance"] if aparencia else []) + (
                ["--archive-terminal-bags"] if arquivo else []
            )
            dirs[name] = tmp_path / name
            _run(soak, monkeypatch, dirs[name], "--sample-every", "100", *extra)

    def build():
        return report.build_report(dirs, command="x", generated_utc="2026-12-04T00:00:00+00:00")

    first = build()
    assert json.dumps(first, sort_keys=True) == json.dumps(build(), sort_keys=True)
    assert set(first["cases"]) == set(report.CASES)
    table = first["cases"]["com_aparencia_com_arquivo"]["collections"]
    assert set(table) == set(report.COLLECTIONS)
    assert table["group_members"]["bytes_per_entry"] is None
    assert table["linker_windows"]["bytes_per_entry"] > 0
    assert first["seed"] == 7
