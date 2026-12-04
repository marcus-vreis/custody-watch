"""Caracterização de evaluate_recording antes da decomposição (#83).

Trava o relatório inteiro (menos o fingerprint do ambiente) em cenários que
cobrem cada ramo: elegível, curto, censurado, predição sem julgamento, recusa
de P_miss, limiar infinito, várias classes e o status agregado.
"""

import json
from dataclasses import asdict

import pytest

from custody_watch.recorded_evaluation import evaluate_recording
from custody_watch.recorded_predictions import load_recording
from tests.recorded_fixture import make_recording, reference, rewrite_cache, write_json

NO_POSITIVE = "nenhum positivo mensurável desta classe"
CENSORED = "censura impede verificar o orçamento de falsos alarmes"
FA_PER_MINUTE = 1 / 0.75
MATCHED_AT_30 = {
    "annotated": 1,
    "eligible": 1,
    "short": 0,
    "censored": 0,
    "matched": 1,
    "missed": 0,
    "spurious": 0,
    "unscored_predictions": 0,
    "delays_s": [25.0],
    "false_alarms_per_minute": 0.0,
    "operating_point": {"threshold": 1.0, "p_miss": 0.0, "false_alarms": 0, "rfa": 0.0},
    "p_miss_refusal": None,
}
EMPTY_KIND = {
    "annotated": 0,
    "eligible": 0,
    "short": 0,
    "censored": 0,
    "matched": 0,
    "missed": 0,
    "spurious": 0,
    "unscored_predictions": 0,
    "delays_s": [],
    "false_alarms_per_minute": 0.0,
    "operating_point": None,
    "p_miss_refusal": NO_POSITIVE,
}


def _recording(root, events=None, kinds=None, ghost=False, **policy):
    path = make_recording(root)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if ghost:
        rows = [json.loads(line) for line in (root / "predictions.jsonl").read_text().splitlines()]
        for row in rows:
            # Bolsa fantasma: o detector a vê sempre, o gabarito nunca.
            row["detections"].append(
                {"track_id": 10, "cls": "suitcase", "bbox": [350, 150, 390, 200]}
            )
        rewrite_cache(root, rows)
        manifest = json.loads(path.read_text(encoding="utf-8"))
    if events is not None:
        write_json(root / "annotations.json", {"session": "synthetic-deposit", "events": events})
        manifest["annotations"] = reference(root / "annotations.json")
    if kinds is not None:
        manifest["evaluation"]["kinds"] = kinds
    manifest["evaluation"].update(policy)
    write_json(path, manifest)
    return load_recording(path)


def _metrics(root, **kwargs):
    report = evaluate_recording(_recording(root, **kwargs))
    return report["status"], report["metrics"]


def test_relatorio_tem_campos_e_ordem_fixos(tmp_path):
    recording = _recording(tmp_path)

    report = evaluate_recording(recording)

    assert list(report) == [
        "schema_version",
        "sequence_id",
        "mode",
        "source_kind",
        "status",
        "duration_s",
        "video_minutes",
        "frames",
        "manifest_sha256",
        "inputs",
        "source_file_verified",
        "evaluator",
        "resolved_config",
        "matching_policy",
        "score_policy",
        "metrics",
        "events",
        "annotations",
    ]
    assert report["schema_version"] == 1
    assert report["sequence_id"] == "synthetic-deposit"
    assert (report["mode"], report["source_kind"], report["status"]) == (
        "predictions",
        "synthetic",
        "ok",
    )
    assert (report["duration_s"], report["video_minutes"]) == (45.0, 0.75)
    assert report["frames"] == {"expected": 46, "observed": 46, "empty": 0, "missing": 0}
    assert report["manifest_sha256"] == recording.manifest_sha256
    assert report["inputs"] is recording.manifest
    assert report["source_file_verified"] is True
    assert list(report["evaluator"]) == [
        "python",
        "platform",
        "package_version",
        "logic_sha256",
        "code_revision",
        "working_tree_dirty",
        "libraries",
    ]
    assert report["resolved_config"] == asdict(recording.config)
    assert report["matching_policy"] == "temporal_by_kind; bag/subject identities are not scored"
    assert report["score_policy"] == "binary_event_presence; this is not queue ranking evaluation"
    assert report["metrics"] == {"bag_unattended": MATCHED_AT_30}
    assert [(e["kind"], e["t_start"]) for e in report["events"]] == [
        ("bag_appeared", 2.0),
        ("party_formed", 2.0),
        ("bag_owned", 2.0),
        ("bag_unattended", 30.0),
        ("bag_reattended", 40.0),
    ]
    assert report["annotations"] == [
        {
            "kind": "bag_unattended",
            "t": 5.0,
            "t_end": 40.0,
            "truncated": False,
            "bag": None,
            "subject": None,
            "note": "",
        }
    ]


def test_metricas_seguem_a_ordem_da_politica_e_classe_sem_anotacao_recusa(tmp_path):
    kinds = ["bag_removed_by_stranger", "bag_unattended", "bag_removed_by_owner"]

    status, metrics = _metrics(tmp_path, kinds=kinds)

    assert status == "ok"
    assert list(metrics) == kinds
    assert metrics == {
        "bag_removed_by_stranger": EMPTY_KIND,
        "bag_unattended": MATCHED_AT_30,
        "bag_removed_by_owner": EMPTY_KIND,
    }


def test_anotacao_curta_nao_e_elegivel_e_predicao_vira_espuria(tmp_path):
    status, metrics = _metrics(
        tmp_path, events=[{"kind": "bag_unattended", "t": 5.0, "t_end": 10.0}]
    )

    assert status == "no_measurable_positives"
    assert metrics["bag_unattended"] == EMPTY_KIND | {
        "annotated": 1,
        "short": 1,
        "spurious": 1,
        "false_alarms_per_minute": pytest.approx(FA_PER_MINUTE),
    }


@pytest.mark.parametrize(
    "annotation_t,unscored",
    [
        pytest.param(5.0, True, id="aberta-antes"),
        pytest.param(31.0, True, id="borda-incluida"),  # 31 - slack 1 == t_start 30
        pytest.param(31.5, False, id="borda-excluida"),
    ],
)
def test_censura_sem_elegivel_recusa_por_falta_de_positivo(tmp_path, annotation_t, unscored):
    status, metrics = _metrics(tmp_path, events=[{"kind": "bag_unattended", "t": annotation_t}])

    assert status == "no_measurable_positives"
    assert metrics["bag_unattended"] == EMPTY_KIND | {
        "annotated": 1,
        "censored": 1,
        "spurious": 0 if unscored else 1,
        "unscored_predictions": 1 if unscored else 0,
        "false_alarms_per_minute": None if unscored else pytest.approx(FA_PER_MINUTE),
    }


def test_janela_de_censura_usa_slack_before_da_politica(tmp_path):
    _, metrics = _metrics(
        tmp_path, events=[{"kind": "bag_unattended", "t": 31.5}], slack_before_s=1.5
    )

    assert metrics["bag_unattended"]["unscored_predictions"] == 1
    assert metrics["bag_unattended"]["spurious"] == 0


def test_truncado_acima_do_limiar_e_elegivel(tmp_path):
    status, metrics = _metrics(
        tmp_path,
        events=[{"kind": "bag_unattended", "t": 5.0, "t_end": 40.0, "truncated": True}],
    )

    assert status == "ok"
    assert metrics["bag_unattended"] == MATCHED_AT_30


def test_elegivel_com_predicao_sem_julgamento_recusa_por_censura(tmp_path):
    events = [
        {"kind": "bag_unattended", "t": 5.0, "t_end": 40.0},
        {"kind": "bag_unattended", "t": 20.0, "t_end": 30.0, "truncated": True},
    ]

    status, metrics = _metrics(tmp_path, events=events, ghost=True)

    assert status == "incomplete_annotation"
    assert metrics["bag_unattended"] == {
        "annotated": 2,
        "eligible": 1,
        "short": 0,
        "censored": 1,
        "matched": 1,
        "missed": 0,
        "spurious": 0,
        "unscored_predictions": 1,
        "delays_s": [25.0],
        "false_alarms_per_minute": None,
        "operating_point": None,
        "p_miss_refusal": CENSORED,
    }


def test_outras_classes_sao_sempre_elegiveis_e_limiar_infinito_vira_none(tmp_path):
    events = [
        {"kind": "bag_unattended", "t": 5.0, "t_end": 40.0},
        {"kind": "bag_removed_by_owner", "t": 40.0},
    ]

    status, metrics = _metrics(
        tmp_path, events=events, kinds=["bag_unattended", "bag_removed_by_owner"]
    )

    assert status == "ok"
    assert metrics["bag_unattended"] == MATCHED_AT_30
    assert metrics["bag_removed_by_owner"] == EMPTY_KIND | {
        "annotated": 1,
        "eligible": 1,
        "missed": 1,
        "operating_point": {"threshold": None, "p_miss": 1.0, "false_alarms": 0, "rfa": 0.0},
        "p_miss_refusal": None,
    }


@pytest.mark.parametrize(
    "target_rfa,operating_point",
    [
        pytest.param(
            0.5,
            {"threshold": None, "p_miss": 1.0, "false_alarms": 0, "rfa": 0.0},
            id="orcamento-estourado",
        ),
        pytest.param(
            2.0,
            {
                "threshold": 1.0,
                "p_miss": 0.0,
                "false_alarms": 1,
                "rfa": pytest.approx(FA_PER_MINUTE),
            },
            id="orcamento-folgado",
        ),
    ],
)
def test_espurio_entra_no_ponto_de_operacao(tmp_path, target_rfa, operating_point):
    status, metrics = _metrics(tmp_path, ghost=True, target_rfa=target_rfa)

    assert status == "ok"
    assert metrics["bag_unattended"] == MATCHED_AT_30 | {
        "spurious": 1,
        "false_alarms_per_minute": pytest.approx(FA_PER_MINUTE),
        "operating_point": operating_point,
    }


def test_status_ok_basta_uma_classe_com_ponto_de_operacao(tmp_path):
    events = [
        {"kind": "bag_unattended", "t": 5.0, "t_end": 40.0},
        {"kind": "bag_unattended", "t": 20.0, "t_end": 30.0, "truncated": True},
        {"kind": "bag_removed_by_owner", "t": 40.0},
    ]

    status, metrics = _metrics(
        tmp_path, events=events, kinds=["bag_unattended", "bag_removed_by_owner"], ghost=True
    )

    assert metrics["bag_unattended"]["operating_point"] is None
    assert metrics["bag_removed_by_owner"]["operating_point"] is not None
    assert status == "ok"


def test_avaliacao_nao_altera_a_gravacao(tmp_path):
    recording = _recording(tmp_path)
    frames, truth = recording.frames, recording.truth

    evaluate_recording(recording)

    assert recording.frames is frames
    assert recording.truth is truth
