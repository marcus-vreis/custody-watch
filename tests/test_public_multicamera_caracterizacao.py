"""Caracterização de `public_multicamera` antes da decomposição (#83).

Trava o que `build_sample` e `read_nvidia_prefix` fazem hoje: ordem das recusas, mensagens,
arquivos gerados, conteúdo de manifesto/registro/relatório (hashes recomputados dos arquivos),
liberação da captura e do escritor. Passa no código anterior à extração.
"""

import json
import platform
from pathlib import Path

import cv2
import numpy as np
import pytest

from custody_watch import public_multicamera
from custody_watch.public_multicamera import build_sample, read_nvidia_prefix
from custody_watch.recorded_predictions import file_digest

WIDTH, HEIGHT = 1920, 1080


# --- fontes sintéticas -------------------------------------------------------------------------


def _write_mp4(path: Path, fps=30, frames=8):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (WIDTH, HEIGHT))
    assert writer.isOpened()
    for i in range(frames):
        writer.write(np.full((HEIGHT, WIDTH, 3), 20 * i, np.uint8))
    writer.release()


def _nvidia_source(root: Path, *, prefix=False, fps=("30", "30")):
    root.mkdir(parents=True)
    sensors = [
        {
            "id": f"Camera_000{n}",
            "homography": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "coordinates": {"x": 1 + n, "y": 2},
            "attributes": [
                {"name": name, "value": value}
                for name, value in [
                    ("fps", fps[n]),
                    ("frameWidth", str(WIDTH)),
                    ("frameHeight", str(HEIGHT)),
                ]
            ],
        }
        for n in range(2)
    ]
    (root / "calibration.json").write_text(json.dumps({"sensors": sensors}), encoding="utf-8")

    def row(object_id, world, boxes):
        return {
            "object type": "Person",
            "object id": object_id,
            "3d location": [*world, 0],
            "2d bounding box visible": boxes,
        }

    truth = {
        str(frame): [
            row(1, (3.0 + frame, 4.0), {"Camera_0000": [100, 200, 160, 400]}),
            row(
                2,
                (5.0, 6.0),
                {"Camera_0000": [0, 300, 40, 1079], "Camera_0001": [800, 100, 900, 500]},
            ),
            {"object type": "Forklift"},
        ]
        for frame in (0, 3)
    }
    name = "ground_truth.prefix.json.part" if prefix else "ground_truth.json"
    text = json.dumps(truth)
    (root / name).write_text(text[:-1] if prefix else text, encoding="utf-8")
    for n in range(2):
        _write_mp4(root / f"Camera_000{n}.mp4")
    return root


def _wildtrack_source(root: Path):
    for camera in (1, 2):
        intrinsic = root / "calibrations" / "intrinsic_zero" / f"intr_CVLab{camera}.xml"
        intrinsic.parent.mkdir(parents=True, exist_ok=True)
        storage = cv2.FileStorage(str(intrinsic), cv2.FILE_STORAGE_WRITE)
        storage.write("camera_matrix", np.diag([100.0, 100.0, 1.0]))
        storage.release()
        extrinsic = root / "calibrations" / "extrinsic" / f"extr_CVLab{camera}.xml"
        extrinsic.parent.mkdir(parents=True, exist_ok=True)
        extrinsic.write_text(
            "<opencv_storage><rvec>0 0 0</rvec><tvec>0 0 1000</tvec></opencv_storage>"
        )
        folder = root / "Image_subsets" / f"C{camera}"
        folder.mkdir(parents=True)
        for frame in (0, 5):
            assert cv2.imwrite(
                str(folder / f"{frame:08d}.png"), np.full((HEIGHT, WIDTH, 3), 70, np.uint8)
            )
    annotations = root / "annotations_positions"
    annotations.mkdir()
    for frame in (0, 5):
        rows = [
            {
                "personID": 7,
                "positionID": 128 + 368 * 480 + frame,
                "views": [
                    {"viewNum": 0, "xmin": 100, "ymin": 200, "xmax": 160, "ymax": 400},
                    {"viewNum": 1, "xmin": 1, "ymin": 0, "xmax": 3, "ymax": 2},
                ],
            },
            {
                "personID": 8,
                "positionID": 200 + 300 * 480,
                "views": [
                    {"viewNum": 0, "xmin": 0, "ymin": 300, "xmax": 40, "ymax": 1079},
                    {"viewNum": 1, "xmin": -1, "ymin": -1, "xmax": -1, "ymax": -1},
                ],
            },
        ]
        # Uma caixa por limite da imagem (bordas exatas) e uma logo dentro de todos eles.
        for person_id, box in zip(
            range(10, 15),
            [
                [0, 100, 50, 200],  # x1 == 0
                [100, 0, 150, 50],  # y1 == 0
                [1800, 100, 1919, 200],  # x2 == largura - 1
                [200, 500, 300, 1079],  # y2 == altura - 1 (toca a base)
                [1, 1, 1918, 1078],  # dentro: nem borda nem base
            ],
            strict=True,
        ):
            rows.append(
                {
                    "personID": person_id,
                    "positionID": 300 + person_id * 480,
                    "views": [
                        dict(zip(("xmin", "ymin", "xmax", "ymax"), box, strict=True), viewNum=0),
                        {"viewNum": 1, "xmin": -1, "ymin": -1, "xmax": -1, "ymax": -1},
                    ],
                }
            )
        (annotations / f"{frame:08d}.json").write_text(json.dumps(rows), encoding="utf-8")
    return root


def _wildtrack(tmp_path, name="out"):
    source = _wildtrack_source(tmp_path / "source")
    output = tmp_path / name
    report = build_sample("wildtrack", source, output, [0, 5], ["C1", "C2"], code_revision="rev")
    return source, output, report


def _nvidia(tmp_path, name="out", before=None, **kwargs):
    source = _nvidia_source(tmp_path / "source", **kwargs)
    if before:
        before()  # instala espiões depois que a fonte sintética foi escrita
    output = tmp_path / name
    report = build_sample(
        "nvidia",
        source,
        output,
        [0, 3],
        ["Camera_0000", "Camera_0001"],
        code_revision="rev",
        source_revision="etag-1",
    )
    return source, output, report


# --- leitura do que foi gerado -----------------------------------------------------------------


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _files(output: Path):
    return sorted(p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file())


def _approx(value):
    """Floats comparados com tolerância; o resto exato."""
    if isinstance(value, float):
        return pytest.approx(value, rel=1e-9, abs=1e-12)
    if isinstance(value, list):
        return [_approx(v) for v in value]
    if isinstance(value, dict):
        return {k: _approx(v) for k, v in value.items()}
    return value


GOLDEN = Path(__file__).parent / "fixtures" / "public_multicamera" / "golden.json"
VOLATILE = "<volatil>"


def _checked_reference(base: Path, reference: dict):
    """Confere tamanho e hash recomputados do arquivo referenciado e os substitui."""
    path = base / reference["path"]
    assert reference["size_bytes"] == path.stat().st_size
    assert reference["sha256"] == file_digest(path)
    return {**reference, "size_bytes": VOLATILE, "sha256": VOLATILE}


def _snapshot(source: Path, output: Path) -> dict:
    """Tudo que o importador grava, com hashes verificados e valores voláteis neutralizados."""
    snap = {"files": _files(output)}
    for folder in sorted(p for p in output.iterdir() if p.is_dir()):
        manifest = _json(folder / "manifest.json")
        for key in ("predictions", "config", "annotations"):
            manifest[key] = _checked_reference(folder, manifest[key])
        manifest["geometry"]["file"] = _checked_reference(folder, manifest["geometry"]["file"])
        manifest["source"]["file"] = _checked_reference(folder, manifest["source"]["file"])
        environment = manifest["producer"]["environment"]
        assert environment == {
            "importer_sha256": file_digest(Path(public_multicamera.__file__)),
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        }
        manifest["producer"]["environment"] = dict.fromkeys(environment, VOLATILE)
        snap[folder.name] = {
            "manifest": manifest,
            "calibration": _json(folder / "calibration.json"),
            "annotations": _json(folder / "annotations.json"),
            "config": _json(folder / "config.json"),
            "predictions": (folder / "predictions.jsonl").read_text(encoding="utf-8"),
        }
    registry = _json(output / "registry.json")
    for camera in registry["cameras"]:
        camera["recording"] = _checked_reference(output, camera["recording"])
    snap["registry"] = registry
    snap["projection_errors"] = _json(output / "projection-errors.json")
    validation = _json(output / "validation.json")
    assert validation["importer_sha256"] == file_digest(Path(public_multicamera.__file__))
    validation["importer_sha256"] = VOLATILE
    # Ordem por string e separador posix: iguais em Windows e Linux (#187, itens 1 e 4).
    ordered = [item["path"] for item in validation["inputs"]]
    assert ordered == sorted(ordered)
    for item in validation["inputs"]:
        assert "\\" not in item["path"]
        file = source / item["path"]
        assert item["size_bytes"] == file.stat().st_size
        assert item["sha256"] == file_digest(file)
        item.update(size_bytes=VOLATILE, sha256=VOLATILE)
    snap["validation"] = validation
    return snap


# --- saída completa ----------------------------------------------------------------------------


@pytest.mark.parametrize("dataset", ["wildtrack", "nvidia"])
def test_saida_completa_e_identica_ao_golden(tmp_path, dataset):
    source, output, report = (_wildtrack if dataset == "wildtrack" else _nvidia)(tmp_path)

    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert _snapshot(source, output) == _approx(golden[dataset])
    assert report == _json(output / "validation.json")
    assert list(report) == list(golden[dataset]["validation"])


def test_prefixo_gt_tem_precedencia_e_entra_nos_inputs(tmp_path):
    source, output, report = _nvidia(tmp_path, prefix=True)

    assert "ground_truth.prefix.json.part" in [item["path"] for item in report["inputs"]]
    assert "ground_truth.json" not in [item["path"] for item in report["inputs"]]
    assert report["cameras"][0]["observations"] == 4
    assert (source / "ground_truth.prefix.json.part").is_file()


def test_registro_importado_carrega_e_o_fim_do_recorte_e_visitado(tmp_path, monkeypatch):
    calls = []

    class SpyImages(public_multicamera.FrameImages):
        def get(self, camera_id, segment_id, frame_index):
            calls.append(("get", camera_id, segment_id, frame_index))
            return super().get(camera_id, segment_id, frame_index)

    class SpyView(public_multicamera.ReplayView):
        def snapshot(self, t):
            calls.append(("snapshot", t))
            return super().snapshot(t)

    monkeypatch.setattr(public_multicamera, "FrameImages", SpyImages)
    monkeypatch.setattr(public_multicamera, "ReplayView", SpyView)

    _wildtrack(tmp_path)

    assert calls == [
        ("get", "C1", "sample-1", 0),
        ("get", "C1", "sample-1", 1),
        ("get", "C2", "sample-1", 0),
        ("get", "C2", "sample-1", 1),
        ("snapshot", 0.5),
    ]


def test_falha_na_integracao_nao_deixa_saida_nem_temporario(tmp_path, monkeypatch):
    class Boom(public_multicamera.FrameImages):
        def get(self, *args):
            raise RuntimeError("falha de integração")

    monkeypatch.setattr(public_multicamera, "FrameImages", Boom)
    output = tmp_path / "out"

    with pytest.raises(RuntimeError, match="falha de integração"):
        build_sample(
            "wildtrack",
            _wildtrack_source(tmp_path / "source"),
            output,
            [0, 5],
            ["C1", "C2"],
            code_revision="rev",
        )

    assert not output.exists()
    assert list(tmp_path.glob(".out*")) == []


# --- recusas na ordem em que acontecem ---------------------------------------------------------


def _call(tmp_path, dataset="wildtrack", frames=(0, 5), cameras=("C1", "C2"), output=None):
    return build_sample(
        dataset,
        tmp_path / "source",
        output or tmp_path / "out",
        list(frames),
        list(cameras),
        code_revision="rev",
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dataset": "outro"}, "dataset não suportado"),
        ({"frames": [0]}, "frames: esperados ao menos dois índices"),
        ({"frames": [-1, 5]}, "frames: esperados ao menos dois índices"),
        ({"frames": [True, 5]}, "frames: esperados ao menos dois índices"),
        ({"frames": [0.0, 5]}, "frames: esperados ao menos dois índices"),
        ({"frames": [5, 0]}, "crescente e uniforme"),
        ({"frames": [3, 3]}, "crescente e uniforme"),
        ({"frames": [0, 5, 11]}, "crescente e uniforme"),
        ({"cameras": ["C1"]}, "cameras: esperadas ao menos duas câmeras distintas"),
        ({"cameras": ["C1", "C1"]}, "cameras: esperadas ao menos duas câmeras distintas"),
    ],
)
def test_recusas_de_argumentos_nao_criam_saida_nem_leem_a_fonte(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        _call(tmp_path, **kwargs)  # a fonte nem existe: nada é lido antes da recusa

    assert not (tmp_path / "out").exists()


def test_saida_existente_vem_antes_de_qualquer_outra_recusa(tmp_path):
    (tmp_path / "out").mkdir()

    with pytest.raises(ValueError, match="output já existe"):
        _call(tmp_path, dataset="outro", frames=[0], cameras=["C1"])


def test_dataset_vem_antes_de_frames_e_frames_antes_de_cameras(tmp_path):
    with pytest.raises(ValueError, match="dataset não suportado"):
        _call(tmp_path, dataset="outro", frames=[0], cameras=["C1"])
    with pytest.raises(ValueError, match="frames: esperados"):
        _call(tmp_path, frames=[0], cameras=["C1"])


def test_fps_diferentes_recusam_antes_de_criar_a_saida(tmp_path):
    source = _nvidia_source(tmp_path / "source", fps=("30", "25"))

    with pytest.raises(ValueError, match="fps diferentes exigem outro protocolo"):
        build_sample(
            "nvidia",
            source,
            tmp_path / "out",
            [0, 3],
            ["Camera_0000", "Camera_0001"],
            code_revision="rev",
        )

    assert not (tmp_path / "out").exists()


def test_camera_wildtrack_invalida_recusa_antes_de_criar_a_saida(tmp_path):
    _wildtrack_source(tmp_path / "source")

    with pytest.raises(ValueError, match="camera_id: esperado C1 a C7"):
        _call(tmp_path, cameras=["C1", "C9"])

    assert not (tmp_path / "out").exists()


def test_quadro_ou_camera_ausentes_na_fonte_nvidia_dizem_o_que_falta(tmp_path):
    source = _nvidia_source(tmp_path / "source")
    with pytest.raises(ValueError, match=r"ground_truth\.json: frame 6 ausente"):
        build_sample(
            "nvidia",
            source,
            tmp_path / "a",
            [0, 3, 6],
            ["Camera_0000", "Camera_0001"],
            code_revision="rev",
        )
    with pytest.raises(ValueError, match="sensors: câmera Camera_0009 ausente"):
        build_sample(
            "nvidia",
            source,
            tmp_path / "b",
            [0, 3],
            ["Camera_0000", "Camera_0009"],
            code_revision="rev",
        )
    assert not (tmp_path / "a").exists()
    assert not (tmp_path / "b").exists()


# --- vídeo, decoder, imagens e liberação de recursos --------------------------------------------


class _Spy:
    """Embrulha cv2.VideoCapture/VideoWriter reais, registra `release` e injeta falhas."""

    def __init__(self, real, **overrides):
        self.real, self.overrides, self.released, self.instances = real, overrides, 0, []

    def __call__(self, *args):
        spy = self
        inner = self.real(*args)

        class Wrapped:
            def __init__(self):
                self.released = False
                spy.instances.append(self)

            def isOpened(self):
                return spy.overrides.get("opened", inner.isOpened())

            def set(self, prop, value):
                self.last_set = value
                if "set" in spy.overrides:
                    return spy.overrides["set"]
                return inner.set(prop, value)

            def read(self):
                if "read_ok" in spy.overrides:
                    inner.read()
                    return spy.overrides["read_ok"], None
                return inner.read()

            def get(self, prop):
                if prop == cv2.CAP_PROP_POS_FRAMES and "position" in spy.overrides:
                    return spy.overrides["position"]
                if prop == cv2.CAP_PROP_POS_FRAMES and "offset" in spy.overrides:
                    return self.last_set + 1 + spy.overrides["offset"]
                return inner.get(prop)

            def release(self):
                self.released = True
                inner.release()

            def __getattr__(self, name):
                return getattr(inner, name)

        return Wrapped()


def _spied(monkeypatch, name, **overrides):
    spy = _Spy(getattr(cv2, name), **overrides)
    monkeypatch.setattr(cv2, name, spy)
    return spy


def _nvidia_fails(tmp_path, message, before=None, **kwargs):
    source = _nvidia_source(tmp_path / "source", **kwargs)
    if before:
        before()
    with pytest.raises(ValueError, match=message):
        build_sample(
            "nvidia",
            source,
            tmp_path / "out",
            [0, 3],
            ["Camera_0000", "Camera_0001"],
            code_revision="rev",
        )
    return source


def test_sucesso_libera_capturas_e_escritores(tmp_path, monkeypatch):
    spies = {}

    def install():
        spies["c"] = _spied(monkeypatch, "VideoCapture")
        spies["w"] = _spied(monkeypatch, "VideoWriter")

    _nvidia(tmp_path, before=install)

    captures, writers = spies["c"].instances, spies["w"].instances
    assert len(captures) >= 2 and len(writers) == 2
    assert all(item.released for item in captures + writers)


def test_video_com_fps_diferente_do_da_calibracao_recusa_e_libera_a_captura(tmp_path, monkeypatch):
    captures = _spied(monkeypatch, "VideoCapture")
    source = _nvidia_source(tmp_path / "source")
    _write_mp4(source / "Camera_0000.mp4", fps=24)

    with pytest.raises(ValueError, match="vídeo ausente ou fps diverge da calibração"):
        build_sample(
            "nvidia",
            source,
            tmp_path / "out",
            [0, 3],
            ["Camera_0000", "Camera_0001"],
            code_revision="rev",
        )

    assert [c.released for c in captures.instances] == [True]
    # Nada fica no destino nem ao lado dele: a nova tentativa não é bloqueada (#187, item 3).
    assert not (tmp_path / "out").exists()
    assert list(tmp_path.glob(".out*")) == []
    _write_mp4(source / "Camera_0000.mp4", fps=30)
    report = build_sample(
        "nvidia",
        source,
        tmp_path / "out",
        [0, 3],
        ["Camera_0000", "Camera_0001"],
        code_revision="rev",
    )
    assert (tmp_path / "out" / "validation.json").is_file()
    assert report["integration_status"] == "passed"


def test_video_ausente_recusa_com_a_mesma_mensagem(tmp_path):
    source = _nvidia_source(tmp_path / "source")
    (source / "Camera_0001.mp4").unlink()

    with pytest.raises(ValueError, match="vídeo ausente ou fps diverge da calibração"):
        build_sample(
            "nvidia",
            source,
            tmp_path / "out",
            [0, 3],
            ["Camera_0000", "Camera_0001"],
            code_revision="rev",
        )

    assert not (tmp_path / "out").exists()
    assert list(tmp_path.glob(".out*")) == []


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"set": False}, "decoder não aceitou busca por índice"),
        ({"read_ok": False}, "decoder não confirmou o quadro da anotação"),
        ({"position": 99.0}, "decoder não confirmou o quadro da anotação"),
        ({"position": float("nan")}, "índice do decoder"),
        ({"offset": 0.51}, "decoder não confirmou o quadro da anotação"),
        ({"offset": -0.51}, "decoder não confirmou o quadro da anotação"),
    ],
)
def test_falhas_do_decoder_recusam_e_liberam_captura_e_escritor(
    tmp_path, monkeypatch, overrides, message
):
    spies = {}

    def install():
        spies["c"] = _spied(monkeypatch, "VideoCapture", **overrides)
        spies["w"] = _spied(monkeypatch, "VideoWriter")

    _nvidia_fails(tmp_path, message, before=install)

    assert spies["c"].instances and all(c.released for c in spies["c"].instances)
    assert len(spies["w"].instances) == 1 and spies["w"].instances[0].released


@pytest.mark.parametrize("offset", [0.5, -0.5, 0.0])
def test_decoder_com_ate_meio_quadro_de_folga_e_aceito(tmp_path, monkeypatch, offset):
    _nvidia(tmp_path, before=lambda: _spied(monkeypatch, "VideoCapture", offset=offset))

    assert (tmp_path / "out" / "validation.json").is_file()


def test_codec_mjpg_indisponivel_recusa_e_libera_o_escritor(tmp_path, monkeypatch):
    spies = {}
    source = _nvidia_fails(
        tmp_path,
        "codec MJPG indisponível",
        before=lambda: spies.update(w=_spied(monkeypatch, "VideoWriter", opened=False)),
    )

    assert len(spies["w"].instances) == 1 and spies["w"].instances[0].released
    assert source.is_dir()


@pytest.mark.parametrize("problem", ["ausente", "dimensoes"])
def test_imagem_ausente_ou_com_dimensoes_erradas_recusa_e_libera_o_escritor(
    tmp_path, monkeypatch, problem
):
    source = _wildtrack_source(tmp_path / "source")
    image = source / "Image_subsets" / "C2" / "00000005.png"
    if problem == "ausente":
        image.unlink()
    else:
        assert cv2.imwrite(str(image), np.full((100, 100, 3), 70, np.uint8))
    writers = _spied(monkeypatch, "VideoWriter")

    with pytest.raises(ValueError, match="imagem ausente ou dimensões divergentes"):
        build_sample("wildtrack", source, tmp_path / "out", [0, 5], ["C1", "C2"], code_revision="r")

    assert len(writers.instances) == 2 and all(w.released for w in writers.instances)
    assert not (tmp_path / "out").exists()
    assert list(tmp_path.glob(".out*")) == []


# --- read_nvidia_prefix ------------------------------------------------------------------------


def _prefix(tmp_path, text, frames):
    path = tmp_path / "prefix.part"
    path.write_text(text, encoding="utf-8")
    return read_nvidia_prefix(path, frames)


@pytest.mark.parametrize("text", ["", "   \n", "[]", '"0"', "  [1]", "0: []"])
def test_prefixo_sem_objeto_json_na_abertura_e_recusado(tmp_path, text):
    with pytest.raises(ValueError, match="prefixo GT: esperado objeto JSON"):
        _prefix(tmp_path, text, [0])


def test_prefixo_aceita_espaco_inicial_e_devolve_assim_que_completa(tmp_path):
    # Para no último frame pedido: o resto (aqui, lixo) nunca é lido.
    text = ' \n\t{"0": [1], "7": [{"a": 2}], "1": [3] @@lixo não lido'

    assert _prefix(tmp_path, text, [0, 1]) == {"0": [1], "1": [3]}


def test_prefixo_ignora_frames_nao_pedidos_mesmo_que_nao_sejam_listas(tmp_path):
    text = '{"9": 5, "0": [], "8": {"x": 1}, "1": [2]}'

    assert _prefix(tmp_path, text, [0, 1]) == {"0": [], "1": [2]}


def test_prefixo_valor_pedido_precisa_ser_lista(tmp_path):
    with pytest.raises(ValueError, match="frame GT: esperada lista"):
        _prefix(tmp_path, '{"0": {"a": 1}, "1": []}', [0, 1])


def test_prefixo_duplicado_e_detectado_ate_o_ultimo_frame_pedido(tmp_path):
    with pytest.raises(ValueError, match="frame duplicado no prefixo GT"):
        _prefix(tmp_path, '{"5": [], "0": [], "5": [], "1": []}', [0, 1])
    # Duplicata depois do último frame pedido nunca é vista (devolve antes).
    assert _prefix(tmp_path, '{"0": [], "1": [], "1": []}', [0, 1]) == {"0": [], "1": []}


def test_prefixo_duplicado_de_frame_pedido_conta_mesmo_com_valor_nao_lista(tmp_path):
    with pytest.raises(ValueError, match="frame duplicado"):
        _prefix(tmp_path, '{"0": [], "0": 3, "1": []}', [0, 1])


@pytest.mark.parametrize(
    "text",
    [
        '{"0": [], "1": [',  # valor cortado
        '{"0": [], "1"',  # chave sem dois-pontos
        '{"0": [], "1":',  # dois-pontos sem valor
        '{"0": [], "1" ',  # espaço depois da chave
        '{"0": []}',  # objeto fecha antes do frame pedido
        '{"0": [], "x" "1": []}',  # separador inválido depois da chave
        '{"0": [], "1": [@]}',  # JSON inválido no meio
        '{"0": [],',  # termina em vírgula
        "{",
    ],
)
def test_prefixo_incompleto_ou_invalido_vira_incompleto(tmp_path, text):
    with pytest.raises(ValueError, match="prefixo GT incompleto para os frames solicitados"):
        _prefix(tmp_path, text, [0, 1])


def test_prefixo_json_invalido_em_chave_vira_incompleto_e_nao_jsondecodeerror(tmp_path):
    with pytest.raises(ValueError, match="incompleto"):
        _prefix(tmp_path, '{"0": [], nao-json: 1}', [0, 1])


@pytest.mark.parametrize(
    "text",
    [
        '{,, "0": [] "1": [2],}',  # vírgulas extras e falta de vírgula
        '{, "0": [], "1": [2]}',  # vírgula antes do primeiro par
        '{"0": [], , "1": [2]}',  # vírgula dupla
        '{"0": [] "1": [2]}',  # falta de vírgula
        '{"0": []; "1": [2]}',  # separador que não é vírgula
        '{1: [], "0": [], "1": [2]}',  # chave inteira, mesmo não pedida (#187, item 2)
        '{null: 1, "0": [], "1": [2]}',
    ],
)
def test_prefixo_recusa_separadores_e_chaves_que_o_json_recusaria(tmp_path, text):
    with pytest.raises(ValueError, match="prefixo GT: JSON inválido"):
        _prefix(tmp_path, text, [0, 1])


def test_prefixo_aceita_espacos_json_ao_redor_da_virgula(tmp_path):
    text = '{"0": [1]\n\t,\r\n "1": [2] ,  "2": [3]'

    assert _prefix(tmp_path, text, [0, 1, 2]) == {"0": [1], "1": [2], "2": [3]}


def test_prefixo_pedidos_vazios_devolvem_vazio_apos_o_primeiro_valor(tmp_path):
    assert _prefix(tmp_path, '{"0": [1]}', []) == {}
    with pytest.raises(ValueError, match="incompleto"):
        _prefix(tmp_path, "{}", [])


def test_prefixo_com_chave_nao_textual_nao_vira_typeerror(tmp_path):
    # Antes `{[1]: 2}` decodificava uma lista como chave e estourava TypeError ao hashear.
    with pytest.raises(ValueError, match="prefixo GT: JSON inválido"):
        _prefix(tmp_path, '{[1]: 2, "0": []}', [0])


@pytest.mark.parametrize(
    ("text", "motivo"),
    [
        ("[]", "prefixo GT: esperado objeto JSON"),
        ('{"0": [], "1": [', "prefixo GT incompleto para os frames solicitados"),
        ('{"0": [] "1": []}', "prefixo GT: JSON inválido"),
        ('{"0": [], "0": []}', "frame duplicado no prefixo GT"),
        ('{"0": 3}', "frame GT: esperada lista"),
    ],
    ids=["abertura", "incompleto", "invalido", "duplicado", "forma"],
)
def test_recusa_do_prefixo_diz_o_arquivo_uma_vez(tmp_path, text, motivo):
    with pytest.raises(ValueError) as erro:
        _prefix(tmp_path, text, [0, 1])

    recusa = str(erro.value)
    caminho = tmp_path / "prefix.part"
    assert recusa.startswith(f"{caminho}: {motivo}")
    assert recusa.count(str(caminho)) == 1


# --- destino atômico e relatório portátil (#187) -----------------------------------------------


def test_saida_so_aparece_completa_e_nao_toca_no_que_ja_existia(tmp_path, monkeypatch):
    (tmp_path / ".out.tmp").write_text("meu", encoding="utf-8")  # nome parecido, de terceiros
    (tmp_path / "outro").mkdir()
    seen = {}
    original = public_multicamera._verify_integration

    def spy(request, camera):
        seen["during"] = request.output
        assert not (tmp_path / "out").exists()  # destino só aparece no fim
        return original(request, camera)

    monkeypatch.setattr(public_multicamera, "_verify_integration", spy)

    _wildtrack(tmp_path)

    assert seen["during"].parent == tmp_path and seen["during"].name != "out"
    assert not seen["during"].exists()
    assert (tmp_path / "out" / "validation.json").is_file()
    assert (tmp_path / ".out.tmp").read_text(encoding="utf-8") == "meu"
    assert (tmp_path / "outro").is_dir()
    assert sorted(p.name for p in tmp_path.iterdir()) == [".out.tmp", "out", "outro", "source"]


def test_falha_no_meio_limpa_so_o_que_a_execucao_criou(tmp_path):
    source = _wildtrack_source(tmp_path / "source")
    (source / "Image_subsets" / "C2" / "00000005.png").unlink()
    (tmp_path / "vizinho.txt").write_text("fica", encoding="utf-8")

    with pytest.raises(ValueError, match="imagem ausente"):
        build_sample("wildtrack", source, tmp_path / "out", [0, 5], ["C1", "C2"], code_revision="r")

    assert sorted(p.name for p in tmp_path.iterdir()) == ["source", "vizinho.txt"]
    assert (source / "Image_subsets" / "C1" / "00000000.png").is_file()


def test_saida_cria_pais_ausentes(tmp_path):
    source = _wildtrack_source(tmp_path / "source")

    build_sample(
        "wildtrack", source, tmp_path / "a" / "b" / "out", [0, 5], ["C1", "C2"], code_revision="r"
    )

    assert (tmp_path / "a" / "b" / "out" / "registry.json").is_file()


def test_relatorio_novo_usa_posix_e_ordena_por_string(tmp_path):
    _, output, report = _wildtrack(tmp_path)

    paths = [item["path"] for item in report["inputs"]]
    assert paths == [item["path"] for item in _json(output / "validation.json")["inputs"]]
    assert paths == sorted(paths)
    assert not any("\\" in path for path in paths)
    # `I` (maiúsculo) vem antes de `a` por string; `sorted(Path)` no Windows invertia.
    assert paths[0].startswith("Image_subsets/")
    assert "annotations_positions/00000000.json" in paths
    assert "calibrations/extrinsic/extr_CVLab1.xml" in paths
