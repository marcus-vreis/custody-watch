"""A imagem Docker instala só o que o uv.lock fixa, com hash (#173).

Barato e sem rede: lê docker/*.txt, o Dockerfile e o uv.lock. Se alguém mudar uma
dependência no pyproject/uv.lock sem rodar `scripts/gen_docker_requirements.py`,
ou editar o Dockerfile para instalar sem hash, estes testes falham.
"""

import importlib.util
import re
import tomllib
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
DOCKER = RAIZ / "docker"
DOCKERFILE = (RAIZ / "Dockerfile").read_text(encoding="utf-8")


def _gerador():
    spec = importlib.util.spec_from_file_location(
        "gen_docker_requirements", RAIZ / "scripts" / "gen_docker_requirements.py"
    )
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


GERADOR = _gerador()


def _nome(texto: str) -> str:
    return re.sub(r"[-_.]+", "-", texto).lower()


def _le_requisitos(caminho: Path) -> list[tuple[str, str, list[str]]]:
    """(nome, versão, hashes) de cada item; ignora comentários e opções (`--index-url`)."""
    texto = caminho.read_text(encoding="utf-8").replace("\\\n", " ")
    itens = []
    for linha in texto.splitlines():
        linha = linha.strip()
        if not linha or linha.startswith(("#", "--index-url")):
            continue
        achado = re.match(r"([A-Za-z0-9_.-]+)==([^\s;]+)", linha)
        assert achado, f"linha de requisito inesperada em {caminho.name}: {linha[:60]}"
        itens.append(
            (_nome(achado[1]), achado[2], re.findall(r"--hash=sha256:([0-9a-f]{64})", linha))
        )
    return itens


@pytest.fixture(scope="module")
def lock() -> dict[str, dict]:
    pacotes = tomllib.loads((RAIZ / "uv.lock").read_text(encoding="utf-8"))["package"]
    return {_nome(p["name"]): p for p in pacotes}


@pytest.fixture(scope="module")
def versoes_do_lock() -> dict[str, dict[str, set[str]]]:
    """nome -> versão -> hashes aceitos (sdist e rodas) no uv.lock."""
    pacotes = tomllib.loads((RAIZ / "uv.lock").read_text(encoding="utf-8"))["package"]
    saida: dict[str, dict[str, set[str]]] = {}
    for p in pacotes:
        arquivos = [*p.get("wheels", []), *([p["sdist"]] if "sdist" in p else [])]
        hashes = {a["hash"].removeprefix("sha256:") for a in arquivos}
        saida.setdefault(_nome(p["name"]), {})[p["version"]] = hashes
    return saida


def _fecho_runtime(lock: dict[str, dict]) -> set[str]:
    """Nomes alcançáveis a partir das dependências do projeto, sem avaliar marcadores."""
    vistos: set[str] = set()
    fila = [_nome(d["name"]) for d in lock["custody-watch"].get("dependencies", [])]
    while fila:
        nome = fila.pop()
        if nome in vistos:
            continue
        vistos.add(nome)
        fila += [_nome(d["name"]) for d in lock[nome].get("dependencies", [])]
    return vistos


def test_requirements_cobre_o_fecho_do_lock_menos_torch_e_cuda(lock):
    esperado = {n for n in _fecho_runtime(lock) if not GERADOR.EXCLUIDOS.match(n)}

    nomes = {n for n, _, _ in _le_requisitos(DOCKER / "requirements.txt")}

    assert nomes == esperado, (
        "docker/requirements.txt fora de sincronia com o uv.lock; "
        "rode scripts/gen_docker_requirements.py. "
        f"faltam {sorted(esperado - nomes)}, sobram {sorted(nomes - esperado)}"
    )


def test_requirements_so_traz_versoes_e_hashes_do_lock(versoes_do_lock):
    for nome, versao, hashes in _le_requisitos(DOCKER / "requirements.txt"):
        assert hashes, f"{nome}=={versao} sem --hash"
        no_lock = versoes_do_lock[nome].get(versao)
        assert no_lock is not None, f"{nome}=={versao} não está no uv.lock"
        assert set(hashes) <= no_lock, f"{nome}=={versao}: hash que o uv.lock não conhece"


def test_requirements_nao_leva_torch_nem_cuda():
    nomes = {n for n, _, _ in _le_requisitos(DOCKER / "requirements.txt")}

    assert not {n for n in nomes if GERADOR.EXCLUIDOS.match(n)}


def test_lap_do_tracker_e_dependencia_declarada_travada_e_com_hash(lock):
    """O tracker do Ultralytics (`bytetrack.yaml`) importa `lap` (#216).

    Fora do lock, a imagem cai com ModuleNotFoundError sem rede ou o Ultralytics faz
    `pip install lap>=0.5.12` em tempo de execução, sem hash.
    """
    projeto = tomllib.loads((RAIZ / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    declaradas = {
        _nome(re.split(r"[<>=!~;\[\s]", d, maxsplit=1)[0]): d for d in projeto["dependencies"]
    }
    assert "ultralytics" in declaradas
    assert re.fullmatch(r"lap\s*>=\s*0\.5\.12", declaradas.get("lap", "")), declaradas.get("lap")

    assert "lap" in {_nome(d["name"]) for d in lock["custody-watch"]["dependencies"]}
    assert "lap" in lock

    requisitos = {n: (v, h) for n, v, h in _le_requisitos(DOCKER / "requirements.txt")}
    assert "lap" in requisitos, "lap fora de docker/requirements.txt"
    versao, hashes = requisitos["lap"]
    assert versao == lock["lap"]["version"]
    assert hashes


def test_lap_tem_roda_para_as_plataformas_suportadas(lock):
    """A imagem instala com PIP_ONLY_BINARY=:all:; sdist exigiria compilador."""
    assert "lap" in lock, "lap fora do uv.lock"
    rodas = [w["url"].rsplit("/", 1)[1] for w in lock["lap"].get("wheels", [])]
    for python in ("cp311", "cp312"):
        for plataforma in (r"manylinux\S*x86_64", r"win_amd64"):
            assert any(
                re.search(rf"-{python}-{python}-\S*{plataforma}\S*\.whl$", r) for r in rodas
            ), f"lap {lock['lap']['version']} sem roda {python} {plataforma}"


def test_torch_cpu_tem_a_versao_do_lock_e_um_hash_cada(lock):
    itens = _le_requisitos(DOCKER / "requirements-torch-cpu.txt")

    assert {n for n, _, _ in itens} == set(GERADOR.TORCH)
    for nome, versao, hashes in itens:
        assert versao == f"{lock[nome]['version']}+cpu", f"{nome}: versão diferente do uv.lock"
        assert len(hashes) == 1
    texto = (DOCKER / "requirements-torch-cpu.txt").read_text(encoding="utf-8")
    assert "--index-url https://download.pytorch.org/whl/cpu" in texto


def test_requirements_de_build_tem_hash_em_todo_item():
    itens = _le_requisitos(DOCKER / "requirements-build.txt")

    assert "hatchling" in {n for n, _, _ in itens}
    assert all(hashes for _, _, hashes in itens)


def _comandos_pip_install() -> list[str]:
    juntas = DOCKERFILE.replace("\\\n", " ")
    return [linha for linha in juntas.splitlines() if "pip install" in linha]


def test_dockerfile_instala_terceiros_so_com_hash():
    comandos = _comandos_pip_install()
    comandos = [c for c in " && ".join(comandos).split("&&") if "pip install" in c]

    assert comandos
    for comando in comandos:
        if "/wheels/" in comando:  # a roda do próprio projeto, construída no estágio anterior
            assert "--no-deps" in comando
            continue
        assert "--require-hashes" in comando, comando
        assert "--no-deps" in comando, comando
        assert re.search(r"-r /tmp/requirements[\w-]*\.txt", comando), comando
    assert "constraints" not in DOCKERFILE


def test_dockerfile_copia_cada_arquivo_de_requisitos_e_python_bate_com_as_rodas():
    for arquivo in sorted(DOCKER.glob("requirements*.txt")):
        assert f"docker/{arquivo.name}" in DOCKERFILE, f"{arquivo.name} não é usado no Dockerfile"
        assert f"!docker/{arquivo.name}" in (RAIZ / ".dockerignore").read_text(encoding="utf-8")
    # Os hashes de torch são de rodas cp312; outra base os deixaria sem roda compatível.
    assert re.findall(r"^FROM (\S+)", DOCKERFILE, flags=re.M) == ["python:3.12-slim"] * 2
    assert "cp312" in GERADOR.RODA_CPU


EXPORTADO = """\
anyio==4.14.2 \\
    --hash=sha256:aa
cuda-toolkit==13.0.3.0 ; sys_platform == 'linux' \\
    --hash=sha256:bb
nvidia-cudnn-cu13==9.20.0.48 ; sys_platform == 'linux' \\
    --hash=sha256:cc
nvidia-ml-py==13.610.43 \\
    --hash=sha256:33
numpy==2.5.2 ; python_full_version >= '3.12' \\
    --hash=sha256:dd \\
    --hash=sha256:ee
torch==2.13.0 \\
    --hash=sha256:ff
torchvision==0.28.0 \\
    --hash=sha256:11
triton==3.7.1 ; sys_platform == 'linux' \\
    --hash=sha256:22
"""


def test_gerador_filtra_a_pilha_cuda_e_guarda_marcador_e_hashes():
    restantes = GERADOR.filtrar(EXPORTADO)

    assert [e.split("==")[0] for e in restantes] == ["anyio", "nvidia-ml-py", "numpy"]
    assert "python_full_version >= '3.12'" in restantes[2]
    assert restantes[2].count("--hash=") == 2
    assert GERADOR.versoes(EXPORTADO) == {"torch": "2.13.0", "torchvision": "0.28.0"}


def test_gerador_acha_a_roda_cpu_x86_64_no_indice():
    pagina = (
        '<a href="/whl/cpu/torch-2.13.0%2Bcpu-cp312-cp312-manylinux_2_28_aarch64.whl#sha256='
        + "a" * 64
        + '">x</a>\n<a href="/whl/cpu/torch-2.13.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl'
        + "#sha256="
        + "b" * 64
        + '">x</a>'
    )

    assert GERADOR.hash_cpu(pagina, "torch", "2.13.0") == ("2.13.0+cpu", "b" * 64)
    with pytest.raises(SystemExit):
        GERADOR.hash_cpu(pagina, "torch", "9.9.9")
