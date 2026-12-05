"""Servidor do laboratório: assets fixos, snapshots e imagens qualificadas.

Escuta em loopback por padrão. Outro endereço (p.ex. `0.0.0.0` num container)
exige o token de `CUSTODY_WATCH_TOKEN`, pelo mesmo mecanismo do `serve`
(`acesso.py`): Bearer ou cookie de sessão em toda rota menos `/healthz`.
"""

from __future__ import annotations

import json
import socket
from collections.abc import Iterable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2

from .acesso import (
    MENSAGEM_TOKEN_FRACO,
    TOKEN_ENV,
    Sessoes,
    bearer_confere,
    cabecalho_cookie,
    cookie_de_sessao,
    token_valido,
)
from .multicamera_media import FrameImages
from .multicamera_view import ReplayView
from .servidor import (
    CURINGAS,
    DESAFIO,
    ENTRADA,
    HOST_PADRAO,
    ROTA_LIVRE,
    ROTA_SESSAO,
    cabecalhos,
    host_aceito,
    nomes_aceitos,
    so_nesta_maquina,
)

ASSETS = {
    "/": ("multicamera.html", "text/html; charset=utf-8"),
    "/assets/multicamera.css": ("multicamera.css", "text/css; charset=utf-8"),
    "/assets/multicamera.js": ("multicamera.js", "text/javascript; charset=utf-8"),
    "/assets/replay_link.js": ("replay_link.js", "text/javascript; charset=utf-8"),
    "/assets/map_positions.js": ("map_positions.js", "text/javascript; charset=utf-8"),
    "/assets/camera_inspector.js": ("camera_inspector.js", "text/javascript; charset=utf-8"),
    "/assets/camera_wall.js": ("camera_wall.js", "text/javascript; charset=utf-8"),
    "/assets/contact_review.js": ("contact_review.js", "text/javascript; charset=utf-8"),
    "/assets/contact_review_ui.js": ("contact_review_ui.js", "text/javascript; charset=utf-8"),
    "/assets/review_queue.js": ("review_queue.js", "text/javascript; charset=utf-8"),
    "/assets/review_queue_ui.js": ("review_queue_ui.js", "text/javascript; charset=utf-8"),
    "/assets/multicamera_model.js": ("multicamera_model.js", "text/javascript; charset=utf-8"),
    "/assets/multicamera_map.js": ("multicamera_map.js", "text/javascript; charset=utf-8"),
    "/assets/multicamera_cards.js": ("multicamera_cards.js", "text/javascript; charset=utf-8"),
    "/assets/multicamera_transport.js": (
        "multicamera_transport.js",
        "text/javascript; charset=utf-8",
    ),
}

CSP = "default-src 'self'; frame-ancestors 'none'; base-uri 'none'"
# O formulário de token herdado do `serve` traz script e estilo inline: só ele ganha
# 'unsafe-inline', e sem nenhum recurso externo além do POST /sessao da própria origem.
CSP_ENTRADA = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
)

# Teto do corpo descartado numa recusa de escrita; acima disso responde e fecha sem ler.
REFUSED_BODY_DRAIN_LIMIT = 256 * 1024


def _query(query: str, fields: set[str]) -> dict[str, str]:
    values = parse_qs(query, keep_blank_values=True)
    if values.keys() != fields or any(len(value) != 1 or not value[0] for value in values.values()):
        raise ValueError("parâmetros ausentes, repetidos ou desconhecidos")
    return {key: value[0] for key, value in values.items()}


def _image_fields(query: str, config: dict) -> dict[str, str]:
    provided = parse_qs(query, keep_blank_values=True)
    expected = {"camera_id", "segment_id", "frame_index"}
    if "resolution" in provided:
        expected.add("resolution")
    hashes = {"registry_sha256", "sequence_sha256"}
    if hashes & provided.keys():
        expected.update(hashes)
    fields = _query(query, expected)
    if "registry_sha256" in fields:
        camera = next((c for c in config["cameras"] if c["camera_id"] == fields["camera_id"]), None)
        if (
            fields["registry_sha256"] != config["registry_sha256"]
            or camera is None
            or fields["sequence_sha256"] != camera["sequence_sha256"]
        ):
            raise ValueError("imagem vinculada a outro cadastro ou sequência")
    return fields


class ReplayServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        view: ReplayView,
        images: FrameImages,
        *,
        port: int = 8766,
        allowed_hosts: Iterable[str] = (),
        host: str = HOST_PADRAO,
        token: str | None = None,
    ):
        """`allowed_hosts`: nomes extras que o Host pode trazer, além dos desta máquina.

        `host`: endereço de escuta. Fora desta máquina o `token` é obrigatório; com
        token, toda rota menos `/healthz` exige o token ou uma sessão trocada por ele.
        """
        if token is not None and not token_valido(token):
            raise ValueError(MENSAGEM_TOKEN_FRACO)
        if token is None and not so_nesta_maquina(host):
            raise ValueError(
                f"recusado escutar em {host} sem {TOKEN_ENV}: o laboratório não tem TLS "
                f"nem outra identificação, e qualquer um que alcance a porta veria as "
                f"câmeras. Defina a variável de ambiente {TOKEN_ENV}"
            )
        self._token = token.encode("ascii") if token is not None else None
        self.sessoes = Sessoes()
        # Validar também o intervalo da interface antes de abrir a porta.
        self.config = view.config()
        self.view = view
        self.images = images
        self._names = nomes_aceitos(host, allowed_hosts)
        self._wildcard = host.strip("[]") in CURINGAS
        if ":" in host:
            self.address_family = socket.AF_INET6
        super().__init__((host, port), _Handler)

    @property
    def requires_token(self) -> bool:
        return self._token is not None

    def accepts_host(self, authority: str | None) -> bool:
        """Barra DNS rebinding: o navegador manda o nome do atacante no Host."""
        return host_aceito(
            authority,
            self._names,
            porta=self.server_port,
            porta_padrao=80,
            qualquer_ip=self._wildcard,
        )

    def accepts_bearer(self, values: Iterable[str]) -> bool:
        return self._token is not None and bearer_confere(values, self._token)

    def accepts_cookie(self, values: Iterable[str]) -> bool:
        value = cookie_de_sessao(values)
        return value is not None and self.sessoes.valida(value)


class _Handler(BaseHTTPRequestHandler):
    server: ReplayServer
    # Prazo (s) só para ler o corpo de uma requisição recusada; não afeta as rotas GET.
    refusal_body_timeout = 2.0

    def parse_request(self) -> bool:
        """Ponto único, antes de qualquer rota e método: Host desta máquina ou 421."""
        if not super().parse_request():
            return False
        try:
            urlsplit(self.path)
        except ValueError:
            self.close_connection = True
            self._drain_refused_body()
            if self.request_version == "HTTP/0.9":
                self.request_version = "HTTP/1.0"
            self.send_error(HTTPStatus.BAD_REQUEST, "caminho invalido")
            return False
        if self.request_version == "HTTP/0.9":
            self.close_connection = True
            self._drain_refused_body()
            self.request_version = "HTTP/1.0"
            self.send_error(HTTPStatus.BAD_REQUEST, "HTTP/0.9 nao suportado")
            return False
        hosts = cabecalhos(self.headers, "Host")
        authority = hosts[0] if len(hosts) == 1 else None
        if not self.server.accepts_host(authority):
            self.close_connection = True
            self._drain_refused_body()
            self.send_error(HTTPStatus.MISDIRECTED_REQUEST, "Host nao permitido")
            return False
        if not self._authorized():
            self._refuse_unauthorized()
            return False
        return True

    def _authorized(self) -> bool:
        """Com token: Bearer em qualquer rota; cookie de sessão em todas menos a que
        cria sessão, para um cookie não se renovar sozinho. `/healthz` fica livre."""
        server = self.server
        if not server.requires_token:
            return True
        route = urlsplit(self.path).path
        if route == ROTA_LIVRE:
            return True
        if server.accepts_bearer(self.headers.get_all("Authorization") or []):
            return True
        return route != ROTA_SESSAO and server.accepts_cookie(self.headers.get_all("Cookie") or [])

    def _refuse_unauthorized(self):
        """401 sem ecoar nada do pedido; a página sem credencial vira o formulário
        do `serve`, que troca o token por cookie."""
        self.close_connection = True
        self._drain_refused_body()
        csp = CSP
        if self.command == "GET" and urlsplit(self.path).path == "/":
            kind, body, csp = "text/html; charset=utf-8", ENTRADA.encode("utf-8"), CSP_ENTRADA
        else:
            kind = "application/json; charset=utf-8"
            body = json.dumps(
                {"error": f"autenticação exigida: Authorization: Bearer com o {TOKEN_ENV}"},
                ensure_ascii=False,
            ).encode("utf-8")
        self._send(401, kind, body, extras=(("WWW-Authenticate", DESAFIO),), csp=csp)

    def _start_session(self):
        self._drain_refused_body()
        value = self.server.sessoes.cria()
        self.send_response(204)
        self.send_header("Set-Cookie", cabecalho_cookie(value, cifrado=False))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _send(self, status: int, content_type: str, data: bytes, extras=(), csp: str = CSP):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for name, value in extras:
            self.send_header(name, value)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", csp)
        try:
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            # Uma busca nova pode cancelar o fetch anterior no navegador.
            return

    def _json(self, status: int, value: dict):
        data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send(status, "application/json; charset=utf-8", data)

    def do_GET(self):
        # GET com corpo é raro, mas a conexão fecha depois da resposta: corpo não
        # lido vira RST no Windows e a resposta já enviada se perde. HEAD passa por aqui.
        self.close_connection = True
        self._drain_refused_body()
        route = urlsplit(self.path)
        try:
            if route.path in ASSETS:
                filename, content_type = ASSETS[route.path]
                self._send(
                    200, content_type, (Path(__file__).parent / "assets" / filename).read_bytes()
                )
            elif route.path == "/healthz":
                _query(route.query, set())
                self._json(200, {"status": "ok"})
            elif route.path == "/api/config":
                _query(route.query, set())
                self._json(200, self.server.config)
            elif route.path == "/api/state":
                fields = _query(route.query, {"t"})
                self._json(200, self.server.view.snapshot(float(fields["t"])))
            elif route.path == "/api/image":
                fields = _image_fields(route.query, self.server.config)
                image = self.server.images.get(
                    fields["camera_id"],
                    fields["segment_id"],
                    int(fields["frame_index"]),
                    resolution=fields.get("resolution", "preview"),
                )
                self._send(200, image.content_type, image.data)
            else:
                self._json(404, {"error": "Recurso não encontrado"})
        except (ValueError, OverflowError):
            self._json(400, {"error": "Requisição inválida ou imagem indisponível"})
        except (OSError, cv2.error):
            self._json(503, {"error": "Falha na leitura do recurso local"})

    def do_HEAD(self):
        self.do_GET()

    def _refuse_write(self):
        """Recusa escrita (501) sem aceitá-la, drenando um corpo pequeno antes de responder."""
        self.close_connection = True
        self._drain_refused_body()
        self.send_error(HTTPStatus.NOT_IMPLEMENTED, "Servidor somente leitura")

    def _drain_refused_body(self):
        # Fechar o socket com bytes não lidos faz o Windows enviar RST, e o cliente pode
        # perder a resposta de recusa. Corpo inválido, grande demais ou que não chega no
        # prazo é descartado sem leitura adicional: a resposta sai e a conexão fecha.
        announced = self.headers.get("Content-Length", "0").strip()
        if not (announced.isascii() and announced.isdigit()):
            return
        remaining = int(announced)
        if remaining == 0 or remaining > REFUSED_BODY_DRAIN_LIMIT:
            return  # sem corpo não há o que ler; não mexe no prazo da conexão
        try:
            self.connection.settimeout(self.refusal_body_timeout)
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 8192))
                if not chunk:
                    return
                remaining -= len(chunk)
        except OSError:
            return  # inclui TimeoutError: corpo anunciado que não chega

    do_PUT = do_PATCH = do_DELETE = do_OPTIONS = _refuse_write

    def do_POST(self):
        # Só o login por token escreve algo (um cookie de sessão); o Bearer já foi
        # conferido em parse_request. Qualquer outra rota segue recusada com 501.
        if self.server.requires_token and urlsplit(self.path).path == ROTA_SESSAO:
            self._start_session()
        else:
            self._refuse_write()

    def log_message(self, *_args):
        # Não registrar query strings ou caminhos das fontes na saída HTTP.
        pass
