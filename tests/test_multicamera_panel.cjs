"use strict";
// Caracteriza `multicamera.js` real (nada reescrito aqui) sobre um DOM mínimo de `node:vm`.
// Trava o que o painel faz hoje: planta, cartões, buscas com geração/cancelamento, imagem
// histórica, inspeção congelada e posição incerta. Passa antes e depois de separar o arquivo.
const test = require("node:test"), assert = require("node:assert/strict");
const {boot, answerState, flush} = require("./helpers_multicamera_dom.cjs");

const SHA = "a".repeat(64);
const config = () => ({
  site_id: "S1", registry_sha256: SHA,
  floors: [{floor_id: "g", coordinate_frame: {origin: "Origem", x_axis: "Eixo X", y_axis: "Eixo Y"}}],
  cameras: [
    {camera_id: "C1", floor_id: "g", segment_id: "s1", position_m: [1, 1], coverage_m: [[0, 0], [4, 0], [4, 3]],
      projection_frame_id: "f", mode: "oracle", provenance: "ground_truth", media_kind: "video", clock: {uncertainty_s: null}},
    {camera_id: "C2", floor_id: "g", segment_id: "s2", position_m: null, coverage_m: null,
      projection_frame_id: null, mode: "detector", provenance: "synthetic", media_kind: "schematic", clock: {uncertainty_s: 0.5}},
    {camera_id: "C3", floor_id: "g", segment_id: "s3", position_m: [5, 2], coverage_m: null,
      projection_frame_id: "f", mode: "detector", provenance: "model", media_kind: "none", clock: {uncertainty_s: 1}},
  ],
  timeline: {start_s: 0, end_s: 10, step_s: 0.5},
});
const track = (id, cls, point, extra = {}) => ({
  track_key: {local_track_id: id, segment_id: "s1"}, cls, projected_position_m: point,
  position_status: "ground_contact_unknown", ...extra,
});
const image = (frame, extra = {}) => ({
  frame_index: frame, t: 1.5, media_t: 1.5, age_s: 0.25, url: `/img/${frame}`, historical: false, kind: "video", ...extra,
});
const state = (t = 0, frame = 3) => ({
  t,
  cameras: [
    {camera_id: "C1", floor_id: "g", segment_id: "s1", status: "observed", image: image(frame),
      tracks: [track(7, "person", [2, 1.5])], last_tracks: [track(7, "person", [2, 1.5]), track(9, "suitcase", [3, 2], {age_s: 2})]},
    {camera_id: "C2", floor_id: "g", segment_id: "s2", status: "stale", image: image(frame, {kind: "schematic"}), tracks: [], last_tracks: []},
    {camera_id: "C3", floor_id: "g", segment_id: "s3", status: "missing", image: null, tracks: [], last_tracks: []},
  ],
});
const start = async (options = {}) => {
  const panel = await boot({config: config(), ...options});
  await answerState(panel, 1, state(0));
  return panel;
};
const cards = panel => panel.el("cameras").children;
const byClass = (node, name) => node.find(n => n.className.split(" ").includes(name));
const texts = node => node.find(n => n.own !== "").map(n => n.own);
const map = panel => panel.el("map").children;

test("init monta cabeçalho, linha do tempo, primeira busca e cartões", async () => {
  const panel = await start();
  assert.deepEqual(panel.log.fetches.map(f => f.url), ["/api/config", "/api/state?t=0"]);
  assert.equal(panel.el("site").textContent, "S1 · Referenciais locais, sem identidade global");
  assert.equal(panel.el("floor").value, "g");
  assert.equal(panel.el("floor").children.length, 1);
  assert.deepEqual(["min", "max", "step"].map(k => panel.el("timeline")[k]), ["0", "10", "0.5"]);
  assert.equal(panel.el("extent").textContent, "0,00 s — 10,00 s · segundos relativos");
  assert.equal(panel.el("clock").textContent, "0,00 s");
  assert.equal(panel.el("camera-count").textContent, "3 câmeras");
  assert.equal(panel.el("selected-label").textContent, "C1 selecionada");
  assert.equal(cards(panel).length, 3);
  assert.equal(panel.el("coordinate-label").textContent, "Origem · X: Eixo X · Y: Eixo Y");
  assert.equal(panel.el("error").hidden, true);
});

test("URL escolhe câmera e instante iniciais", async () => {
  const panel = await boot({config: config(), search: "?camera=C2&t=4"});
  assert.equal(panel.log.fetches[1].url, "/api/state?t=4");
  await answerState(panel, 1, state(4));
  assert.equal(panel.el("selected-label").textContent, "C2 selecionada");
});

test("falha ao carregar a configuração mostra o erro do laboratório", async () => {
  const {build} = require("./helpers_multicamera_dom.cjs");
  const panel = build({config: config()});
  panel.run("multicamera.js");
  await flush();
  panel.log.fetches[0].resolve({ok: false, json: {}});
  await flush();
  assert.equal(panel.el("error").textContent, "Não foi possível carregar o laboratório. Verifique o servidor local.");
  assert.equal(panel.el("error").hidden, false);
});

// --- cartões -----------------------------------------------------------------------------------

test("cartão com imagem: textos, seleção, relógio e carregamento", async () => {
  const panel = await start();
  const [c1, c2, c3] = cards(panel);
  assert.equal(c1.tagName, "ARTICLE");
  assert.equal(c1.className, "camera-card accent-0 selected");
  assert.equal(c2.className, "camera-card accent-1");
  assert.equal(c1.getAttribute("aria-label"), "Câmera C1");
  const select = byClass(c1, "camera-select")[0];
  assert.deepEqual([select.id, select.type, select.getAttribute("aria-pressed"), select.getAttribute("aria-label")],
    ["select-camera-0", "button", "true", "Selecionar C1"]);
  assert.equal(byClass(c2, "camera-select")[0].getAttribute("aria-pressed"), "false");
  const status = byClass(c1, "status")[0];
  assert.deepEqual([status.textContent, status.className], ["Quadro disponível", "status observed"]);
  assert.equal(byClass(c2, "status")[0].textContent, "Sem quadro recente");
  assert.equal(byClass(c3, "status")[0].textContent, "Quadro ausente");
  const inspect = byClass(c1, "inspect-camera")[0];
  assert.deepEqual([inspect.id, inspect.textContent, inspect.disabled, inspect.getAttribute("aria-label")],
    ["inspect-camera-0", "Ampliar", false, "Ampliar C1"]);
  const lines = texts(byClass(c1, "card-foot")[0]);
  assert.deepEqual(lines, ["ORACLE / GABARITO", "Vídeo gravado · IDs locais", "Quadro 3 · 1,50 s", "Idade 0,25 s",
    "Sincronização: precisão desconhecida"]);
  assert.deepEqual(texts(byClass(c2, "card-foot")[0]), ["SINTÉTICO", "Esquema sintético · sem vídeo", "Quadro 3 · 1,50 s",
    "Idade 0,25 s", "Incerteza do relógio ±0,50 s"]);
  assert.deepEqual(texts(byClass(c3, "card-foot")[0]), ["PREDIÇÕES DO DETECTOR", "Vídeo indisponível", "Imagem ausente",
    "Sem quadro para inspecionar", "Incerteza do relógio ±1,00 s"]);
  assert.deepEqual(texts(c1.find(n => n.tagName === "DETAILS")[0]), ["Dados da câmera", "Segmento s1"]);
  assert.deepEqual(texts(c2.find(n => n.tagName === "DETAILS")[0]).slice(2),
    ["posição desconhecida · sem calibração comum · cobertura desconhecida"]);
});

test("cartão sem imagem desabilita as duas formas de abrir a inspeção", async () => {
  const panel = await start();
  const c3 = cards(panel)[2];
  assert.equal(byClass(c3, "inspect-camera")[0].disabled, true);
  const holder = byClass(c3, "camera-image")[0];
  assert.equal(holder.disabled, true);
  assert.equal(holder.getAttribute("aria-label"), "Inspecionar quadro de C3");
  assert.equal(holder.children[0].textContent, "Sem imagem neste instante");
  assert.equal(panel.log.images.length, 2);
});

test("imagem do cartão só entra se a geração ainda for a atual e o cartão estiver conectado", async () => {
  const panel = await start();
  const [first] = panel.log.images;
  assert.equal(first.src, "/img/3");
  assert.equal(first.alt, "C1 · quadro 3 · 1,50 s");
  const holder = byClass(cards(panel)[0], "camera-image")[0];
  assert.equal(holder.children[0].textContent, "Carregando imagem…");
  panel.tick(1);
  panel.el("timeline").fire("input", {target: {value: "1"}});
  await answerState(panel, 2, state(1, 4));
  first.onload();  // geração antiga e cartão já substituído
  assert.equal(holder.children.some(n => n.tagName === "IMG"), false);
  const [, , current] = panel.log.images;
  current.onload();
  const fresh = byClass(cards(panel)[0], "camera-image")[0];
  assert.equal(fresh.children[0].tagName, "IMG");
  assert.equal(fresh.children[1].hidden, true);
});

test("falha da imagem atual marca o cartão e ignora geração antiga", async () => {
  const panel = await start();
  const [first] = panel.log.images;
  const c1 = cards(panel)[0];
  first.onerror();
  assert.equal(byClass(c1, "camera-image")[0].children[0].textContent, "Falha ao carregar imagem; observações vêm do cache");
  const status = byClass(c1, "status")[0];
  assert.deepEqual([status.textContent, status.className], ["Imagem indisponível", "status unavailable"]);
  panel.el("timeline").fire("input", {target: {value: "1"}});
  await answerState(panel, 2, state(1));
  const stale = panel.log.images[0];
  const before = byClass(cards(panel)[1], "status")[0].textContent;
  stale.onerror();
  assert.equal(byClass(cards(panel)[1], "status")[0].textContent, before);
});

test("quadro histórico ganha a marca HISTÓRICO", async () => {
  const panel = await start();
  const historical = state(2);
  historical.cameras[0].image = image(1, {historical: true});
  panel.el("timeline").fire("input", {target: {value: "2"}});
  await answerState(panel, 2, historical);
  const holder = byClass(cards(panel)[0], "camera-image")[0];
  assert.deepEqual(holder.find(n => n.className === "historical").map(n => n.textContent), ["HISTÓRICO"]);
  assert.equal(byClass(cards(panel)[1], "camera-image")[0].find(n => n.className === "historical").length, 0);
});

test("selecionar pelo cartão redesenha, marca e devolve o foco", async () => {
  const panel = await start();
  byClass(cards(panel)[1], "camera-select")[0].click();
  assert.equal(panel.el("selected-label").textContent, "C2 selecionada");
  assert.equal(cards(panel)[1].className, "camera-card accent-1 selected");
  assert.equal(panel.doc.activeElement.id, "select-camera-1");
  assert.equal(panel.doc.activeElement.isConnected, true);
});

test("layout foco traz a selecionada para a frente", async () => {
  const panel = await start();
  byClass(cards(panel)[1], "camera-select")[0].click();
  panel.el("layout-focus").click();
  assert.equal(panel.el("cameras").classes.has("focus-view"), true);
  assert.equal(panel.el("layout-focus").getAttribute("aria-pressed"), "true");
  assert.equal(panel.el("layout-mosaic").getAttribute("aria-pressed"), "false");
  assert.deepEqual(cards(panel).map(c => c.getAttribute("aria-label")), ["Câmera C2", "Câmera C1", "Câmera C3"]);
  panel.el("layout-mosaic").click();
  assert.equal(panel.el("cameras").classes.has("focus-view"), false);
  assert.deepEqual(cards(panel).map(c => c.getAttribute("aria-label")), ["Câmera C1", "Câmera C2", "Câmera C3"]);
});

// --- planta ------------------------------------------------------------------------------------

const X = (v, min = -1, max = 9) => 52 + (v - min) / (max - min) * 535;
const Y = (v, min = -1, max = 7) => 365 - (v - min) / (max - min) * 315;

test("planta sem diagnóstico mostra grade, eixos, cobertura e câmeras, e esconde projeções", async () => {
  const panel = await start();
  const children = map(panel);
  assert.equal(children.length, 7 * 4 + 1 + 2);
  assert.deepEqual(children.slice(0, 4).map(n => n.tagName), ["LINE", "LINE", "TEXT", "TEXT"]);
  assert.deepEqual(children[0].attrs, {x1: String(52), y1: "50", x2: String(52), y2: "365", stroke: "#111", "stroke-width": "0.6"});
  assert.equal(children[2].textContent, "-1.0");
  assert.equal(children[3].textContent, "7.0");
  const polygon = children[28];
  assert.equal(polygon.tagName, "POLYGON");
  assert.equal(polygon.attrs.points, [[0, 0], [4, 0], [4, 3]].map(p => `${X(p[0])},${Y(p[1])}`).join(" "));
  assert.deepEqual([polygon.attrs.fill, polygon.attrs["fill-opacity"], polygon.attrs["stroke-opacity"], polygon.attrs["stroke-dasharray"]],
    ["#a0", "0.055", String(1 * 0.6), "5 4"]);
  const camera = children[29];
  assert.deepEqual([camera.tagName, camera.id, camera.attrs.role, camera.attrs.tabindex, camera.attrs.opacity, camera.attrs["aria-label"]],
    ["G", "select-map-camera-0", "button", "0", "1", "Selecionar C1 na planta"]);
  assert.deepEqual(camera.children.map(n => n.tagName), ["RECT", "PATH", "TEXT"]);
  assert.equal(camera.children[2].textContent, "C1");
  assert.equal(children[30].attrs["aria-label"], "Selecionar C3 na planta");
  assert.equal(children[30].attrs.opacity, "0.55");
  assert.equal(panel.el("position-summary").textContent,
    "1 observações atuais com posição não qualificada; 0 históricas selecionadas. Projeções ocultas. Câmeras e cobertura permanecem visíveis.");
});

test("diagnóstico desenha a posição incerta da observação atual, com rótulo e título", async () => {
  const panel = await start();
  panel.el("diagnostics").checked = true;
  panel.el("diagnostics").fire("change");
  const children = map(panel);
  assert.equal(children.length, 7 * 4 + 1 + 2 + 1);
  const group = children[31];
  assert.equal(group.attrs.opacity, "1");
  const [circle, label, title] = group.children;
  assert.equal(circle.tagName, "CIRCLE");
  assert.deepEqual([circle.attrs.cx, circle.attrs.cy, circle.attrs.r, circle.attrs["stroke-width"], circle.attrs["stroke-dasharray"], circle.attrs.fill],
    [String(X(2)), String(Y(1.5)), "6", "1.8", "3 2", "none"]);
  assert.equal(label.textContent, "C1 · #7 · ?");
  assert.deepEqual([label.attrs.x, label.attrs.y, label.attrs["text-anchor"]], [String(X(2) - 14), String(Y(1.5) - 13), "end"]);
  assert.equal(title.textContent,
    "Pessoa · C1 · #7 · ? · segmento s1 · projeção diagnóstica; contato no chão não verificado · ground_contact_unknown");
  assert.match(panel.el("position-summary").textContent, /DIAGNÓSTICO: projeções sem contato verificado com o chão\.$/);
});

test("histórico inclui só tracks antigos que não estão ativos, com idade no rótulo", async () => {
  const panel = await start();
  panel.el("diagnostics").checked = true;
  panel.el("history").checked = true;
  panel.el("history").fire("change");
  const groups = map(panel).filter(n => n.tagName === "G" && !n.id);
  assert.equal(groups.length, 2);
  const [, old] = groups;
  const [shape, label, title] = old.children;
  assert.equal(shape.tagName, "POLYGON");
  assert.equal(shape.attrs["stroke-width"], "1");
  assert.equal(shape.attrs.points, `${X(3)},${Y(2) - 7} ${X(3) + 7},${Y(2)} ${X(3)},${Y(2) + 7} ${X(3) - 7},${Y(2)}`);
  assert.equal(label.textContent, "C1 · #9 · ? · há 2,00 s");
  assert.equal(label.attrs["text-anchor"], "start");
  assert.match(title.textContent, /^Mala · C1 · #9/);
  assert.match(panel.el("position-summary").textContent, /^1 observações atuais com posição não qualificada; 1 históricas selecionadas\./);
});

test("posição inválida ou status sem diagnóstico não é desenhada", async () => {
  const panel = await start();
  panel.el("diagnostics").checked = true;
  const next = state(1);
  next.cameras[0].tracks = [track(7, "person", [2, "x"]), track(8, "person", [1, 1], {position_status: "ok"}), track(5, "person", null)];
  panel.el("timeline").fire("input", {target: {value: "1"}});
  await answerState(panel, 2, next);
  assert.equal(map(panel).filter(n => n.tagName === "G" && !n.id).length, 0);
  assert.match(panel.el("position-summary").textContent, /^3 observações atuais/);
});

test("selecionar pela planta e esmaecer as demais câmeras", async () => {
  const panel = await start();
  const group = map(panel)[30];
  group.fire("keydown", {key: "Enter"});
  assert.equal(panel.el("selected-label").textContent, "C3 selecionada");
  assert.equal(panel.doc.activeElement.id, "select-map-camera-2");
  assert.equal(map(panel)[29].attrs.opacity, "0.55");
  assert.equal(map(panel)[30].attrs.opacity, "1");
  map(panel)[29].fire("keydown", {key: "x"});
  assert.equal(panel.el("selected-label").textContent, "C3 selecionada");
  map(panel)[29].fire("keydown", {key: " "});
  assert.equal(panel.el("selected-label").textContent, "C1 selecionada");
});

test("mudança de tema redesenha só a planta", async () => {
  const panel = await start();
  const first = map(panel)[0], card = cards(panel)[0];
  panel.log.observers[0].fn();
  assert.notEqual(map(panel)[0], first);
  assert.equal(cards(panel)[0], card);
});

// --- buscas ------------------------------------------------------------------------------------

test("nova busca aborta a anterior e só a última atualiza o painel", async () => {
  const panel = await start();
  const input = value => panel.el("timeline").fire("input", {target: {value}});
  input("2"); input("3");
  assert.deepEqual(panel.log.fetches.slice(2).map(f => f.url), ["/api/state?t=2", "/api/state?t=3"]);
  assert.equal(panel.log.fetches[2].signal.aborted, true);
  assert.equal(panel.log.fetches[3].signal.aborted, false);
  await flush();
  assert.equal(panel.el("loading").textContent, "Carregando instante…");
  assert.equal(panel.el("workspace").getAttribute("aria-busy"), "true");
  await answerState(panel, 3, state(3));
  assert.equal(panel.el("clock").textContent, "3,00 s");
  assert.equal(panel.el("loading").textContent, "");
  assert.equal(panel.el("workspace").getAttribute("aria-busy"), "false");
  assert.equal(panel.el("error").hidden, true);
});

test("resposta já recebida de uma busca superada é descartada", async () => {
  const panel = await start();
  panel.el("timeline").fire("input", {target: {value: "2"}});
  panel.log.fetches[2].resolve({json: state(2)});
  panel.el("timeline").fire("input", {target: {value: "3"}});  // antes de a primeira continuar
  await flush();
  assert.equal(panel.el("clock").textContent, "0,00 s");
  assert.equal(panel.el("loading").textContent, "Carregando instante…");
  await answerState(panel, 3, state(3));
  assert.equal(panel.el("clock").textContent, "3,00 s");
});

test("instante fora do intervalo é limitado antes de buscar", async () => {
  const panel = await start();
  panel.el("timeline").fire("input", {target: {value: "99"}});
  assert.equal(panel.log.fetches[2].url, "/api/state?t=10");
  assert.equal(panel.el("timeline").value, "10");
  panel.el("reset").click();
  assert.equal(panel.log.fetches[3].url, "/api/state?t=0");
});

test("resposta com erro para a reprodução, mostra aviso e some na próxima boa", async () => {
  const panel = await start();
  panel.el("play").click();
  assert.equal(panel.el("play").textContent, "Pausar");
  panel.log.fetches.length = 2;
  panel.el("timeline").fire("input", {target: {value: "2"}});
  panel.log.fetches[2].resolve({ok: false, json: {}});
  await flush();
  assert.equal(panel.el("error").textContent, "Replay não atualizado. Verifique o servidor local e tente mover a linha de tempo.");
  assert.equal(panel.el("error").hidden, false);
  assert.equal(panel.el("play").textContent, "Reproduzir");
  assert.equal(panel.el("loading").textContent, "");
  assert.equal(panel.el("clock").textContent, "0,00 s");
  panel.el("timeline").fire("input", {target: {value: "4"}});
  await answerState(panel, 3, state(4));
  assert.equal(panel.el("error").hidden, true);
});

test("reproduzir busca a cada 250 ms na velocidade escolhida e para no fim", async () => {
  const panel = await start();
  panel.el("speed").value = "2";
  panel.el("play").click();
  assert.deepEqual([panel.el("play").textContent, panel.el("playback-state").textContent], ["Pausar", "Reproduzindo"]);
  const [timer] = panel.log.timers;
  assert.equal(timer.ms, 250);
  panel.tick(500);
  timer.fn();
  assert.equal(panel.log.fetches[2].url, "/api/state?t=1");
  panel.tick(5000);
  timer.fn();
  assert.equal(panel.log.fetches[3].url, "/api/state?t=10");
  assert.equal(timer.cleared, true);
  assert.deepEqual([panel.el("play").textContent, panel.el("playback-state").textContent], ["Reproduzir", "Pausado"]);
});

test("pausar manualmente e trocar a velocidade reinicia a reprodução", async () => {
  const panel = await start();
  panel.el("speed").value = "1";
  panel.el("play").click();
  panel.el("speed").fire("change");
  assert.equal(panel.log.timers.length, 2);
  assert.equal(panel.log.timers[0].cleared, true);
  panel.el("play").click();
  assert.equal(panel.log.timers[1].cleared, true);
  assert.equal(panel.el("play").textContent, "Reproduzir");
});

// --- inspeção ----------------------------------------------------------------------------------

const openFirst = panel => byClass(cards(panel)[0], "inspect-camera")[0].click();
const dialog = panel => panel.el("inspector");

test("abrir a inspeção congela o quadro, aborta busca em curso e preenche o modal", async () => {
  const panel = await start();
  panel.el("play").click();
  panel.el("timeline").fire("input", {target: {value: "4"}});
  const pending = panel.log.fetches[2];
  openFirst(panel);
  assert.equal(pending.signal.aborted, true);
  assert.equal(panel.el("play").textContent, "Reproduzir");
  assert.equal(panel.el("timeline").value, "0");
  assert.equal(panel.el("loading").textContent, "");
  assert.equal(dialog(panel).open, true);
  assert.equal(panel.el("inspection-title").textContent, "C1 · quadro 3");
  assert.equal(panel.el("inspection-origin").textContent, "ORACLE / GABARITO · segmento s1");
  assert.equal(panel.el("inspection-clock").textContent,
    "QUADRO OBSERVADO · imagem 1,50 s · mídia 1,50 s · idade ao abrir 0,25 s");
  assert.deepEqual([panel.el("inspection-loading").textContent, panel.el("inspection-loading").hidden], ["Carregando quadro…", false]);
  const img = panel.el("inspection-image").children[0];
  assert.equal(img.src, "/api/image?camera_id=C1&segment_id=s1&frame_index=3&resolution=source");
  assert.deepEqual([img.alt, img.hidden], ["C1 · s1 · quadro 3", true]);
  assert.deepEqual([panel.el("inspection-zoom").textContent, panel.el("inspection-out").disabled, panel.el("inspection-in").disabled],
    ["100%", true, false]);
  const contact = panel.log.reviewers.contact, queue = panel.log.reviewers.queue;
  assert.deepEqual(contact.calls.filter(c => c[0] === "open"), [["open", "C1", null]]);
  assert.deepEqual(queue.calls.at(-1), ["inspectionOpened", null]);
});

test("imagem da inspeção: sucesso revela e informa resolução; esquema é vetorial", async () => {
  const panel = await start();
  openFirst(panel);
  const img = panel.el("inspection-image").children[0];
  img.onload();
  assert.deepEqual([img.hidden, panel.el("inspection-loading").hidden], [false, true]);
  assert.equal(panel.el("inspection-resolution").textContent, "640 × 480 px · arquivo local");
  assert.deepEqual(panel.log.reviewers.contact.calls.filter(c => c[0] === "ready"), [["ready", 640, 480]]);
  assert.deepEqual(panel.log.reviewers.queue.calls.at(-1), ["imageReady", null]);
  dialog(panel).close();
  byClass(cards(panel)[1], "inspect-camera")[0].click();
  panel.el("inspection-image").children[0].onload();
  assert.equal(panel.el("inspection-resolution").textContent, "Esquema sintético vetorial · sem vídeo");
});

test("imagem da inspeção: falha mostra aviso sem trocar o quadro", async () => {
  const panel = await start();
  openFirst(panel);
  panel.el("inspection-image").children[0].onerror();
  assert.equal(panel.el("inspection-loading").textContent, "Imagem indisponível. Feche e tente novamente; o quadro não foi substituído.");
  assert.deepEqual(panel.log.reviewers.contact.calls.at(-1), ["unavailable"]);
  assert.deepEqual(panel.log.reviewers.queue.calls.at(-1), ["imageFailed", null]);
});

test("inspeção segue congelada quando chegam novos estados e ignora imagem de abertura antiga", async () => {
  const panel = await start();
  openFirst(panel);
  const first = panel.el("inspection-image").children[0];
  panel.el("timeline").fire("input", {target: {value: "5"}});
  await answerState(panel, 2, state(5, 9));
  assert.equal(panel.el("inspection-title").textContent, "C1 · quadro 3");
  assert.equal(panel.el("inspection-image").children[0], first);
  assert.equal(panel.el("clock").textContent, "5,00 s");
  byClass(cards(panel)[0], "inspect-camera")[0].click();  // reabre sobre o quadro novo
  assert.equal(panel.el("inspection-title").textContent, "C1 · quadro 9");
  const second = panel.el("inspection-image").children[0];
  assert.notEqual(second, first);
  first.onload();  // tentativa anterior: ticket desatualizado
  assert.equal(panel.log.reviewers.contact.calls.filter(c => c[0] === "ready").length, 0);
  second.onload();
  assert.equal(panel.log.reviewers.contact.calls.filter(c => c[0] === "ready").length, 1);
});

test("fechar a inspeção invalida o carregamento, limpa a imagem e devolve o foco", async () => {
  const panel = await start();
  openFirst(panel);
  const img = panel.el("inspection-image").children[0];
  dialog(panel).close();
  assert.equal(panel.el("inspection-image").children.length, 0);
  assert.equal(panel.doc.activeElement.id, "inspect-camera-0");
  assert.deepEqual(panel.log.reviewers.contact.calls.at(-1), ["close"]);
  assert.deepEqual(panel.log.reviewers.queue.calls.at(-1), ["inspectionOpened", null]);
  img.onload();
  assert.equal(panel.log.reviewers.contact.calls.filter(c => c[0] === "ready").length, 0);
  panel.el("inspection-close").click();  // já fechado: sem efeito
});

test("clicar na imagem do cartão também inspeciona; botão desabilitado não abre", async () => {
  const panel = await start();
  byClass(cards(panel)[0], "camera-image")[0].click();
  assert.equal(dialog(panel).open, true);
  dialog(panel).close();
  byClass(cards(panel)[2], "camera-image")[0].click();
  byClass(cards(panel)[2], "inspect-camera")[0].click();
  assert.equal(dialog(panel).open, false);
});

test("zoom da inspeção vai de 100% a 400%, ajusta a imagem e volta ao encaixe", async () => {
  const panel = await start();
  openFirst(panel);
  panel.el("inspection-in").click();
  assert.equal(panel.el("inspection-zoom").textContent, "150%");
  assert.equal(panel.el("inspection-image").children[0].style.width, "150%");
  assert.equal(panel.el("inspection-out").disabled, false);
  for (let i = 0; i < 6; i++) panel.el("inspection-in").click();
  assert.deepEqual([panel.el("inspection-zoom").textContent, panel.el("inspection-in").disabled], ["400%", true]);
  panel.el("inspection-viewport").scrollTop = 30;
  panel.el("inspection-fit").click();
  assert.deepEqual([panel.el("inspection-zoom").textContent, panel.el("inspection-viewport").scrollTop], ["100%", 0]);
  panel.el("inspection-out").click();
  assert.equal(panel.el("inspection-zoom").textContent, "100%");
  assert.ok(panel.log.reviewers.contact.calls.filter(c => c[0] === "zoom").length >= 8);
});

test("item da fila fecha o modal, busca o instante e abre a inspeção da câmera", async () => {
  const panel = await start();
  openFirst(panel);
  const item = {global_t: 5, camera_id: "C2"};
  const opened = panel.log.reviewers.queue.open(item, () => true);
  await flush();
  assert.equal(dialog(panel).open, false);
  assert.equal(panel.log.fetches[2].url, "/api/state?t=5");
  panel.log.fetches[2].resolve({json: state(5, 6)});
  assert.equal(await opened, true);
  assert.equal(dialog(panel).open, true);
  assert.equal(panel.el("inspection-title").textContent, "C2 · quadro 6");
  assert.equal(panel.el("selected-label").textContent, "C2 selecionada");
  assert.deepEqual(panel.log.reviewers.queue.calls.at(-1), ["inspectionOpened", item]);
  dialog(panel).close();
  assert.equal(panel.doc.activeElement.id, "inspect-camera-1");
});

test("item da fila superado antes da resposta não abre nada", async () => {
  const panel = await start();
  let current = true;
  const opened = panel.log.reviewers.queue.open({global_t: 5, camera_id: "C2"}, () => current);
  await flush();
  current = false;
  panel.log.fetches[2].resolve({json: state(5, 6)});
  assert.equal(await opened, false);
  assert.equal(dialog(panel).open, false);
});

test("item da fila com câmera ausente do estado bloqueia a revisão", async () => {
  const panel = await start();
  const opened = panel.log.reviewers.queue.open({global_t: 5, camera_id: "C9"}, () => true);
  await flush();
  panel.log.fetches[2].resolve({json: state(5)});
  await assert.rejects(opened, /Câmera da fila indisponível; revisão bloqueada\./);
});
