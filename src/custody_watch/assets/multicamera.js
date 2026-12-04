"use strict";

// Orquestra o painel: estado, eventos e DOM fixo da página. Dados em `multicamera_model.js`,
// planta em `multicamera_map.js`, cartões em `multicamera_cards.js`, buscas em
// `multicamera_transport.js`.
(() => {
  const $ = id => document.getElementById(id);
  const seconds = formatSeconds;
  let config, state, selected = null, layout = "mosaic", timer;
  let inspectionScale = 1, inspectionGeneration = 0, inspectionReturnId;
  let contactReviewer, queueReviewer, transport;
  const theme = () => mapTheme(name => getComputedStyle(document.documentElement).getPropertyValue(name));
  const select = (cameraId, focusId) => { selected = cameraId; render(); document.getElementById(focusId)?.focus(); };

  function renderMap() {
    const floor = config.floors.find(f => f.floor_id === $("floor").value);
    const scene = mapScene({
      cameras: config.cameras.filter(c => c.floor_id === floor.floor_id),
      snapshots: state.cameras.filter(c => c.floor_id === floor.floor_id),
      history: $("history").checked, diagnostics: $("diagnostics").checked, position: mapPosition,
    });
    $("position-summary").textContent = scene.summary;
    drawMap($("map"), scene, {allCameras: config.cameras, selected, colors: theme(), onSelect: select});
    $("coordinate-label").textContent = `${floor.coordinate_frame.origin} · X: ${floor.coordinate_frame.x_axis} · Y: ${floor.coordinate_frame.y_axis}`;
  }

  function renderCard(camera, snapshot) {
    return buildCard(camera, snapshot, {
      index: config.cameras.findIndex(c => c.camera_id === camera.camera_id), selected, ticket: transport.generation,
      generation: () => transport.generation, onSelect: select,
      onInspect: returnId => openInspection(camera, snapshot, returnId),
    });
  }

  function render() {
    if (!state) return;
    const wall = cameraWallLayout(config.cameras,$("floor").value,selected,layout), cameras = wall.cameras;
    selected = wall.selected;
    $("camera-count").textContent = `${cameras.length} câmeras`;
    $("selected-label").textContent = selected ? `${selected} selecionada` : "Nenhuma câmera neste andar";
    $("cameras").classList.toggle("focus-view",layout === "focus");
    for (const mode of ["mosaic","focus"]) $("layout-"+mode).setAttribute("aria-pressed",String(layout === mode));
    $("cameras").replaceChildren(...cameras.map(camera => renderCard(camera, state.cameras.find(c => c.camera_id === camera.camera_id))));
    $("clock").textContent = seconds(state.t); renderMap();
  }

  function stop() {
    if (timer) clearInterval(timer);
    timer = undefined; $("play").textContent = "Reproduzir"; $("playback-state").textContent = "Pausado";
  }
  function zoomInspection(delta) {
    inspectionScale = inspectionZoom(inspectionScale, delta);
    const image = $("inspection-image").querySelector("img");
    if (image) image.style.width = `${inspectionScale * 100}%`;
    $("inspection-zoom").textContent = `${Math.round(inspectionScale * 100)}%`;
    $("inspection-out").disabled = inspectionScale <= 1;
    $("inspection-in").disabled = inspectionScale >= 4;
    contactReviewer?.zoom();
  }
  function openInspection(camera, snapshot, returnId, queueItem = null) {
    const target = inspectionTarget(camera, snapshot);
    if (!target) return;
    stop();
    transport.supersede(state.t);
    $("loading").textContent = ""; $("workspace").setAttribute("aria-busy", "false");
    render();
    inspectionReturnId = returnId;
    const ticket = ++inspectionGeneration, dialog = $("inspector"), facts = inspectionFacts(target);
    $("inspection-title").textContent = facts.title;
    $("inspection-origin").textContent = facts.origin;
    $("inspection-clock").textContent = facts.clock;
    $("inspection-loading").textContent = "Carregando quadro…";
    $("inspection-loading").hidden = false;
    $("inspection-resolution").textContent = "";
    const image = new Image();
    image.alt = facts.alt;
    image.hidden = true;
    image.onload = () => {
      if (!dialog.open || ticket !== inspectionGeneration) return;
      image.hidden = false; $("inspection-loading").hidden = true;
      $("inspection-resolution").textContent = facts.resolution ?? `${image.naturalWidth} × ${image.naturalHeight} px · arquivo local`;
      contactReviewer.ready(image.naturalWidth, image.naturalHeight);
      queueReviewer?.imageReady(queueItem);
    };
    image.onerror = () => {
      if (!dialog.open || ticket !== inspectionGeneration) return;
      $("inspection-loading").textContent = "Imagem indisponível. Feche e tente novamente; o quadro não foi substituído.";
      contactReviewer.unavailable();
      queueReviewer?.imageFailed(queueItem);
    };
    $("inspection-image").replaceChildren(image);
    contactReviewer.open(config, camera, snapshot, image, queueItem);
    inspectionScale = 1; zoomInspection(0);
    $("inspection-viewport").scrollTop = 0; $("inspection-viewport").scrollLeft = 0;
    dialog.showModal();
    queueReviewer?.inspectionOpened(queueItem);
    image.src = target.url;
  }
  async function openReviewItem(item, isCurrent) {
    stop();
    const dialog = $("inspector");
    if (dialog.open) await new Promise(resolve => {
      dialog.addEventListener("close",resolve,{once:true}); dialog.close();
    });
    if (!isCurrent()) return false;
    const next = await seek(item.global_t);
    if (!isCurrent() || !next || next !== state) return false;
    const camera = config.cameras.find(value => value.camera_id === item.camera_id);
    const snapshot = next.cameras.find(value => value.camera_id === item.camera_id);
    if (!camera || !snapshot) throw new Error("Câmera da fila indisponível; revisão bloqueada.");
    ReviewQueue.matchFrame(item,config,camera,snapshot);
    selected = camera.camera_id; $("floor").value = camera.floor_id; render();
    const returnId = `inspect-camera-${config.cameras.findIndex(value => value.camera_id === camera.camera_id)}`;
    openInspection(camera,snapshot,returnId,item);
    return true;
  }
  const seek = t => transport.seek(t);
  function start() {
    if (transport.cursor >= config.timeline.end_s) transport.cursor = config.timeline.start_s;
    const origin = transport.cursor, began = performance.now(), speed = Number($("speed").value);
    $("play").textContent = "Pausar";
    $("playback-state").textContent = "Reproduzindo";
    timer = setInterval(() => {
      const t = origin + (performance.now() - began) / 1000 * speed;
      void seek(t);
      if (t >= config.timeline.end_s) stop();
    }, 250);
  }
  async function init() {
    try {
      const response = await fetch("/api/config");
      if (!response.ok) throw new Error("Configuração indisponível");
      config = await response.json();
      transport = createReplayTransport({
        fetch: (...args) => fetch(...args), timeline: config.timeline,
        hooks: {
          cursor: t => { $("timeline").value = String(t); },
          loading: busy => {
            $("loading").textContent = busy ? "Carregando instante…" : "";
            $("workspace").setAttribute("aria-busy", String(busy));
          },
          state: next => { state = next; $("error").hidden = true; render(); },
          failed: () => {
            stop(); $("error").textContent = "Replay não atualizado. Verifique o servidor local e tente mover a linha de tempo."; $("error").hidden = false;
          },
        },
      });
      contactReviewer = new ContactReviewUI(config.registry_sha256, () => queueReviewer?.render());
      queueReviewer = new ReviewQueueUI(config,contactReviewer,openReviewItem,() => {
        if ($("inspector").open) $("inspector").close();
      });
      $("site").textContent = `${config.site_id} · Referenciais locais, sem identidade global`;
      for (const floor of config.floors) { const option = domNode("option", floor.floor_id); option.value = floor.floor_id; $("floor").append(option); }
      const target = replayTarget(window.location.search, config);
      $("floor").value = target.floor_id;
      selected = target.camera_id;
      $("timeline").min = String(config.timeline.start_s); $("timeline").max = String(config.timeline.end_s); $("timeline").step = String(config.timeline.step_s);
      $("extent").textContent = `${seconds(config.timeline.start_s)} — ${seconds(config.timeline.end_s)} · segundos relativos`;
      $("timeline").addEventListener("input", event => { stop(); void seek(Number(event.target.value)); });
      $("play").addEventListener("click", () => timer ? stop() : start());
      $("reset").addEventListener("click", () => { stop(); void seek(config.timeline.start_s); });
      $("speed").addEventListener("change", () => { if (timer) { stop(); start(); } });
      $("floor").addEventListener("change", () => { selected = config.cameras.find(c => c.floor_id === $("floor").value)?.camera_id || null; render(); });
      for (const mode of ["mosaic","focus"]) $("layout-"+mode).addEventListener("click",() => { layout = mode; render(); });
      $("history").addEventListener("change", renderMap);
      $("diagnostics").addEventListener("change", renderMap);
      $("inspection-close").addEventListener("click", () => $("inspector").close());
      $("inspector").addEventListener("close", () => {
        ++inspectionGeneration;
        contactReviewer.close();
        queueReviewer?.inspectionOpened(null);
        $("inspection-image").replaceChildren();
        document.getElementById(inspectionReturnId)?.focus();
      });
      $("inspection-in").addEventListener("click", () => zoomInspection(.5));
      $("inspection-out").addEventListener("click", () => zoomInspection(-.5));
      $("inspection-fit").addEventListener("click", () => { inspectionScale = 1; zoomInspection(0); $("inspection-viewport").scrollTop = 0; $("inspection-viewport").scrollLeft = 0; });
      await seek(target.t);
    } catch (error) { $("error").textContent = "Não foi possível carregar o laboratório. Verifique o servidor local."; $("error").hidden = false; }
  }
  // A planta lê as cores do tema ao desenhar: redesenha quando o tema muda.
  const redrawTheme = () => { if (config && state) renderMap(); };
  window.matchMedia?.("(prefers-color-scheme: dark)").addEventListener?.("change", redrawTheme);
  new MutationObserver(redrawTheme).observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});
  void init();
})();
