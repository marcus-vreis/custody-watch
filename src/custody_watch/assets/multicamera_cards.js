"use strict";

// Cartão de uma câmera no mosaico. Textos vêm de `cardFacts`; seleção, abertura da inspeção e
// a validade da geração do estado chegam por `view`, sem estado próprio.
// `view`: {index, selected, ticket, generation(), onSelect(cameraId, buttonId), onInspect(buttonId)}.

function domNode(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function buildCardHead(camera, snapshot, view) {
  const {index, selected} = view;
  const head = domNode("div", undefined, "card-head"), choose = domNode("button", undefined, "camera-select");
  choose.type = "button"; choose.id = `select-camera-${index}`; choose.setAttribute("aria-label", `Selecionar ${camera.camera_id}`);
  choose.setAttribute("aria-pressed", String(selected === camera.camera_id));
  choose.append(domNode("span", undefined, "camera-symbol"), domNode("span", camera.camera_id));
  choose.addEventListener("click", () => view.onSelect(camera.camera_id, choose.id));
  const status = domNode("span", CAMERA_STATUS_LABELS[snapshot.status], `status ${snapshot.status}`);
  const inspect = domNode("button", "Ampliar", "secondary inspect-camera");
  inspect.type = "button"; inspect.id = `inspect-camera-${index}`;
  inspect.setAttribute("aria-label", `Ampliar ${camera.camera_id}`);
  inspect.disabled = !snapshot.image;
  inspect.addEventListener("click", () => view.onInspect(inspect.id));
  head.append(choose, inspect, status);
  return {head, status, inspect};
}

// A imagem só entra se o cartão ainda estiver na tela e nenhuma busca nova tiver começado.
function loadCardImage(camera, snapshot, view, holder, placeholder, status) {
  const descriptor = snapshot.image, image = new Image();
  placeholder.textContent = "Carregando imagem…";
  image.alt = `${camera.camera_id} · quadro ${descriptor.frame_index} · ${formatSeconds(descriptor.t)}`;
  image.onload = () => {
    if (view.ticket !== view.generation() || !holder.isConnected) return;
    placeholder.hidden = true; holder.prepend(image);
  };
  image.onerror = () => {
    if (view.ticket === view.generation() && holder.isConnected) {
      placeholder.textContent = "Falha ao carregar imagem; observações vêm do cache";
      status.textContent = "Imagem indisponível"; status.className = "status unavailable";
    }
  };
  image.src = descriptor.url;
  if (descriptor.historical) holder.append(domNode("span", "HISTÓRICO", "historical"));
}

function buildCardImage(camera, snapshot, view, status, inspect) {
  const holder = domNode("button", undefined, "camera-image"), placeholder = domNode("span", "Sem imagem neste instante", "placeholder");
  holder.type = "button"; holder.disabled = !snapshot.image;
  holder.setAttribute("aria-label", `Inspecionar quadro de ${camera.camera_id}`);
  holder.addEventListener("click", () => view.onInspect(inspect.id));
  holder.append(placeholder);
  if (snapshot.image) loadCardImage(camera, snapshot, view, holder, placeholder, status);
  return holder;
}

function buildCardFoot(camera, snapshot) {
  const facts = cardFacts(camera, snapshot);
  const foot = domNode("div", undefined, "card-foot"), description = domNode("div"), clocks = domNode("div", undefined, "clock-details");
  description.append(domNode("p", facts.origin, "origin"), domNode("p", facts.media));
  clocks.append(domNode("p", facts.frame), domNode("p", facts.age), domNode("p", facts.clock));
  foot.append(description, clocks);
  return {foot, missing: facts.missing};
}

function buildCard(camera, snapshot, view) {
  const card = domNode("article", undefined, `camera-card accent-${view.index % 4}${view.selected === camera.camera_id ? " selected" : ""}`);
  card.setAttribute("aria-label", `Câmera ${camera.camera_id}`);
  const {head, status, inspect} = buildCardHead(camera, snapshot, view);
  const holder = buildCardImage(camera, snapshot, view, status, inspect);
  const {foot, missing} = buildCardFoot(camera, snapshot);
  card.append(head, holder, foot);
  const details = domNode("details", undefined, "camera-details");
  details.append(domNode("summary", "Dados da câmera"), domNode("p", `Segmento ${camera.segment_id}`));
  if (missing.length) details.append(domNode("p", missing.join(" · ")));
  card.append(details);
  return card;
}

if (typeof module !== "undefined") module.exports = {buildCard};
