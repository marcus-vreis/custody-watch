"use strict";
// DOM mínimo, escrito à mão (sem dependência), para executar `multicamera.js` real em `node:vm`.
// Cobre só o que o painel usa; o que não é exercitado fica de fora de propósito.
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm");

const ASSETS = path.join(__dirname, "..", "src", "custody_watch", "assets");

class El {
  constructor(tag, doc) {
    this.tagName = tag.toUpperCase(); this.doc = doc; this.children = []; this.attrs = {};
    this.listeners = {}; this.parentNode = null; this.own = ""; this.className = ""; this.id = "";
    this.hidden = false; this.disabled = false; this.open = false; this.value = ""; this.checked = false;
    this.style = {}; this.scrollTop = 0; this.scrollLeft = 0; this.root = false; this.type = "";
    this.classes = new Set();
    this.classList = {toggle: (name, force) => (force ? this.classes.add(name) : this.classes.delete(name))};
  }
  get textContent() { return this.own + this.children.map(c => c.textContent).join(""); }
  set textContent(value) {
    this.release();
    this.own = String(value);
  }
  release() {
    for (const child of this.children) child.parentNode = null;
    this.children = [];
    this.own = "";
  }
  get isConnected() {
    for (let node = this; node; node = node.parentNode) if (node.root) return true;
    return false;
  }
  adopt(nodes) {
    for (const node of nodes) {
      const old = node.parentNode;
      if (old) old.children.splice(old.children.indexOf(node), 1);
      node.parentNode = this;
    }
  }
  append(...nodes) {
    this.adopt(nodes);
    this.children.push(...nodes);
  }
  prepend(...nodes) {
    this.adopt(nodes);
    this.children.unshift(...nodes);
  }
  replaceChildren(...nodes) {
    this.release();
    this.append(...nodes);
  }
  setAttribute(name, value) {
    this.attrs[name] = String(value);
    if (name === "id") this.id = String(value);
  }
  getAttribute(name) { return this.attrs[name] ?? null; }
  addEventListener(type, fn, options) {
    this.listeners[type] = this.listeners[type] || [];
    this.listeners[type].push({fn, once: options?.once === true});
  }
  fire(type, event = {}) {
    for (const item of [...(this.listeners[type] || [])]) {
      if (item.once) this.listeners[type].splice(this.listeners[type].indexOf(item), 1);
      item.fn({target: this, preventDefault() { /* sem efeito no DOM de teste */ }, ...event});
    }
  }
  click() { if (!this.disabled) this.fire("click"); }
  *walk() {
    yield this;
    for (const child of this.children) yield* child.walk();
  }
  find(predicate) { return [...this.walk()].filter(node => predicate(node)); }
  querySelector(selector) { return this.find(n => n.tagName === selector.toUpperCase() && n !== this)[0] || null; }
  focus() { this.doc.activeElement = this; }
  showModal() { this.open = true; }
  close() { if (!this.open) return; this.open = false; this.fire("close"); }
}

function build({config, states, html = fs.readFileSync(path.join(ASSETS, "multicamera.html"), "utf8")}) {
  const doc = {roots: {}, activeElement: null, html: new El("html")};
  doc.createElement = tag => new El(tag, doc);
  doc.createElementNS = (ns, tag) => new El(tag, doc);
  doc.getElementById = id => {
    if (doc.roots[id]) return doc.roots[id];
    for (const root of Object.values(doc.roots)) {
      const found = root.find(n => n.id === id || n.attrs.id === id)[0];
      if (found) return found;
    }
    return null;
  };
  doc.documentElement = doc.html;
  for (const [, id] of html.matchAll(/id="([^"]+)"/g)) {
    const el = new El(id === "map" ? "svg" : "div", doc); el.id = id; el.root = true; doc.roots[id] = el;
  }
  doc.roots.floor.tagName = "SELECT";

  const log = {fetches: [], images: [], timers: [], reviewers: {}, observers: []};
  let clock = 0;
  const fetchFn = async (url, options = {}) => {
    const call = {url, signal: options.signal, settled: false};
    log.fetches.push(call);
    return new Promise((resolve, reject) => {
      call.resolve = body => { call.settled = true; resolve({ok: body.ok !== false, json: async () => body.json}); };
      call.fail = error => { call.settled = true; reject(error); };
      if (options.signal) options.signal.addEventListener("abort", () => {
        if (call.settled) return;
        call.settled = true; reject(Object.assign(new Error("aborted"), {name: "AbortError"}));
      });
    });
  };
  class FakeImage extends El {
    constructor() { super("img", doc); this.naturalWidth = 640; this.naturalHeight = 480; this.alt = ""; log.images.push(this); }
  }
  class ContactReviewUI {
    constructor(sha, onChange) { this.sha = sha; this.calls = []; log.reviewers.contact = this; }
    zoom() { this.calls.push(["zoom"]); }
    ready(w, h) { this.calls.push(["ready", w, h]); }
    unavailable() { this.calls.push(["unavailable"]); }
    open(config_, camera, snapshot, image, item) { this.calls.push(["open", camera.camera_id, item]); }
    close() { this.calls.push(["close"]); }
  }
  class ReviewQueueUI {
    constructor(cfg, contact, open, close) { this.calls = []; this.open = open; log.reviewers.queue = this; }
    render() { /* a fila real redesenharia; aqui só registra */ }
    imageReady(i) { this.calls.push(["imageReady", i]); } imageFailed(i) { this.calls.push(["imageFailed", i]); }
    inspectionOpened(i) { this.calls.push(["inspectionOpened", i]); }
  }
  const window = {location: {search: ""}};
  const context = vm.createContext({
    document: doc, window, Image: FakeImage, fetch: fetchFn, AbortController, URLSearchParams, console,
    ContactReviewUI, ReviewQueueUI, ReviewQueue: {matchFrame() {}},
    getComputedStyle: () => ({getPropertyValue: name => ({"--mapa-grade": "#111", "--mapa-eixo": "#222", "--mapa-corpo": "#333", "--mapa-halo": "#444",
      "--camera-0": "#a0", "--camera-1": "#a1", "--camera-2": "#a2", "--camera-3": "#a3"})[name] || ""}),
    MutationObserver: class { constructor(fn) { this.fn = fn; log.observers.push(this); } observe() { /* sem mutações no DOM de teste */ } },
    performance: {now: () => clock},
    setInterval: (fn, ms) => { const timer = {fn, ms, cleared: false}; log.timers.push(timer); return timer; },
    clearInterval: timer => { timer.cleared = true; },
  });
  // Executa só os scripts do próprio repositório (assets), nunca entrada externa.
  const run = file => vm.runInContext(fs.readFileSync(path.join(ASSETS, file), "utf8"), context, {filename: file}); // NOSONAR
  // Os mesmos scripts, na mesma ordem, que `multicamera.html` carrega; os de revisão são trocados por fakes.
  const fakes = new Set(["contact_review.js", "review_queue.js", "contact_review_ui.js", "review_queue_ui.js", "multicamera.js"]);
  for (const [, file] of html.matchAll(/<script src="\/assets\/([^"]+)"/g)) if (!fakes.has(file)) run(file);
  const answers = {config, states};
  return {doc, window, log, context, run, el: id => doc.getElementById(id), answers, tick: ms => { clock += ms; },
    pending: () => log.fetches.filter(f => !f.settled)};
}

const flush = () => new Promise(resolve => setImmediate(resolve));

// Carrega o painel real e responde `/api/config` e o primeiro `/api/state`.
async function boot(options) {
  const panel = build(options);
  panel.window.location.search = options.search || "";
  panel.run(options.script || "multicamera.js");
  await flush();
  panel.log.fetches[0].resolve({json: options.config});
  await flush();
  return panel;
}

async function answerState(panel, index, state) {
  panel.log.fetches[index].resolve({json: state});
  await flush();
}

module.exports = {boot, build, answerState, flush, El};
