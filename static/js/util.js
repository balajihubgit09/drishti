// Small DOM helpers. Data is only ever inserted as text nodes — never as HTML — to prevent XSS.

/**
 * Create an element with attributes and children.
 * @param {string} tag
 * @param {Record<string, any>} [attrs]
 * @param {...(Node|string|number|null|undefined)} children
 */
export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (key.startsWith("on") && typeof value === "function") node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

/** Replace all children of a node. */
export function replace(node, ...children) {
  node.replaceChildren(...children.flat().filter((c) => c !== null && c !== undefined));
}

export const fmt = {
  int: (n) => Number(n ?? 0).toLocaleString("en-IN"),
  num: (n, d = 2) => Number(n ?? 0).toFixed(d),
  coord: (n) => Number(n).toFixed(6),
  time: (iso) => (iso ? iso.replace("T", " ").replace(/\+00:00|Z$/, "").slice(0, 19) : "—"),
};

/** Trigger a download of in-memory data. */
export function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = el("a", { href: url, download: filename });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Fetch JSON with a timeout and readable errors. */
export async function fetchJSON(url, options = {}, timeoutMs = 30000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(url, { ...options, signal: ctrl.signal });
    if (!res.ok) {
      let detail = `${res.status} ${res.statusText}`;
      try {
        const body = await res.json();
        if (typeof body.detail === "string") detail = body.detail;
        else if (Array.isArray(body.detail)) detail = body.detail.slice(0, 3).map((d) => `${(d.loc || []).join(".")}: ${d.msg}`).join("; ");
      } catch { /* non-JSON error body */ }
      throw new Error(detail);
    }
    return res;
  } finally {
    clearTimeout(timer);
  }
}

/** Load a third-party script once, with Subresource Integrity. */
const loaded = new Map();
export function loadScript(src, integrity) {
  if (!loaded.has(src)) {
    loaded.set(src, new Promise((resolve, reject) => {
      const s = el("script", { src, integrity, crossorigin: "anonymous" });
      s.onload = resolve;
      s.onerror = () => reject(new Error(`Failed to load ${src}`));
      document.head.append(s);
    }));
  }
  return loaded.get(src);
}

export const PRIORITY_COLORS = { Critical: "#b91c1c", High: "#c2410c", Medium: "#8a5a00", Low: "#15803d" };
export const CLASS_COLORS = { person: "#d62728", vehicle: "#1f5fbf", building: "#555b66", boat: "#0e8a8a" };
