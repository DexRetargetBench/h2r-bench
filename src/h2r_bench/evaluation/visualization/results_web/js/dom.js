// Minimal DOM helpers; all text goes through textContent.
export const $ = (id) => document.getElementById(id);
export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "style") Object.assign(node.style, value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) if (child !== null && child !== undefined && child !== false)
    node.append(child instanceof Node ? child : String(child));
  return node;
}
// Long identifiers (e.g. OakInk2 sequence names) may wrap after "__" and "++", their natural separators.
export function breakable(text) {
  return String(text).split(/(?<=__|\+\+)/).flatMap((part, i) => (i ? [document.createElement("wbr"), part] : [part]));
}
export function options(select, entries, preferred) {
  const old = preferred ?? select.value;
  select.replaceChildren(...entries.map((entry) => {
    if (entry.group) return el("optgroup", { label: entry.group }, ...entry.options.map(([v, l]) => el("option", { value: v, text: l })));
    return el("option", { value: entry[0], text: entry[1] });
  }));
  if ([...select.options].some((o) => o.value === String(old))) select.value = old;
}
export function message(text = "", error = false) {
  $("message").textContent = text;
  $("message").className = error ? "error" : "";
}
