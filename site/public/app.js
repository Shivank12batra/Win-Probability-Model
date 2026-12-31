const main = document.getElementById("main");
const LIVE = new Set(["first", "half", "second"]);
const SVG = "http://www.w3.org/2000/svg";
const slug = location.pathname.match(/^\/m\/([^/]+)/)?.[1];
let shown = null, failed = false;

// All text goes in as text, never as HTML: names come from outside feeds.
function el(tag, props = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k === "class" ? (node.className = v) : k in node ? (node[k] = v) : node.setAttribute(k, v);
  node.append(...kids.flat().filter((k) => k !== null && k !== undefined && k !== false));
  return node;
}
function svg(tag, attrs = {}, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

/** Whole percentages that add to 100. A live match is never 0% or 100%. */
function percents(p, done) {
  if (!p) return ["–", "–", "–"];
  const whole = p.map(Math.floor);
  const order = p.map((v, i) => [v - whole[i], i]).sort((a, b) => b[0] - a[0]);
  for (let i = 0, left = 100 - whole.reduce((a, b) => a + b, 0); i < left; i++) whole[order[i % 3][1]]++;
  return whole.map((v, i) => (done ? v + "%" : p[i] < 1 ? "<1%" : p[i] > 99 ? ">99%" : v + "%"));
}
const minutesAgo = (iso) => (Date.now() - Date.parse(iso)) / 60000;
const clockTime = (iso) => new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" }).format(new Date(iso));
const dayName = (iso) => new Intl.DateTimeFormat(undefined, { weekday: "long", day: "numeric", month: "long" }).format(new Date(iso));

function state(m) {
  if (m.status === "pre") return Date.now() > Date.parse(m.kickoff) + 5 * 60000 ? "Waiting for kickoff" : clockTime(m.kickoff);
  if (m.status === "half") return "Half time";
  if (m.status === "done") return "Full time";
  if (m.status === "off") return "Postponed";
  return m.minute + "′";
}
const isOld = (m) => LIVE.has(m.status) && minutesAgo(m.updated) > 10;

function bar(m) {
  const p = m.now || [0, 0, 0], text = percents(p, m.status === "done");
  return el("div", {}, 
    el("div", { class: "bar", role: "img", "aria-label": `${m.home} ${text[0]}, draw ${text[1]}, ${m.away} ${text[2]}` },
      ["h", "d", "a"].map((c, i) => { const s = el("i", { class: c }); s.style.flexGrow = Math.max(p[i], .1); s.style.flexBasis = 0; return s; })),
    el("div", { class: "chances" }, [m.home, "Draw", m.away].map((n, i) => el("span", {}, el("b", {}, text[i]), " " + n))));
}
const reds = (n) => Array.from({ length: n || 0 }, () => el("span", { class: "red", role: "img", "aria-label": "red card" }));

function card(m, paused) {
  const live = LIVE.has(m.status), started = live || m.status === "done";
  return el("a", { class: "match" + (isOld(m) ? " old" : ""), href: "/m/" + m.slug },
    el("div", { class: "when" }, el("span", { class: live ? "on" : "" }, state(m)), live && m.xt === false && "xT missing", m.var && "VAR check", isOld(m) && "Updates stopped"),
    [0, 1].map((i) => el("div", { class: "side" }, el("span", { class: "name" }, i ? m.away : m.home, reds(m.reds?.[i])), started && el("span", {}, String(m.score[i])))),
    m.status === "off" || (paused && live) ? null : m.status === "done" ? beforeLine(m) : bar(m));
}
function beforeLine(m) {
  if (!m.start) return null;
  const t = percents(m.start);
  return el("div", { class: "small quiet" }, `Before kickoff: ${m.home} ${t[0]}, draw ${t[1]}, ${m.away} ${t[2]}`);
}

function home(b) {
  const live = b.matches.filter((m) => LIVE.has(m.status));
  const next = b.matches.filter((m) => m.status === "pre" || m.status === "off");
  const done = b.matches.filter((m) => m.status === "done").reverse();
  const out = [
    el("h1", {}, "Who’s going to win?"),
    el("p", { class: "quiet" }, "Chances for every Premier League match, updated every minute while it’s on."),
    b.paused && el("p", { class: "notice" }, "Live numbers are paused while we check something. Scores may be behind."),
  ];
  if (live.length) out.push(el("section", {}, el("h2", {}, "On now"), live.map((m) => card(m, b.paused))));
  let day = "";
  for (const m of next) {
    const d = dayName(m.kickoff);
    if (d !== day) { out.push(el("h2", {}, d)); day = d; }
    out.push(card(m));
  }
  if (done.length) out.push(el("section", {}, el("h2", {}, "Finished"), done.map((m) => card(m))));
  if (!b.matches.length) out.push(el("p", {}, "No matches coming up right now."));
  if (next.length) out.push(el("p", { class: "small quiet" }, "Kickoff times are shown in your time zone."));
  main.replaceChildren(...out.filter(Boolean));
}

// ------------------------------------------------------------------ chart
function chart(m) {
  const box = el("div", { class: "chart" });
  const pts = m.points || [];
  const draw = () => {
    const W = box.clientWidth || 340, H = Math.min(300, Math.max(220, W * .5)), L = 36, R = 44, T = 26, B = 24;
    const X = (v) => L + (v / 97) * (W - L - R), Y = (v) => T + (1 - v / 100) * (H - T - B);
    const s = svg("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `How the chances moved: ${m.home}, draw, ${m.away}. The table below has every value.` });
    for (const v of [0, 50, 100]) {
      s.append(svg("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: "var(--line)" }), svg("text", { x: L - 6, y: Y(v) + 4, "text-anchor": "end" }, v + "%"));
    }
    for (const [v, t] of [[0, "0′"], [45, "Half time"], [90, "90′"]]) s.append(svg("text", { x: X(v), y: H - 6, "text-anchor": v ? "middle" : "start" }, t));
    let lastLabel = -99, high = false;
    for (const e of m.events || []) {
      const x = X(e.x), goal = e.kind === "goal";
      high = x - lastLabel < 34 ? !high : false; lastLabel = x;
      s.append(svg("line", { x1: x, x2: x, y1: T - 4, y2: Y(0), stroke: "var(--soft)", "stroke-width": 1, "stroke-dasharray": goal ? "none" : "3 3", opacity: .6 }));
      if (goal) s.append(svg("text", { x, y: high ? 9 : 20, "text-anchor": "middle", class: "strong" }, scoreAt(m, e)));
      else s.append(svg("rect", { x: x - 4, y: high ? 0 : 10, width: 8, height: 11, rx: 2, fill: "var(--live)" }));
    }
    const colors = ["var(--home)", "var(--draw)", "var(--away)"];
    for (const i of [1, 0, 2]) {
      const d = pts.map((p, k) => `${k ? "L" : "M"}${X(p[0]).toFixed(1)} ${Y(p[i + 1]).toFixed(1)}`).join("");
      s.append(svg("path", { d, fill: "none", stroke: colors[i], "stroke-width": 2.5, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    }
    const end = pts[pts.length - 1];
    if (end) {
      // Labels at the line ends, nudged apart so they never overlap.
      const names = [m.short[0], "Draw", m.short[1]];
      const at = [0, 1, 2].map((i) => ({ i, y: Y(end[i + 1]) })).sort((a, b) => a.y - b.y);
      for (let k = 1; k < 3; k++) at[k].y = Math.max(at[k].y, at[k - 1].y + 14);
      const over = at[2].y - Y(0); if (over > 0) at.forEach((o, k) => (o.y = Math.min(o.y, Y(0) - (2 - k) * 14)));
      for (const o of at) {
        s.append(svg("circle", { cx: X(end[0]), cy: Y(end[o.i + 1]), r: 4.5, fill: colors[o.i], stroke: "var(--page)", "stroke-width": 2 }));
        s.append(svg("text", { x: X(end[0]) + 9, y: o.y + 4, class: "strong" }, names[o.i]));
      }
    }
    const cross = svg("line", { y1: T, y2: Y(0), stroke: "var(--ink)", visibility: "hidden" });
    const tip = el("div", { class: "tip", hidden: true });
    s.append(cross);
    box.replaceChildren(s, tip);
    const move = (ev) => {
      if (!pts.length) return;
      const at = ((ev.clientX - box.getBoundingClientRect().left - L) / (W - L - R)) * 97;
      const p = pts.reduce((a, b) => (Math.abs(b[0] - at) < Math.abs(a[0] - at) ? b : a));
      const t = percents(p.slice(1, 4), m.status === "done" && p === end);
      tip.replaceChildren(el("div", { class: "quiet" }, `${mark(p[0])} · ${p[4]}–${p[5]}`), ...[m.home, "Draw", m.away].map((n, i) => el("div", {}, el("b", {}, t[i]), " " + n)));
      tip.hidden = false;
      const x = X(p[0]);
      tip.style.left = Math.max(0, Math.min(W - tip.offsetWidth, x + (x > W / 2 ? -tip.offsetWidth - 10 : 10))) + "px";
      cross.setAttribute("x1", x); cross.setAttribute("x2", x); cross.setAttribute("visibility", "visible");
    };
    box.onpointermove = move; box.onpointerdown = move;
    box.onpointerleave = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); };
  };
  new ResizeObserver(draw).observe(box);
  return box;
}
const mark = (x) => (x === 0 ? "Kickoff" : x === 45 ? "Half time" : x > 90 ? "90+" + Math.ceil(x - 90) + "′" : Math.min(Math.floor(x) + 1, 90) + "′");
function scoreAt(m, e) {
  const g = [0, 0];
  for (const o of m.events) { if (o.kind === "goal") g[o.side]++; if (o === e) break; }
  return g.join("–");
}

function match(m, paused) {
  document.title = `${m.home}${m.status === "pre" ? " v " : ` ${m.score?.join("–")} `}${m.away} · Win Chance`;
  const live = LIVE.has(m.status), started = live || m.status === "done", t = percents(m.now, m.status === "done");
  const out = [
    el("div", { class: "score" },
      el("div", { class: "t" }, m.home, reds(m.reds?.[0])),
      el("div", { class: "n" }, started ? m.score.join("–") : "v"),
      el("div", { class: "t" }, m.away, reds(m.reds?.[1]))),
    el("p", { class: "center when", style: "justify-content:center" }, el("span", { class: live ? "on" : "" }, m.status === "pre" ? `${dayName(m.kickoff)}, ${clockTime(m.kickoff)}` : state(m))),
  ];
  if (paused && live) out.push(el("p", { class: "notice" }, "Live numbers are paused while we check something."));
  else if (live && minutesAgo(m.updated) > 10) out.push(el("p", { class: "notice" }, "Live updates have stopped. These numbers are out of date."));
  else if (live && minutesAgo(m.updated) > 3) out.push(el("p", { class: "notice" }, `No update for ${Math.floor(minutesAgo(m.updated))} minutes. These numbers may be behind.`));
  if (live && m.var) out.push(el("p", { class: "notice" }, "VAR check in progress. The score may change."));
  if (live && m.xt === false) out.push(el("p", { class: "notice" }, "xT missing: we can’t see passes right now, so this uses only the score, time, red cards and team strength."));
  if (m.status !== "off" && !(paused && live)) {
    if (m.status !== "done") out.push(
      el("div", { class: "big" }, [m.home, "Draw", m.away].map((n, i) => el("div", {}, el("strong", {}, t[i]), el("span", { class: "key" }, el("i", { class: "hda"[i] }), n)))), bar(m).firstChild);
    if ((m.points || []).length > 1) out.push(el("h2", {}, "How the chances moved"),
      el("div", { class: "legend" }, [m.home, "Draw", m.away].map((n, i) => el("span", {}, el("i", { class: "hda"[i] }), n))), chart(m));
  }
  const events = (m.events || []);
  if (events.length) out.push(el("h2", {}, "Goals and red cards"), el("ul", { class: "moments" }, events.map((e) =>
    el("li", {}, el("span", { class: "quiet" }, e.minute + "′"),
      el("span", {}, e.kind === "red" ? reds(1) : null, (e.kind === "red" ? " " : "") + (e.player || "Goal"), el("span", { class: "quiet" }, ` ${e.side ? m.away : m.home}${e.note ? ", " + e.note : ""}`)),
      el("b", {}, e.kind === "goal" ? scoreAt(m, e) : "")))));
  if (m.start && started) out.push(beforeLine(m));
  if ((m.points || []).length > 1) out.push(el("details", { open: document.querySelector("details")?.open || false }, el("summary", {}, "See every number"), el("div", { class: "scroll" }, el("table", {},
    el("thead", {}, el("tr", {}, ["Time", "Score", m.short[0], "Draw", m.short[1]].map((h) => el("th", {}, h)))),
    el("tbody", {}, m.points.map((p, k) => el("tr", {}, [mark(p[0]), `${p[4]}–${p[5]}`, ...percents(p.slice(1, 4), m.status === "done" && k === m.points.length - 1)].map((v) => el("td", {}, v)))))))));
  const share = el("button", { type: "button", onclick: async () => {
    try { if (navigator.share) await navigator.share({ title: document.title, url: location.href }); else { await navigator.clipboard.writeText(location.href); share.textContent = "Link copied"; } } catch {}
  } }, "Share this match");
  out.push(el("div", { class: "row" }, share, el("a", { href: "/" }, "All matches")),
    el("p", { class: "small quiet" }, `Last updated ${clockTime(m.updated)}.`));
  main.classList.toggle("old", isOld(m));
  main.replaceChildren(...out.filter(Boolean));
}

async function get(path) {
  const r = await fetch(path);
  if (r.status === 404) return null;
  if (!r.ok) throw new Error(r.status);
  return r.json();
}
async function refresh() {
  let wait = 60;
  try {
    const data = await get(slug ? "/api/match/" + slug : "/api/board");
    failed = false;
    if (!data) main.replaceChildren(el("h1", {}, slug ? "We don’t have that match" : "Nothing here yet"), el("p", {}, slug ? el("a", { href: "/" }, "See all matches") : "Check back before the next match."));
    else {
      shown = data;
      slug ? match(data, data.paused) : home(data);
      const rows = slug ? [data] : data.matches;
      const near = rows.some((m) => LIVE.has(m.status) || (m.status === "pre" && Math.abs(Date.parse(m.kickoff) - Date.now()) < 15 * 60000));
      wait = near ? 60 : 600;
      if (slug && data.status === "done") return;
    }
  } catch {
    if (shown) slug ? match(shown) : home(shown);
    else main.replaceChildren(el("h1", {}, "Can’t load the numbers"), el("p", {}, "Check your connection. We’ll keep trying."));
    failed = true;
  }
  schedule(wait);
}
// Stop asking while the tab is hidden; catch up when it comes back.
let timer, last = 0;
function schedule(s) { clearTimeout(timer); last = Date.now(); timer = setTimeout(() => (document.hidden ? null : refresh()), s * 1000); }
document.addEventListener("visibilitychange", () => { if (!document.hidden && last && Date.now() - last > 45000) refresh(); });
refresh();
