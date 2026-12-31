// Win Chance: takes updates from the poller, hands them to visitors.
const SLUG = /^[a-z0-9-]{5,80}$/;
const MAX_BODY = 1_000_000;

const json = (body, status = 200, headers = {}) =>
  new Response(typeof body === "string" ? body : JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json; charset=utf-8", "x-content-type-options": "nosniff", ...headers },
  });

async function allowed(request, env) {
  if (!env.INGEST_SECRET) return false;
  const digest = (s) => crypto.subtle.digest("SHA-256", new TextEncoder().encode(s));
  const [a, b] = await Promise.all([digest(request.headers.get("authorization") || ""), digest("Bearer " + env.INGEST_SECRET)]);
  return crypto.subtle.timingSafeEqual(a, b);
}

async function ingest(request, env) {
  if (!(await allowed(request, env))) return json({ error: "not allowed" }, 401);
  const text = await request.text();
  if (text.length > MAX_BODY) return json({ error: "too big" }, 413);
  let body;
  try { body = JSON.parse(text); } catch { return json({ error: "not JSON" }, 400); }
  const at = body.board?.at;
  if (!/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$/.test(at || "") || !Array.isArray(body.board.matches)) return json({ error: "bad board" }, 400);
  // An update that arrives late never replaces a newer one.
  const put = env.DB.prepare(
    "INSERT INTO docs (key, body, at) VALUES (?1, ?2, ?3) ON CONFLICT(key) DO UPDATE SET body = ?2, at = ?3 WHERE excluded.at >= docs.at"
  );
  const rows = [put.bind("board", JSON.stringify(body.board), at)];
  for (const [slug, doc] of Object.entries(body.matches || {})) {
    if (!SLUG.test(slug)) return json({ error: "bad match name" }, 400);
    rows.push(put.bind("m:" + slug, JSON.stringify(doc), at));
  }
  await env.DB.batch(rows);
  return json({ ok: rows.length });
}

const read = async (env, key) => (await env.DB.prepare("SELECT body FROM docs WHERE key = ?1").bind(key).first())?.body;

async function matchPage(request, env, slug) {
  const page = await env.ASSETS.fetch(new URL("/", request.url));
  const body = SLUG.test(slug) ? await read(env, "m:" + slug) : null;
  if (!body) return new Response(page.body, { status: 404, headers: page.headers });
  const m = JSON.parse(body);
  const score = m.score && m.status !== "pre" ? ` ${m.score[0]}–${m.score[1]} ` : " v ";
  const title = `${m.home}${score}${m.away} · Win Chance`;
  const p = m.start || m.now || [];
  const text = m.status === "done"
    ? `Full time. See how the chances moved, minute by minute.`
    : `Before kickoff: ${m.home} ${Math.round(p[0])}%, draw ${Math.round(p[1])}%, ${m.away} ${Math.round(p[2])}%. Updated every minute during the match.`;
  const set = (value) => ({ element(e) { e.setAttribute("content", value); } });
  const out = new HTMLRewriter()
    .on("title", { element(e) { e.setInnerContent(title); } })
    .on('meta[property="og:title"]', set(title))
    .on('meta[property="og:description"]', set(text))
    .on('meta[name="description"]', set(text))
    .transform(page);
  return new Response(out.body, { headers: { "content-type": "text/html; charset=utf-8", "cache-control": "public, max-age=60" } });
}

export default {
  async fetch(request, env) {
    const { pathname } = new URL(request.url);
    if (pathname === "/api/ingest") return request.method === "POST" ? ingest(request, env) : json({ error: "POST only" }, 405);
    if (request.method !== "GET" && request.method !== "HEAD") return json({ error: "GET only" }, 405);
    const fresh = { "cache-control": "public, max-age=20" };
    if (pathname === "/api/board") {
      const body = await read(env, "board");
      return body ? json(body, 200, fresh) : json({ error: "nothing yet" }, 404);
    }
    const api = pathname.match(/^\/api\/match\/([^/]+)$/);
    if (api) {
      const body = SLUG.test(api[1]) ? await read(env, "m:" + api[1]) : null;
      return body ? json(body, 200, fresh) : json({ error: "no such match" }, 404);
    }
    const page = pathname.match(/^\/m\/([^/]+)\/?$/);
    if (page) return matchPage(request, env, page[1]);
    return env.ASSETS.fetch(request);
  },
};
