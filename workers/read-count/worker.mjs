const READ = "SELECT views FROM article_views WHERE article_id = ?";
const INCREMENT = `
  INSERT INTO article_views (article_id, views) VALUES (?, 1)
  ON CONFLICT(article_id) DO UPDATE SET views = views + 1
  RETURNING views
`;

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const origin = request.headers.get("Origin");
    const localPreview = url.hostname === "127.0.0.1" && /^http:\/\/127\.0\.0\.1:\d+$/.test(origin);
    if (!origin || (!localPreview && origin !== env.SITE_ORIGIN)) {
      return new Response(null, { status: 403 });
    }
    const headers = {
      "Access-Control-Allow-Origin": origin,
      "Cache-Control": "no-store",
      "Vary": "Origin",
    };
    const id = url.pathname.match(/^\/views\/([1-9]\d{0,14})$/)?.[1];
    const collection = url.pathname === "/views";
    if (!id && !collection) return new Response(null, { status: 404, headers });
    const allow = collection ? "GET, OPTIONS" : "GET, POST, OPTIONS";
    const { method } = request;
    if (method === "OPTIONS") {
      return new Response(null, { status: 204, headers: {
        ...headers, "Access-Control-Allow-Methods": allow,
      } });
    }
    if (method !== "GET" && (collection || method !== "POST")) {
      return new Response(null, { status: 405, headers: { ...headers, Allow: allow } });
    }
    try {
      if (collection) {
        const { results } = await env.COUNTS.prepare("SELECT article_id, views FROM article_views").all();
        return Response.json({ counts: Object.fromEntries(results.map(row => [row.article_id, row.views])) },
          { headers: { ...headers, "Cache-Control": "private, max-age=30" } });
      }
      if (method === "POST") {
        const key = request.headers.get("CF-Connecting-IP") || "unknown";
        const { success } = await env.VIEW_WRITES.limit({ key });
        if (!success) return new Response(null, { status: 429, headers });
      }
      const views = await env.COUNTS.prepare(method === "POST" ? INCREMENT : READ).bind(id).first("views");
      return Response.json({ views: views ?? 0 }, { headers });
    } catch {
      return new Response(null, { status: 503, headers });
    }
  },
};
