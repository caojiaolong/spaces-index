import assert from "node:assert/strict";
import test from "node:test";
import worker from "../workers/read-count/worker.mjs";

const origin = "https://caojiaolong.github.io";
const url = "https://worker.example/views/12024";
const request = (method, source = origin, address = url) =>
  new Request(address, { method, headers: { Origin: source } });

test("counts writes per article and returns the total", async () => {
  const stored = new Map();
  const env = {
    SITE_ORIGIN: origin,
    VIEW_WRITES: { limit: async () => ({ success: true }) },
    COUNTS: {
      prepare: sql => ({
        bind: id => ({
          async first(column) {
            assert.equal(column, "views");
            if (sql.includes("INSERT")) {
              assert.match(sql, /ON CONFLICT\(article_id\) DO UPDATE SET views = views \+ 1/);
              stored.set(id, (stored.get(id) ?? 0) + 1);
            }
            return stored.get(id);
          },
        }),
      }),
    },
  };
  for (const [method, expected] of [["GET", 0], ["POST", 1], ["GET", 1], ["POST", 2]]) {
    const response = await worker.fetch(request(method), env);
    assert.equal(response.status, 200);
    assert.equal(response.headers.get("Access-Control-Allow-Origin"), origin);
    assert.equal(response.headers.get("Cache-Control"), "no-store");
    assert.deepEqual(await response.json(), { views: expected });
  }
  assert.deepEqual(await (await worker.fetch(request("GET", origin, url.replace("12024", "9119")), env)).json(),
    { views: 0 });
});

test("invalid paths, foreign origins and rate-limited writes never touch D1", async () => {
  const env = { SITE_ORIGIN: origin, VIEW_WRITES: { limit: async () => ({ success: false }) } };
  assert.equal((await worker.fetch(request("POST", "https://other.example"), env)).status, 403);
  assert.equal((await worker.fetch(request("POST", undefined, url + "x"), env)).status, 404);
  assert.equal((await worker.fetch(request("POST"), env)).status, 429);
  assert.equal((await worker.fetch(request("DELETE"), env)).status, 405);
});

test("the collection reads counts in one query without incrementing or accepting writes", async () => {
  const address = "https://worker.example/views";
  const env = { SITE_ORIGIN: origin, COUNTS: { prepare(sql) {
    assert.match(sql, /^SELECT article_id, views FROM article_views$/);
    return { all: async () => ({ results: [{ article_id: "12", views: 4 }] }) };
  } } };
  const response = await worker.fetch(request("GET", origin, address), env);
  assert.deepEqual(await response.json(), { counts: { 12: 4 } });
  assert.equal((await worker.fetch(request("POST", origin, address), env)).status, 405);
  assert.equal((await worker.fetch(request("GET", "https://other.example", address), env)).status, 403);
});
