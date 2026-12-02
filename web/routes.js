// Resolve assets and routes from the deployed script, including project subdirectories.
const siteBase = new URL(".", document.currentScript.src);

function siteAsset(path) {
  return new URL(path, siteBase).href;
}

function siteRoute(route) {
  const queryAt = route.indexOf("?");
  const path = queryAt < 0 ? route : route.slice(0, queryAt);
  const directory = path.replace(/^\/+|\/+$/g, "");
  return siteBase.pathname + (directory ? directory + "/" : "") + (queryAt < 0 ? "" : route.slice(queryAt));
}

function hrefFor(path, params) {
  const query = params?.toString();
  return siteRoute(path + (query ? "?" + query : ""));
}

function currentRoute() {
  return "/" + location.pathname.slice(siteBase.pathname.length).replace(/(?:^|\/)index\.html$/, "") + location.search;
}
