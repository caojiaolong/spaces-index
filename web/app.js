const PAGE_SIZE = 24;
const PAGE_SIZE_OPTIONS = [12, 24, 48, 96];
const EMPTY_SUMMARY_VALUES = new Set(["null", "none", "undefined", "nan"]);
const THEME_KEY = "spaces-index-theme";
const READING_PROGRESS_KEY = "spaces-index-reading-progress-v1";
const LAST_READ_KEY = "spaces-index-last-read-post-v1";
const GITHUB_STARS_CACHE_KEY = "spaces-index-github-stars-v1";
const GITHUB_STARS_CACHE_MS = 30 * 60 * 1000;
const GITHUB_REPOSITORY_API = "https://api.github.com/repos/caojiaolong/spaces-index";
const LEVEL_LABELS = {
  beginner: "入门",
  intermediate: "进阶",
  advanced: "深入",
};

const main = document.querySelector("#main");
const themeButton = document.querySelector("#theme-toggle");
const themeLabel = document.querySelector("#theme-label");
const header = document.querySelector("#site-header");
const drawerBackdrop = document.querySelector("#drawer-backdrop");
const skipLink = document.querySelector(".skip-link");
const backToTop = document.querySelector("#back-to-top");
const githubLink = document.querySelector("#github-link");
const githubStars = document.querySelector("#github-stars");
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");
const colorScheme = matchMedia("(prefers-color-scheme: dark)");

const ui = {
  catalog: null,
  drawerOpen: false,
  focusAfterRender: null,
  reopenSelect: null,
  inputTimer: null,
  lastPath: null,
  scrollAfterRender: false,
  readPostIds: new Set(),
  readingProgress: new Map(),
  lastReadPostId: null,
  readerCleanup: null,
  heroCleanup: null,
  lastRoute: null,
  scrollPositions: new Map(),
};

function createElement(tag, options = {}, children = []) {
  const element = document.createElement(tag);
  if (options.className) element.className = options.className;
  if (options.text !== undefined && options.text !== null) {
    element.textContent = String(options.text);
  }
  if (options.id) element.id = options.id;
  if (options.href) element.setAttribute("href", options.href);
  if (options.type) element.setAttribute("type", options.type);
  if (options.value !== undefined) element.value = String(options.value);
  if (options.placeholder) element.setAttribute("placeholder", options.placeholder);
  if (options.attrs) {
    for (const [name, value] of Object.entries(options.attrs)) {
      if (value !== undefined && value !== null && value !== false) {
        element.setAttribute(name, value === true ? "" : String(value));
      }
    }
  }
  if (options.dataset) {
    for (const [name, value] of Object.entries(options.dataset)) {
      element.dataset[name] = String(value);
    }
  }
  if (options.on) {
    for (const [eventName, handler] of Object.entries(options.on)) {
      element.addEventListener(eventName, handler);
    }
  }
  const values = Array.isArray(children) ? children : [children];
  for (const child of values.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    element.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return element;
}

function createSvgElement(tag, attrs = {}, children = []) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attrs)) {
    element.setAttribute(name, String(value));
  }
  for (const child of children.flat(Infinity)) {
    if (child) element.append(child);
  }
  return element;
}

function searchIcon() {
  return createSvgElement("svg", { class: "ui-icon", viewBox: "0 0 24 24", "aria-hidden": "true" }, [
    createSvgElement("circle", { cx: 10.5, cy: 10.5, r: 6.5 }),
    createSvgElement("path", { d: "m15.5 15.5 5 5" }),
  ]);
}

function articleIcon(name) {
  return createSvgElement("svg", { class: `ui-icon icon-${name}`, viewBox: "0 0 24 24", "aria-hidden": "true" },
    [createSvgElement("use", { href: `#icon-${name}` })]);
}

function normalizeText(value) {
  return String(value ?? "").normalize("NFKC").toLocaleLowerCase("zh-CN").trim();
}

function normalizeSummary(value) {
  if (value === null || value === undefined) return "";
  const summary = String(value).trim();
  return EMPTY_SUMMARY_VALUES.has(summary.normalize("NFKC").toLowerCase()) ? "" : summary;
}

function safeDecode(value) {
  try {
    return decodeURIComponent(value);
  } catch {
    return value;
  }
}

function safeHttpsUrl(value) {
  try {
    const url = new URL(String(value));
    return url.protocol === "https:" ? url.href : null;
  } catch {
    return null;
  }
}

function dateNumber(value) {
  const parsed = Date.parse(String(value ?? ""));
  return Number.isNaN(parsed) ? 0 : parsed;
}

function optionalNumber(value) {
  if (value === null || value === undefined || value === "") return null;
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function formatDate(value) {
  if (!value) return "日期未知";
  const match = String(value).match(/^(\d{4})-(\d{2})-(\d{2})/);
  return match ? `${match[1]} · ${match[2]} · ${match[3]}` : String(value);
}

function unique(values) {
  return [...new Set(values.filter(Boolean))];
}

function validStarCount(value) {
  const count = Number(value);
  return Number.isSafeInteger(count) && count >= 0 ? count : null;
}

function showGitHubStarCount(count) {
  if (!githubLink || !githubStars) return;
  const formatted = count.toLocaleString("zh-CN");
  githubStars.textContent = formatted;
  githubStars.hidden = false;
  githubLink.setAttribute("aria-label", `在 GitHub 查看项目，当前 ${formatted} 个 Star`);
  githubLink.title = `GitHub · ${formatted} Stars`;
}

function readCachedGitHubStars() {
  try {
    const cached = JSON.parse(localStorage.getItem(GITHUB_STARS_CACHE_KEY) || "null");
    const count = validStarCount(cached?.count);
    const fetchedAt = Number(cached?.fetchedAt);
    return count === null || !Number.isFinite(fetchedAt) ? null : { count, fetchedAt };
  } catch {
    return null;
  }
}

async function loadGitHubStarCount() {
  const cached = readCachedGitHubStars();
  if (cached) showGitHubStarCount(cached.count);
  if (cached && Date.now() - cached.fetchedAt < GITHUB_STARS_CACHE_MS) return;

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 5000);
  try {
    const response = await fetch(GITHUB_REPOSITORY_API, {
      cache: "no-store",
      headers: { Accept: "application/vnd.github+json" },
      signal: controller.signal,
    });
    if (!response.ok) throw new Error(`GitHub API HTTP ${response.status}`);
    const repository = await response.json();
    const count = validStarCount(repository.stargazers_count);
    if (count === null) throw new Error("GitHub API returned an invalid stargazers_count");
    showGitHubStarCount(count);
    try {
      localStorage.setItem(GITHUB_STARS_CACHE_KEY, JSON.stringify({ count, fetchedAt: Date.now() }));
    } catch { /* Storage may be disabled. */ }
  } catch {
    // Keep the cached count, or just the star if GitHub is unavailable.
  } finally {
    clearTimeout(timeout);
  }
}

function normalizeCatalog(raw) {
  const rawPosts = Array.isArray(raw.posts) ? raw.posts : [];
  const posts = rawPosts.map((post) => ({
    id: String(post.id ?? ""),
    title: String(post.title ?? "未命名文章"),
    url: String(post.url ?? ""),
    date: String(post.date ?? ""),
    sourceCategory: String(post.sourceCategory ?? post.source_category ?? ""),
    sourceTags: Array.isArray(post.sourceTags ?? post.source_tags)
      ? (post.sourceTags ?? post.source_tags).map(String)
      : [],
    sourceSummary: normalizeSummary(post.sourceSummary ?? post.source_summary),
    topics: Array.isArray(post.topics) ? post.topics.map(String) : [],
    series: post.series ? String(post.series) : null,
    seriesId: post.seriesId ?? post.series_id ? String(post.seriesId ?? post.series_id) : null,
    seriesIndex: optionalNumber(post.seriesIndex ?? post.series_index),
    level: post.level ? String(post.level) : null,
    seriesTopic: post.seriesTopic ?? post.series_topic
      ? String(post.seriesTopic ?? post.series_topic)
      : null,
    notes: post.notes ? String(post.notes) : "",
    mirror: raw.mirrors?.[String(post.id)] || null,
  }));

  const topicCounts = new Map();
  const tagsByName = new Map();
  for (const post of posts) {
    for (const topic of post.topics) topicCounts.set(topic, (topicCounts.get(topic) ?? 0) + 1);
    const seen = new Set();
    for (const tag of post.sourceTags) {
      const key = normalizeText(tag);
      if (!key || seen.has(key)) continue;
      seen.add(key);
      if (!tagsByName.has(key)) tagsByName.set(key, { tag, key, count: 0 });
      tagsByName.get(key).count++;
    }
  }
  const tagOptions = [...tagsByName.values()].sort((a, b) => b.count - a.count || a.tag.localeCompare(b.tag, "zh-CN"));
  const rawTopics = Array.isArray(raw.topics) ? raw.topics : [];
  const topics = rawTopics.map((topic) => {
    if (typeof topic === "string") return { name: topic, count: topicCounts.get(topic) ?? 0, slug: "" };
    return {
      name: String(topic.name ?? topic.topic ?? ""),
      count: Number(topic.count ?? topic.postCount ?? 0),
      slug: String(topic.slug ?? ""),
    };
  }).filter((topic) => topic.name);
  if (!topics.length) {
    for (const [name, count] of topicCounts) topics.push({ name, count, slug: "" });
  }

  const rawSeries = Array.isArray(raw.series) ? raw.series : [];
  const series = rawSeries.map((item) => ({
    id: String(item.id ?? item.seriesId ?? ""),
    name: String(item.name ?? item.series ?? "未命名系列"),
    topic: String(item.topic ?? item.seriesTopic ?? ""),
    count: Number(item.count ?? item.postCount ?? (Array.isArray(item.postIds) ? item.postIds.length : 0)),
    startDate: String(item.startDate ?? item.dateStart ?? ""),
    endDate: String(item.endDate ?? item.dateEnd ?? ""),
    postIds: Array.isArray(item.postIds ?? item.posts)
      ? (item.postIds ?? item.posts).map((id) => typeof id === "object" ? String(id.id ?? "") : String(id))
      : [],
  })).filter((item) => item.id && item.count >= 2);

  const rawGroups = Array.isArray(raw.topicGroups) ? raw.topicGroups : [];
  const topicGroups = rawGroups.map((group) => ({
    name: String(group.name ?? "主题"),
    topics: Array.isArray(group.topics)
      ? group.topics.map((topic) => typeof topic === "string" ? topic : String(topic.name ?? "")).filter(Boolean)
      : [],
  })).filter((group) => group.topics.length);
  if (!topicGroups.length && topics.length) {
    topicGroups.push({ name: "全部主题", topics: topics.map((topic) => topic.name) });
  }

  const latestPost = [...posts].sort((a, b) => dateNumber(b.date) - dateNumber(a.date))[0];
  const stats = raw.stats ?? {};
  return {
    schemaVersion: Number(raw.schemaVersion ?? 1),
    localPreview: raw.localPreview === true,
    readCountsEndpoint: typeof raw.readCountsEndpoint === "string" ? raw.readCountsEndpoint : "",
    bodySearchIndex: raw.bodySearchIndex || "",
    ubkLenses: raw.ubkLenses && typeof raw.ubkLenses === "object" ? raw.ubkLenses : null,
    tagOptions, tagsByName,
    posts,
    topics,
    topicGroups,
    series,
    stats: {
      postCount: Number(stats.postCount ?? stats.posts ?? posts.length),
      topicCount: Number(stats.topicCount ?? stats.topics ?? topics.filter((topic) => topic.count).length),
      seriesCount: Number(stats.seriesCount ?? stats.series ?? series.length),
      latestDate: String(stats.latestDate ?? stats.latest_date ?? latestPost?.date ?? ""),
    },
  };
}

function parseLocation() {
  const path = currentRoute().split("?")[0];
  return {
    path,
    parts: path.split("/").filter(Boolean).map(safeDecode),
    params: new URLSearchParams(location.search),
  };
}

function navigate(path, params, { replace = false } = {}) {
  const target = hrefFor(path, params);
  if (replace) history.replaceState(null, "", target);
  else if (target !== location.pathname + location.search) history.pushState(null, "", target);
  renderRoute();
}

function migrateLegacyRoute() {
  if (!location.hash.startsWith("#/")) return;
  let [path, query] = location.hash.slice(1).split("?", 2);
  if (path.includes("\\") || path.split("/").some(part => [".", ".."].includes(safeDecode(part)))) path = "/";
  const topic = /^\/topics\/([^/]+)\/?$/.exec(path);
  if (topic) path = topicPath(safeDecode(topic[1]));
  const params = new URLSearchParams(query);
  if (params.has("from")) params.set("from", SpacesReader.returnRoute(params.get("from")));
  history.replaceState(null, "", hrefFor(path, params));
}

function externalLink(label, url, className = "") {
  const safeUrl = safeHttpsUrl(url);
  if (!safeUrl) return createElement("span", { className, text: label });
  return createElement("a", {
    className,
    text: label,
    href: safeUrl,
    attrs: { target: "_blank", rel: "noopener noreferrer" },
  });
}

function topicPath(name) {
  const topic = ui.catalog?.topics.find(item => item.name === name);
  return `/topics/${encodeURIComponent(topic?.slug || name)}`;
}

function topicHref(name) {
  return siteRoute(topicPath(name));
}

function seriesHref(id) {
  return siteRoute(`/series/${encodeURIComponent(id)}`);
}

function loadReadingProgress() {
  try {
    const stored = JSON.parse(localStorage.getItem(READING_PROGRESS_KEY) || "{}");
    if (!stored || typeof stored !== "object" || Array.isArray(stored)) return new Map();
    return new Map(Object.entries(stored).filter(([id, value]) => /^[1-9]\d*$/.test(id)
      && typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 100)
      .map(([id, value]) => [id, Math.floor(value)]));
  } catch {
    return new Map();
  }
}

function mergeReadingProgress(progress) {
  for (const [id, value] of progress) ui.readingProgress.set(id, Math.max(value, getPostProgress(id)));
  ui.readPostIds = new Set([...ui.readingProgress].filter(([, value]) => value === 100).map(([id]) => id));
}

function persistReadingProgress() {
  try {
    // Merge other tabs before writing; scrolling back never erases progress.
    mergeReadingProgress(loadReadingProgress());
    localStorage.setItem(READING_PROGRESS_KEY, JSON.stringify(Object.fromEntries(ui.readingProgress)));
  } catch { /* Storage may be disabled. */ }
}

function currentReadPostCount() {
  if (!ui.catalog) return ui.readPostIds.size;
  return ui.catalog.posts.reduce((count, post) => count + Number(isPostRead(post.id)), 0);
}

function syncReadProgressLabels() {
  const count = currentReadPostCount().toLocaleString("zh-CN");
  document.querySelectorAll("[data-read-progress]").forEach((element) => {
    element.textContent = `已读 ${count} / ${ui.catalog?.stats.postCount ?? 0}`;
  });
  document.querySelectorAll("[data-series-progress]").forEach((element) => {
    const series = ui.catalog?.series.find((item) => item.id === element.dataset.seriesProgress);
    if (series) updateSeriesProgress(element, series);
  });
  document.querySelectorAll("[data-chapter-post]").forEach((element) => {
    element.classList.toggle("is-read", isPostRead(element.dataset.chapterPost));
  });
  const continuation = document.querySelector("#continue-reading");
  if (continuation) fillContinueReading(continuation, ui.catalog);
}

function isPostRead(postId) {
  return getPostProgress(postId) === 100;
}

function getPostProgress(postId) {
  return ui.readingProgress.get(String(postId)) || 0;
}

function rememberReadingPost(postId) {
  const normalizedId = String(postId);
  ui.lastReadPostId = normalizedId;
  try { localStorage.setItem(LAST_READ_KEY, normalizedId); } catch { /* Storage may be disabled. */ }
}

function paintPostProgress(element, postId) {
  const percent = getPostProgress(postId), read = percent === 100;
  element.classList.toggle("is-complete", read);
  element.setAttribute("aria-valuenow", String(percent));
  element.setAttribute("aria-valuetext", `${read ? "已读" : "阅读进度"} ${percent}%`);
  element.querySelector(".post-progress-label").textContent = read ? "已读" : "阅读";
  element.querySelector(".post-progress-value").textContent = `${percent}%`;
  element.style.setProperty("--post-progress", `${percent}%`);
}

function syncPostProgress() {
  document.querySelectorAll("[data-post-progress]").forEach(element => paintPostProgress(element, element.dataset.postProgress));
  document.querySelectorAll("[data-reading-post]").forEach(element => element.classList.toggle("is-read", isPostRead(element.dataset.readingPost)));
  syncReadProgressLabels();
}

function recordReadingProgress(postId, value) {
  if (!Number.isFinite(value) || value < 0 || value > 100 || !/^[1-9]\d*$/.test(String(postId))) return;
  const percent = Math.floor(value);
  if (percent <= getPostProgress(postId)) return;
  mergeReadingProgress(new Map([[String(postId), percent]]));
  persistReadingProgress();
  syncPostProgress();
}

function makePostProgress(post, { valueId } = {}) {
  const element = createElement("span", {
    className: "post-reading-progress", dataset: { postProgress: post.id },
    attrs: { role: "progressbar", "aria-valuemin": 0, "aria-valuemax": 100, "aria-label": `阅读进度：${post.title}` },
  }, [createElement("span", { className: "post-progress-track", attrs: { "aria-hidden": true } }),
    createElement("span", {}, [
      createElement("span", { className: "post-progress-label" }), " ",
      createElement("span", { className: "post-progress-value", id: valueId }),
    ])]);
  paintPostProgress(element, post.id);
  return element;
}

function positionDropdown(anchor, menu, alignEnd = false) {
  const style = getComputedStyle(menu);
  if (style.position === "static") return true; // Mobile filter choices expand inside the drawer.
  const box = anchor.getBoundingClientRect();
  const top = Math.max(12, header.getBoundingClientRect().bottom + 8);
  const nav = document.querySelector(".main-nav");
  const bottom = nav && getComputedStyle(nav).position === "fixed" ? nav.getBoundingClientRect().top - 12 : innerHeight - 12;
  if (box.bottom <= top || box.top >= bottom) return false;
  const below = bottom - box.bottom - 6, above = box.top - top - 6;
  const limit = parseFloat(style.getPropertyValue("--menu-limit")) || Infinity;
  const height = Math.min(limit, menu.scrollHeight + menu.offsetHeight - menu.clientHeight);
  const flip = below < height && above > below;
  const width = menu.offsetWidth;
  const left = Math.max(12, Math.min(alignEnd ? box.right - width : box.left, document.documentElement.clientWidth - width - 12));
  menu.style.setProperty("--menu-left", `${left - box.left}px`);
  menu.style.setProperty("--menu-room", `${Math.max(0, flip ? above : below)}px`);
  menu.classList.toggle("opens-above", flip);
  return true;
}

function createSelect({ id, label, value, values, options, multiple = false, updatesInPlace = false, alignEnd = false, onChange }) {
  const selected = new Set(multiple ? values : [value ?? ""]);
  const root = createElement("div", { className: "select-control", dataset: { selectId: id } });
  const button = createElement("button", {
    className: "select-trigger",
    id: `${id}-trigger`,
    type: "button",
    attrs: {
      role: "combobox",
      "aria-haspopup": "listbox",
      "aria-expanded": "false",
      "aria-controls": `${id}-listbox`,
    },
  });
  const buttonText = createElement("span", {
    className: "select-trigger-text",
  });
  button.append(buttonText);

  const menu = createElement("ul", {
    className: "select-menu",
    id: `${id}-listbox`,
    attrs: {
      role: "listbox",
      inert: true,
      "aria-label": label,
      "aria-multiselectable": multiple ? "true" : null,
    },
  });
  const optionNodes = [];
  let activeIndex = 0;

  function paintSelection() {
    const labels = [];
    options.forEach((option, index) => {
      const checked = selected.has(option.value);
      optionNodes[index].setAttribute("aria-selected", String(checked));
      if (checked) labels.push(option.label);
    });
    buttonText.textContent = labels.length > 1 ? `已选 ${labels.length} 项` : labels[0] || label;
    const description = labels.join("、");
    button.setAttribute("aria-label", description && description !== label ? `${label}：${description}` : label);
    if (multiple && description) button.title = description;
    else button.removeAttribute("title");
  }

  function close({ focusButton = false } = {}) {
    if (focusButton) button.focus({ preventScroll: true });
    menu.inert = true;
    root.classList.remove("is-open");
    button.setAttribute("aria-expanded", "false");
    button.removeAttribute("aria-activedescendant");
  }

  function focusOption(index) {
    if (!optionNodes.length) return;
    activeIndex = (index + optionNodes.length) % optionNodes.length;
    optionNodes.forEach((option, optionIndex) => option.classList.toggle("is-active", optionIndex === activeIndex));
    const item = optionNodes[activeIndex];
    item.focus({ preventScroll: true });
    if (getComputedStyle(menu).position === "static") item.scrollIntoView({ block: "nearest", behavior: "instant" });
    else {
      const delta = item.offsetTop - menu.scrollTop;
      if (delta < 0) menu.scrollTop += delta;
      else if (delta + item.offsetHeight > menu.clientHeight) menu.scrollTop += delta + item.offsetHeight - menu.clientHeight;
    }
    button.setAttribute("aria-activedescendant", optionNodes[activeIndex].id);
  }

  function open(index) {
    document.querySelectorAll(".select-control.is-open").forEach((openRoot) => {
      if (openRoot !== root && openRoot._closeSelect) openRoot._closeSelect();
    });
    root.classList.add("is-open");
    menu.inert = false;
    button.setAttribute("aria-expanded", "true");
    if (!positionDropdown(root, menu, alignEnd)) { close({ focusButton: true }); return; }
    const selectedIndex = optionNodes.findIndex((option) => option.getAttribute("aria-selected") === "true");
    focusOption(index ?? Math.max(0, selectedIndex));
  }

  function choose(optionValue) {
    if (multiple) {
      const next = new Set(selected);
      if (next.has(optionValue)) next.delete(optionValue);
      else next.add(optionValue);
      ui.reopenSelect = { id, index: options.findIndex(option => option.value === optionValue) };
      onChange([...next]);
    } else {
      selected.clear();
      selected.add(optionValue);
      paintSelection();
      close({ focusButton: true });
      if (!updatesInPlace) ui.focusAfterRender = button.id;
      onChange(optionValue);
    }
  }

  options.forEach((option, index) => {
    const item = createElement("li", {
      className: "select-option",
      id: `${id}-option-${index}`,
      attrs: { role: "option", tabindex: "-1",
        "aria-label": option.count !== undefined ? `${option.label}，${option.count} 篇` : null },
      on: {
        click: () => choose(option.value),
        keydown: (event) => {
          if (event.key === "ArrowDown") { event.preventDefault(); focusOption(activeIndex + 1); }
          else if (event.key === "ArrowUp") { event.preventDefault(); focusOption(activeIndex - 1); }
          else if (event.key === "Home") { event.preventDefault(); focusOption(0); }
          else if (event.key === "End") { event.preventDefault(); focusOption(optionNodes.length - 1); }
          else if (event.key === "Enter" || event.key === " ") { event.preventDefault(); choose(option.value); }
          else if (event.key === "Escape") {
            event.preventDefault();
            event.stopPropagation();
            close({ focusButton: true });
          }
          else if (event.key === "Tab") close({ focusButton: true });
        },
      },
    }, [
      createElement("span", { text: option.label }),
      option.count !== undefined ? createElement("span", { className: "option-count", text: option.count }) : null,
      createElement("span", { className: "option-check", attrs: { "aria-hidden": "true" } }),
    ]);
    optionNodes.push(item);
    menu.append(item);
  });

  button.addEventListener("click", () => {
    if (root.classList.contains("is-open")) close();
    else open();
  });
  button.addEventListener("keydown", (event) => {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      open(!selected.size && event.key === "ArrowUp" ? optionNodes.length - 1 : undefined);
    }
    else if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      if (!root.classList.contains("is-open")) open();
    } else if (event.key === "Escape" && root.classList.contains("is-open")) {
      event.preventDefault();
      event.stopPropagation();
      close({ focusButton: true });
    }
  });
  root._closeSelect = close;
  root._openSelect = open;
  root._positionSelect = () => { if (!positionDropdown(root, menu, alignEnd)) close(); };
  root.addEventListener("focusout", event => {
    if (event.relatedTarget && !root.contains(event.relatedTarget)) close();
  });
  paintSelection();
  root.append(button, menu);
  return root;
}

function createPageSizeSelect({ id, value, onChange }) {
  return createElement("div", { className: "page-size-wrap" }, createSelect({
    id,
    label: "每页篇数",
    alignEnd: true,
    value: String(value),
    options: PAGE_SIZE_OPTIONS.map((pageSize) => ({
      value: String(pageSize),
      label: `每页 ${pageSize} 篇`,
    })),
    onChange: (pageSize) => onChange(Number(pageSize)),
  }));
}

document.addEventListener("pointerdown", (event) => {
  document.querySelectorAll(".select-control.is-open").forEach((root) => {
    if (!root.contains(event.target) && root._closeSelect) root._closeSelect();
  });
});

function positionOpenSelect() {
  document.querySelector(".select-control.is-open")?._positionSelect();
}
window.addEventListener("scroll", positionOpenSelect, { passive: true });
window.addEventListener("resize", positionOpenSelect);

function prepareExploreFilterNavigation(event) {
  if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  ui.scrollAfterRender = true;
}

function exploreFilterHref(state, patch) {
  if (!state) state = readExploreState(new URLSearchParams());
  const next = {
    ...state,
    ...patch,
    page: 1,
  };
  return hrefFor("/explore", exploreParams(next));
}

function matchingSourceTag(tags, key, exact) {
  return tags.find(tag => exact ? normalizeText(tag) === key : normalizeText(tag).includes(key));
}

function makePills(post, exploreState = null) {
  const row = createElement("div", { className: "pill-row" });
  const topics = post.topics.slice(0, 2);
  for (const topic of topics) {
    const href = exploreState
      ? exploreFilterHref(exploreState, { topics: [topic] })
      : topicHref(topic);
    row.append(createElement("a", {
      className: "pill is-filter-link is-topic-link",
      text: topic,
      href,
      attrs: { "aria-label": exploreState ? `筛选主题：${topic}` : `查看主题：${topic}` },
      on: exploreState ? { click: prepareExploreFilterNavigation } : null,
    }));
  }
  const key = normalizeText(exploreState?.tag || "");
  const match = key && matchingSourceTag(post.sourceTags, key, ui.catalog.tagsByName.has(key));
  const tags = match ? [match, ...post.sourceTags.filter(tag => tag !== match)] : post.sourceTags;
  for (const tag of tags) {
    row.append(createElement("a", {
      className: "pill is-filter-link is-tag-link",
      href: exploreFilterHref(exploreState, { tag }),
      attrs: { "aria-label": `筛选标签：${tag}` },
      on: { click: prepareExploreFilterNavigation },
    }, [articleIcon("tag"), tag]));
  }
  return row;
}

function postReadingHref(post, from = currentRoute()) {
  const internal = post.mirror && /^[1-9]\d*$/.test(post.id);
  return internal ? SpacesReader.href(post.id, from) : safeHttpsUrl(post.url);
}

function makePostLink(post, container, { text = post.title, className, label, resume = false } = {}) {
  const url = postReadingHref(post);
  const internal = url?.startsWith(siteRoute("/article"));
  return url ? createElement("a", {
    text, className, href: internal && resume ? url + "&resume=1" : url,
    attrs: { "aria-label": label, ...(internal ? {} : { target: "_blank", rel: "noopener noreferrer" }) },
  }) : createElement("span", { text });
}

function makeMirrorActions(post) {
  // When only the source is available, the article title already links to it.
  if (!post.mirror || !/^[1-9]\d*$/.test(post.id)) return null;
  const url = safeHttpsUrl(post.url);
  const original = url ? createElement("a", {
    text: "查看原文 ↗", href: url, attrs: { target: "_blank", rel: "noopener noreferrer" },
  }) : null;
  const status = createElement("span", { className: "file-action-status", attrs: { role: "status" } });
  function markdownButton(icon, label, perform) {
    return createElement("button", { className: "file-icon-button", type: "button",
      attrs: { title: label, "aria-label": label }, on: { click: async event => {
        const button = event.currentTarget;
        button.disabled = true;
        status.textContent = "";
        try {
          const markdown = await SpacesMirror.load(post.id, post.mirror.sha256);
          await perform(markdown, button);
        } catch (error) {
          button.classList.remove("is-copied");
          status.textContent = error.message;
        } finally { button.disabled = false; }
      } },
    }, articleIcon(icon));
  }
  return createElement("div", { className: "mirror-actions" }, [
    original,
    markdownButton("download", "下载 Markdown", markdown => SpacesMirror.download(post.id, markdown)),
    markdownButton("copy", "复制 Markdown", async (markdown, button) => {
      try {
        await SpacesMirror.copy(markdown);
      } catch {
        throw new Error("请打开文章的 Markdown 源码，手动全选复制。");
      }
      SpacesMirror.copied(button, status, "Markdown 已复制");
    }),
    createElement("button", { className: "file-icon-button", type: "button",
      attrs: { title: "分享文章链接", "aria-label": "分享文章链接" },
      on: { click: event => SpacesMirror.shareArticle(post.id, status, { localPreview: ui.catalog.localPreview }, event.currentTarget) },
    }, articleIcon("share")), status,
  ]);
}

function makePostDetails(post, fields, exploreState = null) {
  return createElement("div", { className: "post-meta post-details" }, [
    createElement("span", { text: formatDate(post.date) }),
    post.sourceCategory ? createElement("a", {
      className: "post-category", text: post.sourceCategory,
      href: exploreFilterHref(exploreState, { category: post.sourceCategory }),
      attrs: { "aria-label": `筛选原站分类：${post.sourceCategory}` },
      on: { click: prepareExploreFilterNavigation },
    }) : null,
    ...fields,
    createElement("div", { className: "post-reading-stats" }, [makePostProgress(post), makeViewCountLabel(post.id)]),
  ]);
}

let viewCounts = new Map();
let viewsFetchedAt = 0;
let viewsRequest;
let readsDuringRequest;

function updateViewCountLabel(label) {
  const count = viewCounts.get(label.dataset.viewCount);
  label.hidden = !(count > 0);
  const text = label.hidden ? "" : `阅读量 ${count.toLocaleString("zh-CN")}`;
  if (label.textContent !== text) {
    if (label.hidden) label.replaceChildren();
    else label.replaceChildren(articleIcon("views"), text);
  }
}

function makeViewCountLabel(id) {
  const label = createElement("span", { className: "view-count", dataset: { viewCount: id } });
  updateViewCountLabel(label);
  return label;
}

function syncViewCountLabels() {
  main.querySelectorAll("[data-view-count]").forEach(updateViewCountLabel);
}

function recordViewCount(id, count) {
  if (!Number.isSafeInteger(count) || count < 0) return;
  readsDuringRequest?.set(id, count);
  if (viewCounts.get(id) === count) return;
  viewCounts.set(id, count);
  syncViewCountLabels();
  main.firstElementChild?.dispatchEvent(new Event("articleviewchange"));
}

function viewCountsNeedRefresh() {
  return !viewsFetchedAt || Date.now() - viewsFetchedAt >= 30000;
}

function loadViewCounts(endpoint) {
  if (viewsRequest) return viewsRequest;
  if (!viewCountsNeedRefresh()) return Promise.resolve();
  readsDuringRequest = new Map();
  viewsRequest = fetch(endpoint, { cache: "no-store", credentials: "omit", signal: AbortSignal.timeout(8000) })
    .then(async response => {
      if (!response.ok) throw Error("阅读量读取失败");
      const { counts } = await response.json();
      if (!counts || typeof counts !== "object" || Array.isArray(counts)) throw Error("阅读量格式异常");
      const snapshot = new Map(Object.entries(counts).filter(([, n]) => Number.isSafeInteger(n) && n > 0));
      // The reader can confirm a new visit while this list response is in flight.
      for (const [id, count] of readsDuringRequest) snapshot.set(id, Math.max(snapshot.get(id) || 0, count));
      viewCounts = snapshot;
      viewsFetchedAt = Date.now();
      syncViewCountLabels();
    }).finally(() => {
      viewsRequest = null;
      readsDuringRequest = null;
    });
  return viewsRequest;
}

function makePostCard(post, {
  showSummary = true,
  exploreState = null,
  excerpt = "",
} = {}) {
  const card = createElement("article", {
    className: `post-card${isPostRead(post.id) ? " is-read" : ""}`,
    dataset: { readingPost: post.id },
  });
  const titleLink = makePostLink(post, card);
  if (titleLink.tagName === "A") {
    titleLink.append(createElement("span", { className: "post-title-arrow", text: post.mirror ? "→" : "↗", attrs: { "aria-hidden": "true" } }));
  }
  card.append(createElement("h3", {}, titleLink), makePostDetails(post, [
    makePills(post, exploreState),
    post.seriesId ? createElement("a", {
      className: "post-series-link",
      href: seriesHref(post.seriesId),
      attrs: { "aria-label": `查看系列：${post.series}` },
    }, [articleIcon("series"), `系列：${post.seriesIndex !== null ? `${post.series} · ${post.seriesIndex}` : post.series} →`]) : null,
  ], exploreState));
  if (excerpt) {
    const { before, match, after, block, term } = excerpt;
    const query = new URLSearchParams({ match: term });
    if (block !== null) query.set("block", block);
    card.append(createElement("a", { className: "post-summary body-excerpt", href: postReadingHref(post) + "&" + query,
      attrs: { title: "跳到正文命中段落" } }, [
      createElement("span", { text: "正文" }), before, createElement("mark", { text: match }), after,
    ]));
  }
  else if (showSummary && post.sourceSummary) {
    card.append(createElement("p", { className: "post-summary", text: post.sourceSummary }));
  }
  const actions = makeMirrorActions(post);
  if (actions) card.append(actions);
  return card;
}

function makeFooter() {
  const shell = createElement("div", { className: "page-shell" });
  const footer = createElement("footer", { className: "site-footer" }, [
    createElement("div", {}, [
      createElement("strong", { text: "科学空间索引" }),
      createElement("div", { text: ui.catalog?.localPreview ? "本地预览 · 非官方、非商业知识索引" : "非官方、非商业知识索引 · 原文 Markdown" }),
    ]),
    createElement("div", { className: "site-footer-links" }, [
      externalLink("原站", "https://spaces.ac.cn/"),
      externalLink("GitHub", "https://github.com/caojiaolong/spaces-index"),
      createElement("a", { text: "关于", href: siteRoute("/about") }),
    ]),
  ]);
  shell.append(footer);
  return shell;
}

function createSectionHeading(eyebrow, title, description, link) {
  const left = createElement("div", {}, [
    createElement("p", { className: "eyebrow", text: eyebrow }),
    createElement("h2", { text: title }),
    description ? createElement("p", { text: description }) : null,
  ]);
  return createElement("div", { className: "section-heading" }, [
    left,
    link ? createElement("a", { className: "text-link", text: link.label, href: link.href }) : null,
  ]);
}

function readExploreState(params) {
  let topics = params.getAll("topic").map(safeDecode).filter(Boolean);
  if (!topics.length && params.get("topics")) {
    topics = params.get("topics").split(",").map(safeDecode).filter(Boolean);
  }
  const series = params.get("series");
  const read = params.get("read");
  return {
    q: params.get("q") ?? "",
    topics: unique(topics),
    withTopic: params.get("with") ?? "",
    tag: params.get("tag") ?? "",
    category: params.get("category") ?? "",
    year: /^\d{4}(?:-\d{4})?$/.test(params.get("year") || "") ? params.get("year").split("-").sort().join("-") : "",
    series: ["1", "series"].includes(series) ? "series" : (["0", "standalone"].includes(series) ? "standalone" : ""),
    read: ["read", "unread"].includes(read) ? read : "",
    level: params.get("level") ?? "",
    sort: params.get("sort") ?? (params.get("q") ? "relevance" : "latest"),
    pageSize: readPageSize(params),
    page: Math.max(1, Number.parseInt(params.get("page") ?? "1", 10) || 1),
  };
}

function readPageSize(params) {
  const pageSize = Number.parseInt(params.get("size") ?? String(PAGE_SIZE), 10);
  return PAGE_SIZE_OPTIONS.includes(pageSize) ? pageSize : PAGE_SIZE;
}

function pageParams(page, pageSize) {
  const params = new URLSearchParams();
  if (pageSize !== PAGE_SIZE) params.set("size", String(pageSize));
  if (page > 1) params.set("page", String(page));
  return params;
}

function exploreParams(state) {
  const params = new URLSearchParams();
  if (state.q) params.set("q", state.q);
  state.topics.forEach((topic) => params.append("topic", topic));
  if (state.withTopic) params.set("with", state.withTopic);
  if (state.tag) params.set("tag", state.tag);
  if (state.category) params.set("category", state.category);
  if (state.year) params.set("year", state.year);
  if (state.series === "series") params.set("series", "1");
  else if (state.series === "standalone") params.set("series", "0");
  if (state.read) params.set("read", state.read);
  if (state.level) params.set("level", state.level);
  const defaultSort = state.q ? "relevance" : "latest";
  if (state.sort && state.sort !== defaultSort) params.set("sort", state.sort);
  if (state.pageSize !== PAGE_SIZE) params.set("size", String(state.pageSize));
  if (state.page > 1) params.set("page", String(state.page));
  return params;
}

function updateExplore(state, patch, { replace = false, focus } = {}) {
  clearTimeout(ui.inputTimer);
  ui.inputTimer = null;
  const next = { ...state, ...patch };
  if (!("page" in patch)) next.page = 1;
  if (focus !== undefined) ui.focusAfterRender = focus;
  navigate("/explore", exploreParams(next), { replace });
}

function bodyExcerpt(body, term) {
  for (const [block, text] of body.blocks || [[null, body.text]]) {
    const normalized = normalizeText(text);
    const index = normalized.indexOf(term);
    if (index < 0) continue;
    let start = index, end = index + term.length;
    if (normalizeText(text.slice(start, end)) !== term) {
      // Compatibility forms and combining marks can change UTF-16 offsets.
      let offset = 0;
      for (const part of new Intl.Segmenter("zh").segment(text)) {
        const next = offset + part.segment.normalize("NFKC").toLocaleLowerCase("zh-CN").length;
        if (offset <= index && index < next) start = part.index;
        if (next >= index + term.length) { end = part.index + part.segment.length; break; }
        offset = next;
      }
    }
    return { block, term, before: (start > 32 ? "…" : "") + text.slice(Math.max(0, start - 32), start),
      match: text.slice(start, end), after: text.slice(end, end + 60) + (end + 60 < text.length ? "…" : "") };
  }
  return null;
}

function searchAndFilter(catalog, state, { bodies, counts, excerpts = new Map() } = {}) {
  const tokens = normalizeText(state.q).split(/\s+/).filter(Boolean);
  const normalizedTag = normalizeText(state.tag);
  const exactTag = catalog.tagsByName.has(normalizedTag);
  const scored = [];
  const [firstYear, lastYear = firstYear] = state.year.split("-");

  for (const post of catalog.posts) {
    if (state.topics.length && !post.topics.some((topic) => state.topics.includes(topic))) continue;
    if (state.withTopic && !post.topics.includes(state.withTopic)) continue;
    if (normalizedTag && !matchingSourceTag(post.sourceTags, normalizedTag, exactTag)) continue;
    if (state.category && post.sourceCategory !== state.category) continue;
    if (firstYear && (post.date.slice(0, 4) < firstYear || post.date.slice(0, 4) > lastYear)) continue;
    if (state.series === "series" && !post.seriesId) continue;
    if (state.series === "standalone" && post.seriesId) continue;
    if (state.read === "read" && !isPostRead(post.id)) continue;
    if (state.read === "unread" && isPostRead(post.id)) continue;
    if (state.level && (post.level || "unrated") !== state.level) continue;

    const fields = {
      title: normalizeText(post.title),
      series: normalizeText(post.series),
      tags: normalizeText(post.sourceTags.join(" ")),
      summary: normalizeText(post.sourceSummary),
    };
    let score = 0;
    let bodyTerm = "";
    let matchesEveryToken = true;
    for (const token of tokens) {
      let tokenScore = 0;
      if (fields.title.includes(token)) tokenScore += 5;
      if (fields.series.includes(token)) tokenScore += 3;
      if (fields.tags.includes(token)) tokenScore += 2;
      if (fields.summary.includes(token)) tokenScore += 1;
      if (!tokenScore && post.mirror && bodies?.get(post.id)?.normalized.includes(token)) {
        if (!bodyTerm) bodyTerm = token;
      } else if (!tokenScore) {
        matchesEveryToken = false;
        break;
      }
      score += tokenScore;
    }
    if (matchesEveryToken) {
      scored.push({ post, score });
      if (bodyTerm) {
        excerpts.set(post.id, bodyTerm);
      }
    }
  }

  const sort = state.sort;
  scored.sort((left, right) => {
    if (sort === "views" && counts) {
      const difference = (counts.get(right.post.id) || 0) - (counts.get(left.post.id) || 0);
      if (difference) return difference;
    }
    if (sort === "relevance" && right.score !== left.score) return right.score - left.score;
    if (sort === "oldest") return dateNumber(left.post.date) - dateNumber(right.post.date);
    if (sort === "title") return left.post.title.localeCompare(right.post.title, "zh-CN");
    return dateNumber(right.post.date) - dateNumber(left.post.date);
  });
  return scored.map((entry) => entry.post);
}

function openFilterDrawer() {
  ui.drawerOpen = true;
  document.body.classList.add("drawer-open");
  const panel = document.querySelector("#filters-panel");
  panel?.classList.add("is-open");
  panel?.setAttribute("aria-hidden", "false");
  panel?.removeAttribute("inert");
  if (panel) panel.scrollTop = 0;
  document.querySelector("#mobile-filter-button")?.setAttribute("aria-expanded", "true");
  panel?.querySelector("button")?.focus({ preventScroll: true });
}

function closeFilterDrawer({ restoreFocus = true } = {}) {
  ui.drawerOpen = false;
  document.body.classList.remove("drawer-open");
  const panel = document.querySelector("#filters-panel");
  panel?.classList.remove("is-open");
  panel?.setAttribute("aria-hidden", "true");
  panel?.setAttribute("inert", "");
  document.querySelector("#mobile-filter-button")?.setAttribute("aria-expanded", "false");
  if (restoreFocus) document.querySelector("#mobile-filter-button")?.focus();
}

function makeFilterChip(label, onRemove, { tag = false } = {}) {
  return createElement("button", {
    className: "filter-chip",
    type: "button",
    attrs: { "aria-label": `移除${tag ? "标签" : ""}筛选：${label}` },
    on: { click: onRemove },
  }, [createElement("span", {}, [tag ? articleIcon("tag") : null, label]), createElement("span", { text: "×", attrs: { "aria-hidden": "true" } })]);
}

function makePagination({ current, total, href }) {
  if (total <= 1) return null;
  const prepareNavigation = (event) => {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    ui.scrollAfterRender = true;
  };
  const nav = createElement("nav", { className: "pagination", attrs: { "aria-label": "分页" } });
  const previous = createElement("a", {
    className: "page-button",
    text: "←",
    href: current > 1 ? href(current - 1) : href(1),
    attrs: { "aria-label": "上一页", "aria-disabled": current <= 1 ? "true" : null },
  });
  if (current <= 1) previous.addEventListener("click", (event) => event.preventDefault());
  else previous.addEventListener("click", prepareNavigation);
  nav.append(previous);

  const pages = unique([1, current - 1, current, current + 1, total]).filter((page) => page >= 1 && page <= total).sort((a, b) => a - b);
  let previousPage = 0;
  for (const page of pages) {
    if (previousPage && page - previousPage > 1) {
      nav.append(createElement("span", { className: "page-button", text: "…", attrs: { "aria-hidden": "true" } }));
    }
    const pageLink = createElement("a", {
      className: "page-button",
      text: page,
      href: href(page),
      attrs: { "aria-label": `第 ${page} 页`, "aria-current": page === current ? "page" : null },
    });
    if (page !== current) pageLink.addEventListener("click", prepareNavigation);
    nav.append(pageLink);
    previousPage = page;
  }

  const next = createElement("a", {
    className: "page-button",
    text: "→",
    href: current < total ? href(current + 1) : href(total),
    attrs: { "aria-label": "下一页", "aria-disabled": current >= total ? "true" : null },
  });
  if (current >= total) next.addEventListener("click", (event) => event.preventDefault());
  else next.addEventListener("click", prepareNavigation);
  nav.append(next);
  return nav;
}

function renderExplore(catalog, params) {
  const state = readExploreState(params);
  const view = createElement("div", { className: "view" });

  const heroShell = createElement("div", { className: "page-shell" });
  heroShell.append(createElement("section", { className: "page-hero" }, [
    createElement("p", { className: "eyebrow", text: "Explore the archive" }),
    createElement("h1", { className: "page-title", text: "在知识坐标里，寻找下一篇文章" }),
  ]));
  view.append(heroShell);

  const layout = createElement("div", { className: "page-shell explore-layout" });
  const panel = createElement("aside", {
    className: `filters-panel${innerWidth <= 760 && ui.drawerOpen ? " is-open" : ""}`,
    id: "filters-panel",
    attrs: {
      "aria-label": "文章筛选",
      "aria-hidden": innerWidth <= 760 && !ui.drawerOpen ? "true" : "false",
      role: innerWidth <= 760 ? "dialog" : "region",
      "aria-modal": innerWidth <= 760 ? "true" : null,
      inert: innerWidth <= 760 && !ui.drawerOpen ? true : null,
    },
  });
  const heading = createElement("div", { className: "filter-heading" }, [
    createElement("h2", { text: "筛选条件" }),
    createElement("button", {
      className: "filter-close",
      type: "button",
      attrs: { "aria-label": "关闭筛选" },
      text: "×",
      on: { click: () => closeFilterDrawer() },
    }),
  ]);
  panel.append(heading);

  const topicOptions = [...catalog.topics]
    .filter((topic) => topic.count)
    .map((topic) => ({ value: topic.name, label: topic.name, count: topic.count }));
  panel.append(createElement("div", { className: "filter-group" }, [
    createElement("span", { className: "filter-label", text: "主题（可多选）", id: "topic-filter-label" }),
    createSelect({
      id: "topic-filter",
      label: "全部主题",
      values: state.topics,
      options: topicOptions,
      multiple: true,
      onChange: (topics) => updateExplore(state, { topics }),
    }),
  ]));

  panel.append(makeTagFilter(catalog, state));
  const categories = unique(catalog.posts.map((post) => post.sourceCategory)).sort((a, b) => a.localeCompare(b, "zh-CN"));
  panel.append(createElement("div", { className: "filter-group" }, [
    createElement("span", { className: "filter-label", text: "原站分类" }),
    createSelect({
      id: "category-filter",
      label: "全部分类",
      value: state.category,
      options: [{ value: "", label: "全部分类" }, ...categories.map((category) => ({ value: category, label: category }))],
      onChange: (category) => updateExplore(state, { category }),
    }),
  ]));

  panel.append(makeYearRange(catalog, state));
  panel.append(createElement("div", { className: "filter-group" }, [
    createElement("span", { className: "filter-label", text: "系列" }),
    createSelect({
      id: "series-filter",
      label: "全部文章",
      value: state.series,
      options: [
        { value: "", label: "全部文章" },
        { value: "series", label: "仅看系列文章" },
        { value: "standalone", label: "仅看非系列文章" },
      ],
      onChange: (series) => updateExplore(state, { series }),
    }),
  ]));

  panel.append(createElement("div", { className: "filter-group" }, [
    createElement("span", { className: "filter-label", text: "阅读状态" }),
    createSelect({
      id: "read-filter",
      label: "全部阅读状态",
      value: state.read,
      options: [
        { value: "", label: "全部阅读状态" },
        { value: "read", label: "只看已读" },
        { value: "unread", label: "只看未读" },
      ],
      onChange: (read) => updateExplore(state, { read }),
    }),
  ]));

  panel.append(createElement("div", { className: "filter-group" }, [
    createElement("label", { className: "filter-label", text: "阅读深度", attrs: {
      for: "level-filter-trigger", title: "根据标题、原站分类和标签的关键词估计，人工标注优先。"
    } }),
    createSelect({
      id: "level-filter", label: "全部深度", value: state.level,
      options: [{ value: "", label: "全部深度" },
        ...Object.entries(LEVEL_LABELS).filter(([value]) => state.level === value || catalog.posts.some(post => post.level === value))
          .map(([value, label]) => ({ value, label })),
        { value: "unrated", label: "未标注" }],
      onChange: level => updateExplore(state, { level }),
    }),
  ]));
  panel.append(createElement("button", {
    className: "filter-reset",
    type: "button",
    text: "清除全部条件",
    on: { click: () => navigate("/explore", new URLSearchParams()) },
  }));
  panel.append(createElement("button", {
    className: "button button-primary filter-apply",
    type: "button",
    text: "查看文章",
    on: { click: () => closeFilterDrawer() },
  }));

  const resultsColumn = createElement("section", {
    id: "page-results",
    attrs: { "aria-label": "搜索结果", tabindex: "-1" },
  });
  const searchSort = q => params.get("sort") || (q.trim() ? "relevance" : "latest");
  const searchInput = createElement("input", {
    className: "search-input",
    id: "explore-search",
    type: "search",
    value: state.q,
    placeholder: "搜索标题、标签或正文…",
    attrs: { autocomplete: "off", "aria-label": "搜索文章" },
    on: {
      input: (event) => {
        if (event.isComposing) return;
        clearTimeout(ui.inputTimer);
        const q = event.currentTarget.value;
        ui.inputTimer = setTimeout(() => updateExplore(state, { q, sort: searchSort(q) }, { replace: true, focus: "explore-search" }), 220);
      },
      compositionstart: () => clearTimeout(ui.inputTimer),
      compositionend: (event) => {
        clearTimeout(ui.inputTimer);
        const q = event.currentTarget.value;
        ui.inputTimer = setTimeout(() => updateExplore(state, { q, sort: searchSort(q) }, { replace: true, focus: "explore-search" }), 220);
      },
      keydown: (event) => {
        if (event.key === "Enter" && !event.isComposing) {
          event.preventDefault();
          clearTimeout(ui.inputTimer);
          const q = event.currentTarget.value;
          updateExplore(state, { q, sort: searchSort(q) }, { focus: "explore-search" });
        }
      },
    },
  });
  resultsColumn.append(createElement("div", { className: "search-wrap" }, [
    searchIcon(),
    searchInput,
    createElement("kbd", { className: "search-shortcut", text: /Mac|iPhone|iPad/.test(navigator.platform) ? "⌘ K" : "Ctrl K", attrs: { "aria-hidden": "true" } }),
  ]));

  const sort = createSelect({
    id: "sort-filter",
    label: "排序方式",
    value: state.sort,
    options: [
      { value: "relevance", label: "相关度优先" },
      { value: "latest", label: "最新发布" },
      { value: "views", label: "阅读量优先" },
      { value: "oldest", label: "最早发布" },
      { value: "title", label: "标题排序" },
    ],
    onChange: (sortValue) => updateExplore(state, { sort: sortValue }),
  });
  const pageSizeControl = createPageSizeSelect({
    id: "explore-page-size",
    value: state.pageSize,
    onChange: (pageSize) => updateExplore(state, { pageSize }),
  });
  const toolbar = createElement("div", { className: "results-toolbar" }, [
    createElement("div", { className: "results-meta" }, [
      createElement("button", {
        className: "mobile-filter-button",
        id: "mobile-filter-button",
        type: "button",
        text: "筛选  ☷",
        attrs: { "aria-controls": "filters-panel", "aria-expanded": String(ui.drawerOpen) },
        on: { click: openFilterDrawer },
      }),
      createElement("span", {
        className: "result-count",
        attrs: { "aria-live": "polite", "aria-atomic": "true" },
      }, [
        " 找到 ", createElement("strong"), " 篇",
      ]),
      createElement("span", {
        className: "reading-progress-summary",
        text: `已读 ${currentReadPostCount().toLocaleString("zh-CN")} / ${catalog.stats.postCount}`,
        dataset: { readProgress: "" },
      }),
    ]),
    createElement("div", { className: "results-controls" }, [
      createElement("div", { className: "sort-wrap" }, sort),
      pageSizeControl,
    ]),
  ]);
  resultsColumn.append(toolbar);

  const chips = createElement("div", { className: "active-filters" });
  state.topics.forEach((topic) => chips.append(makeFilterChip(topic, () => updateExplore(state, { topics: state.topics.filter((item) => item !== topic) }))));
  if (state.withTopic) chips.append(makeFilterChip(`同时属于 ${state.withTopic}`, () => updateExplore(state, { withTopic: "" })));
  if (state.tag) chips.append(makeFilterChip(state.tag, () => updateExplore(state, { tag: "" }), { tag: true }));
  if (state.category) chips.append(makeFilterChip(state.category, () => updateExplore(state, { category: "" })));
  if (state.year) chips.append(makeFilterChip(state.year, () => updateExplore(state, { year: "" })));
  if (state.series === "series") chips.append(makeFilterChip("仅系列文章", () => updateExplore(state, { series: "" })));
  if (state.series === "standalone") chips.append(makeFilterChip("仅非系列文章", () => updateExplore(state, { series: "" })));
  if (state.read === "read") chips.append(makeFilterChip("只看已读", () => updateExplore(state, { read: "" })));
  if (state.read === "unread") chips.append(makeFilterChip("只看未读", () => updateExplore(state, { read: "" })));
  if (state.level) chips.append(makeFilterChip(LEVEL_LABELS[state.level] ?? "未标注", () => updateExplore(state, { level: "" })));
  if (chips.childElementCount) resultsColumn.append(chips);

  const listing = createElement("div");
  const notice = createElement("div", { className: "search-notice", attrs: { role: "status" } });
  resultsColumn.append(notice, listing);
  const needsBody = Boolean(state.q.trim() && catalog.bodySearchIndex);
  const needsCounts = state.sort === "views";
  const draw = () => {
    const excerpts = new Map();
    const results = searchAndFilter(catalog, state, { bodies: needsBody ? bodyIndex : null, counts: viewCounts, excerpts });
    const totalPages = Math.max(1, Math.ceil(results.length / state.pageSize));
    const currentPage = Math.min(state.page, totalPages);
    const pageResults = results.slice((currentPage - 1) * state.pageSize, currentPage * state.pageSize);
    toolbar.querySelector(".result-count strong").textContent = results.length.toLocaleString("zh-CN");
    panel.querySelector(".filter-apply").textContent = `查看 ${results.length} 篇文章`;
    listing.replaceChildren();
    if (!pageResults.length) {
      const keepQuery = state.q.trim() && chips.childElementCount > 0;
      if (listing.getAttribute("aria-busy") !== "true") listing.append(createElement("div", { className: "empty-state" }, [
        createElement("h2", { text: "没有找到匹配的文章" }),
        keepQuery ? createElement("a", { className: "button button-ghost", text: "清除筛选，保留搜索词",
          href: hrefFor("/explore", new URLSearchParams({ q: state.q })) }) :
          createElement("a", { className: "button button-ghost", text: state.q ? "查看全部文章" : "清除筛选", href: siteRoute("/explore") }),
      ]));
      return;
    }
    const list = createElement("div", { className: "post-list" });
    for (const post of pageResults) list.append(makePostCard(post, {
      exploreState: state, excerpt: excerpts.has(post.id) ? bodyExcerpt(bodyIndex.get(post.id), excerpts.get(post.id)) : null,
    }));
    listing.append(list);
    if (listing.isConnected) SpacesReader.typesetSummaries(list);
    const pagination = makePagination({ current: currentPage, total: totalPages,
      href: page => hrefFor("/explore", exploreParams({ ...state, page })) });
    if (pagination) listing.append(pagination);
  };
  async function loadResults() {
    const bodyTask = needsBody && !bodyIndex;
    const countTask = needsCounts && catalog.readCountsEndpoint && viewCountsNeedRefresh();
    const pending = Boolean(bodyTask || countTask);
    listing.setAttribute("aria-busy", String(pending));
    notice.replaceChildren();
    if (pending) notice.textContent = bodyTask ? "正在搜索正文…" : "正在读取阅读量…";
    else if (needsCounts && !catalog.readCountsEndpoint) notice.textContent = "本站尚未连接阅读量服务，当前按发表时间排列。";
    toolbar.querySelector(".result-count").hidden = pending;
    if (!pending) { draw(); return; }
    const results = await Promise.allSettled([
      bodyTask ? loadBodyIndex(catalog.bodySearchIndex) : null,
      countTask ? loadViewCounts(catalog.readCountsEndpoint) : null,
    ]);
    if (!view.isConnected) return;
    listing.setAttribute("aria-busy", "false");
    toolbar.querySelector(".result-count").hidden = false;
    notice.replaceChildren();
    const errors = [];
    if (results[0].status === "rejected") errors.push("正文索引暂不可用，仅显示索引信息匹配。");
    if (results[1].status === "rejected") errors.push(viewsFetchedAt || viewCounts.size ? "阅读量暂未更新，显示上次统计。" : "阅读量暂不可用，当前按发表时间排列。");
    if (errors.length) notice.append(errors.join(" "), createElement("button", { type: "button", text: "重试", on: { click: loadResults } }));
    else if (needsCounts && !catalog.readCountsEndpoint) notice.textContent = "本站尚未连接阅读量服务，当前按发表时间排列。";
    draw();
  }
  if (needsCounts) view.addEventListener("articleviewchange", () => {
    if (listing.getAttribute("aria-busy") === "true") return;
    draw();
  });
  void loadResults();
  layout.append(panel, resultsColumn);
  view.append(layout, makeFooter());
  return view;
}

function renderTopicDetail(catalog, name, params) {
  const topic = catalog.topics.find((item) => item.name === name);
  const posts = [...catalog.posts]
    .filter((post) => post.topics.includes(name))
    .sort((a, b) => dateNumber(b.date) - dateNumber(a.date));
  if (!topic && !posts.length) return renderNotFound("没有找到这个主题", "它可能已被合并，或链接中的名称发生了变化。", siteRoute("/topics"));

  const rawPage = Math.max(1, Number.parseInt(params.get("page") ?? "1", 10) || 1);
  const pageSize = readPageSize(params);
  const totalPages = Math.max(1, Math.ceil(posts.length / pageSize));
  const page = Math.min(rawPage, totalPages);
  const pagePosts = posts.slice((page - 1) * pageSize, page * pageSize);
  const relatedSeries = catalog.series.filter((series) => series.topic === name).sort((a, b) => b.count - a.count);
  const years = unique(posts.map((post) => post.date.slice(0, 4)).filter(Boolean)).sort();

  const view = createElement("div", { className: "view" });
  const shell = createElement("div", { className: "page-shell" });
  shell.append(createElement("section", { className: "page-hero" }, [
    createElement("p", { className: "eyebrow", text: "Topic coordinate" }),
    createElement("h1", { className: "page-title", text: name }),
    createElement("div", { className: "topic-summary" }, [
      createElement("span", {}, [createElement("strong", { text: posts.length }), "篇文章"]),
      createElement("span", {}, [createElement("strong", { text: relatedSeries.length }), "个系列"]),
      years.length ? createElement("span", {}, [createElement("strong", { text: `${years[0]}—${years.at(-1)}` }), "时间跨度"]) : null,
    ]),
    createElement("div", { className: "inline-actions" }, [
      createElement("a", {
        className: "button button-primary",
        text: "在探索页继续筛选 →",
        href: hrefFor("/explore", (() => { const query = new URLSearchParams(); query.append("topic", name); return query; })()),
      }),
      createElement("a", { className: "button button-ghost", text: "返回主题地图", href: siteRoute("/topics") }),
    ]),
  ]));

  shell.append(makeTopicConnections(catalog, name));
  if (relatedSeries.length) {
    const section = createElement("section", { className: "content-section compact" });
    section.append(createSectionHeading("Related series", "相关系列"));
    const grid = createElement("div", { className: "series-grid" });
    relatedSeries.slice(0, 6).forEach((series) => grid.append(makeSeriesCard(series)));
    section.append(grid);
    shell.append(section);
  }

  const articles = createElement("section", {
    className: "content-section compact",
    id: "page-results",
    attrs: { tabindex: "-1" },
  });
  const articleHeading = createSectionHeading("Articles", `${name}文章`, `最新发表优先 · 第 ${page} / ${totalPages} 页`);
  articleHeading.append(createPageSizeSelect({
    id: "topic-page-size",
    value: pageSize,
    onChange: (nextPageSize) => navigate(
      topicPath(name),
      pageParams(1, nextPageSize),
    ),
  }));
  articles.append(articleHeading);
  const list = createElement("div", { className: "post-list" });
  pagePosts.forEach((post) => list.append(makePostCard(post)));
  articles.append(list);
  const pagination = makePagination({
    current: page,
    total: totalPages,
    href: (nextPage) => hrefFor(
      topicPath(name),
      pageParams(nextPage, pageSize),
    ),
  });
  if (pagination) articles.append(pagination);
  shell.append(articles);
  view.append(shell, makeFooter());
  return view;
}

function renderSeriesIndex(catalog) {
  const view = createElement("div", { className: "view" });
  const shell = createElement("div", { className: "page-shell" });
  shell.append(createElement("section", { className: "page-hero" }, [
    createElement("p", { className: "eyebrow", text: "Connected chapters" }),
    createElement("h1", { className: "page-title", text: "系列书架" }),
    createElement("div", { className: "topic-summary" }, [
      createElement("span", {}, [createElement("strong", { text: catalog.series.length }), "个连续系列"]),
      createElement("span", {}, [
        createElement("strong", { text: catalog.series.reduce((sum, series) => sum + series.count, 0) }),
        "篇系列文章",
      ]),
    ]),
  ]));
  const content = createElement("section", { className: "content-section compact" });
  content.append(createSectionHeading("Collected essays", "沿着问题，慢慢读", "按篇数从多到少排列"));
  const grid = createElement("div", { className: "series-grid" });
  [...catalog.series].sort((a, b) => b.count - a.count || a.name.localeCompare(b.name, "zh-CN"))
    .forEach((series) => grid.append(makeSeriesCard(series)));
  content.append(grid);
  shell.append(content);
  view.append(shell, makeFooter());
  return view;
}

function postsForSeries(catalog, series) {
  const postMap = new Map(catalog.posts.map((post) => [post.id, post]));
  const ordered = series.postIds.map((id) => postMap.get(id)).filter(Boolean);
  if (ordered.length) return ordered;
  const posts = catalog.posts.filter((post) => post.seriesId === series.id || post.series === series.name);
  return posts.sort((a, b) => {
    const aNumbered = a.seriesIndex !== null;
    const bNumbered = b.seriesIndex !== null;
    if (aNumbered !== bNumbered) return aNumbered ? -1 : 1;
    if (aNumbered && a.seriesIndex !== b.seriesIndex) return a.seriesIndex - b.seriesIndex;
    return dateNumber(a.date) - dateNumber(b.date);
  });
}

function renderAbout(catalog) {
  const view = createElement("div", { className: "view" });
  const shell = createElement("div", { className: "page-shell" });
  shell.append(createElement("section", { className: "page-hero" }, [
    createElement("p", { className: "eyebrow", text: "About the index" }),
    createElement("h1", { className: "page-title", text: "一个尊重原作的知识入口" }),
    createElement("p", {
      className: "page-description",
      text: "这个项目源于一个朴素的问题：面对持续十余年的高质量写作，怎样让旧文章仍然容易被找到？",
    }),
  ]));
  const content = createElement("section", { className: "content-section compact" });
  const grid = createElement("div", { className: "about-grid" });
  grid.append(
    createElement("article", { className: "about-card" }, [
      createElement("h2", { text: "为什么做这个索引" }),
      createElement("p", { text: "人工整理帖往往难以长期更新。本项目用可重复运行的规则，持续整理标题、主题、系列与少量短小结，让归档保持可搜索、可浏览。" }),
    ]),
    createElement("article", { className: "about-card" }, [
      createElement("h2", { text: "元数据与 Markdown" }),
      createElement("ul", {}, [
        createElement("li", { text: "保存标题、原文链接、日期、分类、标签、主题与系列信息。" }),
        createElement("li", { text: "仅从明确的小结段落提取有限长度的短摘录。" }),
        createElement("li", { text: "已通过一致性校验的文章提供 Markdown 阅读、下载和复制；每篇保留原文出处与许可说明。" }),
        createElement("li", { text: "正文只做必要的格式转换，保留原始 LaTeX，不做摘要、润色、翻译或重组。" }),
        createElement("li", { text: "阅读进度只保存在当前浏览器，不上传到服务器；读到正文末尾达到 100% 后计入已读。" }),
        createElement("li", { text: "访问量使用 Cloudflare Web Analytics 匿名汇总，不使用 Cookie，也不用于识别个人。" }),
      ]),
    ]),
    createElement("article", { className: "about-card" }, [
      createElement("h2", { text: "如何持续更新" }),
      createElement("p", { text: "自动任务每天检查归档页，只为新增文章补充元数据，并在本地规则下重新分类和生成页面。访问文章页时串行请求并保持间隔，尽量减少对原站的影响。" }),
    ]),
    createElement("article", { className: "about-card" }, [
      createElement("h2", { text: "版权与归属" }),
      createElement("p", { text: "本站是非官方、非商业项目。文章作者为苏剑林，原文许可为 CC BY-NC-ND 2.5 CN；第三方素材依其原有权利声明。署名及许可说明不代表已获得额外授权，也不表示作者为项目背书。引用与讨论请保留原文链接。" }),
      createElement("p", { text: "后续知识问答应标明来源，并区分作者原文与系统解释；不得冒充作者或歪曲作者观点。网站默认提供全站通过校验且未下架、未过期的正文。" }),
      createElement("div", { className: "inline-actions" }, [
        createElement("a", { href: SpacesReader.href("9119"), text: "试读 DDPM →" }),
        createElement("a", { href: SpacesReader.href("11882"), text: "试读自适应梯度算法 →" }),
      ]),
      createElement("div", { className: "inline-actions" }, [
        externalLink("访问科学空间 ↗", "https://spaces.ac.cn/", "button button-primary"),
        externalLink("查看项目源码 ↗", "https://github.com/caojiaolong/spaces-index", "button button-ghost"),
      ]),
    ]),
  );
  content.append(grid);
  shell.append(content);
  view.append(shell, makeFooter());
  return view;
}

function renderNotFound(title = "没有找到这个坐标", copy = "检查链接，或回到探索页继续浏览。", href = siteRoute("/explore")) {
  const view = createElement("div", { className: "view" });
  view.append(createElement("section", { className: "error-state" }, [
    createElement("p", { className: "eyebrow", text: "404 / undefined" }),
    createElement("h1", { text: title }),
    createElement("p", { text: copy }),
    createElement("a", { className: "button button-primary", text: "返回索引", href }),
  ]), makeFooter());
  return view;
}

function routeTitle(parts) {
  if (!parts.length) return "科学空间索引";
  if (parts[0] === "explore") return "探索文章 · 科学空间索引";
  if (parts[0] === "topics") return parts[1] ? `${parts[1]} · 科学空间索引` : "主题地图 · 科学空间索引";
  if (parts[0] === "series") return parts[1] ? "系列阅读 · 科学空间索引" : "系列目录 · 科学空间索引";
  if (parts[0] === "about") return "关于 · 科学空间索引";
  if (parts[0] === "article") return "文章阅读 · 科学空间索引";
  return "未找到 · 科学空间索引";
}

function updateNavigation(parts, params) {
  const root = parts[0] === "article" ? SpacesReader.returnRoute(params.get("from")).slice(1).split(/[/?]/)[0] : (parts[0] ?? "home");
  const current = ["explore", "topics", "series", "about"].includes(root) ? root : "home";
  document.querySelectorAll("[data-nav]").forEach((link) => {
    if (link.dataset.nav === current) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
}

function syncAfterRender(parts) {
  const isExplore = parts[0] === "explore";
  if (!isExplore) closeFilterDrawer({ restoreFocus: false });
  else if (ui.drawerOpen && innerWidth <= 760) {
    document.body.classList.add("drawer-open");
    document.querySelector("#filters-panel")?.classList.add("is-open");
  } else {
    document.body.classList.remove("drawer-open");
    document.querySelector("#filters-panel")?.classList.remove("is-open");
  }

  if (ui.focusAfterRender) {
    const id = ui.focusAfterRender;
    ui.focusAfterRender = null;
    requestAnimationFrame(() => {
      const target = document.getElementById(id);
      if (!target) return;
      target.focus({ preventScroll: true });
      if (target.matches("input[type=search], input[type=text], textarea")) {
        const length = target.value.length;
        target.setSelectionRange(length, length);
      }
    });
  } else if (ui.reopenSelect) {
    const { id, index } = ui.reopenSelect;
    ui.reopenSelect = null;
    document.querySelector(`[data-select-id="${CSS.escape(id)}"]`)?._openSelect(index);
  }
}

function syncSeriesChapter(chapterId, { scroll = false, smooth = false } = {}) {
  const layout = main.querySelector(".series-reading-layout");
  if (!layout) return false;
  const chapter = chapterId ? document.getElementById(`chapter-${chapterId}`) : null;
  const valid = chapter && layout.contains(chapter);
  layout.querySelectorAll("[data-chapter-post]").forEach((link) => {
    if (valid && link.dataset.chapterPost === chapterId) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  });
  // The view stays mounted, so keep article return links in step with its URL.
  main.querySelectorAll(`a[href^="${siteRoute("/article")}"]`).forEach((link) => {
    const [path, query = ""] = link.getAttribute("href").split("?", 2);
    const params = new URLSearchParams(query);
    params.set("from", currentRoute());
    link.setAttribute("href", `${path}?${params}`);
  });
  if (scroll && valid) {
    chapter.scrollIntoView({ block: "start", behavior: smooth && !reduceMotion.matches ? "smooth" : "instant" });
    chapter.focus({ preventScroll: true });
  }
  return Boolean(valid);
}

function renderRoute() {
  if (!ui.catalog) return;
  const { path, parts, params } = parseLocation();
  const hash = currentRoute();
  const routeChanged = ui.lastRoute !== hash;
  if (ui.lastRoute) ui.scrollPositions.set(ui.lastRoute, scrollY);
  const savedScroll = routeChanged ? ui.scrollPositions.get(hash) : undefined;
  const isSeriesDetail = parts[0] === "series" && parts.length === 2;
  // A chapter is a location inside the existing series, not a new page.
  if (routeChanged && isSeriesDetail && ui.lastPath === path && main.querySelector(".series-reading-layout")) {
    ui.lastRoute = hash;
    const located = syncSeriesChapter(params.get("chapter"), { scroll: true, smooth: true });
    if (!located && !params.get("chapter")) scrollTo({ top: savedScroll ?? 0, behavior: "instant" });
    scheduleScrollState();
    return;
  }
  ui.readerCleanup?.();
  ui.readerCleanup = null;
  ui.heroCleanup?.();
  ui.heroCleanup = null;
  const pathChanged = ui.lastPath !== null && ui.lastPath !== path;
  if (pathChanged) clearTimeout(ui.inputTimer);
  const isReader = parts[0] === "article" && parts.length === 2;
  let view;
  if (!parts.length) view = renderHome(ui.catalog);
  else if (parts[0] === "explore" && parts.length === 1) view = renderExplore(ui.catalog, params);
  else if (parts[0] === "topics" && parts.length === 1) view = renderTopicIndex(ui.catalog);
  else if (parts[0] === "topics" && parts.length === 2) {
    const topic = ui.catalog.topics.find(item => item.slug === parts[1]);
    view = renderTopicDetail(ui.catalog, topic?.name ?? parts[1], params);
  }
  else if (parts[0] === "series" && parts.length === 1) view = renderSeriesIndex(ui.catalog);
  else if (parts[0] === "series" && parts.length === 2) view = renderSeriesDetail(ui.catalog, parts[1]);
  else if (parts[0] === "about" && parts.length === 1) view = renderAbout(ui.catalog);
  else if (isReader) {
    view = createElement("div", { className: "view reading-view" });
    view.append(document.querySelector("#reader-template").content.cloneNode(true), makeFooter());
  }
  else view = renderNotFound();

  view.classList.toggle("route-arrival", ui.lastPath !== path);
  const drawerScroll = ui.drawerOpen ? document.querySelector("#filters-panel")?.scrollTop : 0;
  main.replaceChildren(view);
  if (ui.catalog.readCountsEndpoint && (parts[0] === "explore" || view.querySelector("[data-view-count]"))) {
    // Ordinary lists render immediately and keep working if statistics are unavailable.
    void loadViewCounts(ui.catalog.readCountsEndpoint).catch(() => {});
  }
  if (isSeriesDetail) syncSeriesChapter(params.get("chapter"));
  if (!parts.length) ui.heroCleanup = mountHeroMotion(view);
  SpacesReader.typesetSummaries(view);
  document.title = routeTitle(parts);
  updateNavigation(parts, params);
  syncAfterRender(parts);
  if (ui.drawerOpen && drawerScroll) view.querySelector("#filters-panel").scrollTop = drawerScroll;
  ui.lastPath = path;
  ui.lastRoute = hash;
  if (isReader) {
    ui.readerCleanup = SpacesReader.mount(view, parts[1], {
      catalog: ui.catalog, from: params.get("from"), section: params.get("section"), equation: params.get("equation"),
      block: params.get("block"), match: params.get("match"),
      resume: params.get("resume") === "1", percent: getPostProgress(parts[1]),
      onOpen: rememberReadingPost,
      onReady(post) {
        view.querySelector("#reader-progress").append(makePostProgress(post, { valueId: "reading-percent" }));
        if (savedScroll !== undefined && !["section", "equation", "match", "resume"].some(key => params.has(key))) scrollTo({ top: savedScroll, behavior: "instant" });
        scheduleScrollState();
      },
      onProgress: percent => recordReadingProgress(parts[1], percent),
    });
  }
  if (!isReader && savedScroll !== undefined) {
    requestAnimationFrame(() => { scrollTo({ top: savedScroll, behavior: "instant" }); scheduleScrollState(); });
  } else if (isSeriesDetail && params.get("chapter")) {
    requestAnimationFrame(() => {
      if (ui.lastRoute === hash) syncSeriesChapter(params.get("chapter"), { scroll: true });
    });
  } else if (ui.scrollAfterRender) {
    ui.scrollAfterRender = false;
    requestAnimationFrame(() => {
      const target = document.querySelector("#page-results");
      if (!target) return;
      const top = target.getBoundingClientRect().top + scrollY - header.offsetHeight - 16;
      scrollTo({ top: Math.max(0, top), behavior: reduceMotion.matches ? "auto" : "smooth" });
      target.focus({ preventScroll: true });
    });
  } else if (pathChanged) {
    scrollTo({ top: 0, behavior: "instant" });
    main.focus({ preventScroll: true });
  }
  scheduleScrollState();
}

function readStoredTheme() {
  try {
    const stored = localStorage.getItem(THEME_KEY);
    return ["system", "light", "dark"].includes(stored) ? stored : "system";
  } catch {
    return "system";
  }
}

function applyTheme(preference) {
  const resolved = preference === "system" ? (colorScheme.matches ? "dark" : "light") : preference;
  document.documentElement.dataset.theme = resolved;
  document.documentElement.dataset.themePreference = preference;
  const labels = { system: "跟随系统", light: "浅色", dark: "深色" };
  themeLabel.textContent = labels[preference];
  themeButton.setAttribute("aria-label", `颜色主题：${labels[preference]}。点击切换`);
  document.querySelector('meta[name="theme-color"]')?.setAttribute("content", resolved === "dark" ? "#11151e" : "#f7f8fa");
}

function cycleTheme() {
  const current = document.documentElement.dataset.themePreference || readStoredTheme();
  const order = ["system", "light", "dark"];
  const next = order[(order.indexOf(current) + 1) % order.length];
  try { localStorage.setItem(THEME_KEY, next); } catch { /* Storage may be disabled. */ }
  applyTheme(next);
}

let scrollStateFrame = 0;

function syncScrollState() {
  scrollStateFrame = 0;
  const maximum = Math.max(1, document.documentElement.scrollHeight - innerHeight);
  const progress = Math.min(1, Math.max(0, scrollY / maximum));
  const visible = scrollY > Math.max(320, innerHeight * .55);
  header.classList.toggle("is-scrolled", scrollY > 8);
  backToTop.style.setProperty("--scroll-progress", `${progress}turn`);
  backToTop.classList.toggle("is-visible", visible);
  backToTop.setAttribute("aria-hidden", String(!visible));
  backToTop.tabIndex = visible ? 0 : -1;
}

function scheduleScrollState() {
  if (scrollStateFrame) return;
  scrollStateFrame = requestAnimationFrame(syncScrollState);
}

themeButton.addEventListener("click", cycleTheme);
skipLink.addEventListener("click", (event) => {
  event.preventDefault();
  main.focus();
});
colorScheme.addEventListener("change", () => {
  if ((document.documentElement.dataset.themePreference || readStoredTheme()) === "system") applyTheme("system");
});
backToTop.addEventListener("click", () => {
  scrollTo({ top: 0, behavior: reduceMotion.matches ? "auto" : "smooth" });
  setTimeout(() => main.focus({ preventScroll: true }), reduceMotion.matches ? 0 : 360);
});
window.addEventListener("popstate", () => {
  migrateLegacyRoute();
  if (ui.lastRoute !== currentRoute()) renderRoute();
});
window.addEventListener("hashchange", () => {
  if (!location.hash.startsWith("#/")) return;
  migrateLegacyRoute();
  renderRoute();
});
document.addEventListener("click", event => {
  if (event.defaultPrevented || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  const link = event.target.closest?.("a[href]");
  if (!link || link.target || link.hasAttribute("download")) return;
  const url = new URL(link.href);
  if (url.origin !== siteBase.origin || !url.pathname.startsWith(siteBase.pathname) || url.hash) return;
  const route = "/" + url.pathname.slice(siteBase.pathname.length);
  if (route !== "/" && !/^\/(?:explore|topics|article|series|about)(?:\/|$)/.test(route)) return;
  event.preventDefault();
  if (route.startsWith("/article/")) ui.scrollPositions.delete(route + url.search);
  navigate(route, url.searchParams);
});
window.addEventListener("storage", event => {
  if (event.key === LAST_READ_KEY) {
    ui.lastReadPostId = event.newValue;
    const continuation = document.querySelector("#continue-reading");
    if (continuation && ui.catalog) fillContinueReading(continuation, ui.catalog);
    return;
  }
  if (event.key !== READING_PROGRESS_KEY) return;
  mergeReadingProgress(loadReadingProgress());
  const { parts, params } = parseLocation();
  if (parts[0] === "explore" && ["read", "unread"].includes(params.get("read"))) renderRoute();
  else syncPostProgress();
});
window.addEventListener("scroll", scheduleScrollState, { passive: true });
window.addEventListener("resize", () => {
  const panel = document.querySelector("#filters-panel");
  if (innerWidth > 760) {
    if (ui.drawerOpen) closeFilterDrawer({ restoreFocus: false });
    panel?.removeAttribute("inert");
    panel?.setAttribute("aria-hidden", "false");
    panel?.setAttribute("role", "region");
    panel?.removeAttribute("aria-modal");
  } else if (!ui.drawerOpen) {
    panel?.setAttribute("inert", "");
    panel?.setAttribute("aria-hidden", "true");
    panel?.setAttribute("role", "dialog");
    panel?.setAttribute("aria-modal", "true");
  }
  scheduleScrollState();
}, { passive: true });
drawerBackdrop.addEventListener("click", () => closeFilterDrawer());

document.addEventListener("keydown", (event) => {
  if (event.key === "Tab" && ui.drawerOpen) {
    const panel = document.querySelector("#filters-panel");
    const focusable = panel ? [...panel.querySelectorAll("button:not([disabled]), input:not([disabled]), a[href], summary")]
      .filter((element) => element.checkVisibility?.({ contentVisibilityAuto: true }) ?? element.getClientRects().length) : [];
    if (focusable.length) {
      const first = focusable[0];
      const last = focusable.at(-1);
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }
  }
  if ((event.ctrlKey || event.metaKey) && event.key.toLocaleLowerCase() === "k") {
    event.preventDefault();
    if (parseLocation().parts[0] === "explore") document.querySelector("#explore-search")?.focus();
    else {
      ui.focusAfterRender = "explore-search";
      navigate("/explore");
    }
  }
  if (event.key === "Escape" && ui.drawerOpen) closeFilterDrawer();
});

function renderLocalPreviewHelp() {
  main.replaceChildren(createElement("section", { className: "error-state local-preview-help" }, [
    createElement("p", { className: "eyebrow", text: "Local preview" }),
    createElement("h1", { text: "请通过本地 HTTP 服务预览" }),
    createElement("p", {
      text: "直接双击 HTML 会受到浏览器本地文件安全策略限制，页面无法读取 catalog.json。请在仓库目录运行：",
    }),
    createElement("code", {
      className: "preview-command",
      text: "uv run python -m http.server 8000 --directory _site",
    }),
    createElement("p", { text: "然后在浏览器访问 http://127.0.0.1:8000/" }),
  ]));
}

async function start() {
  if ("scrollRestoration" in history) history.scrollRestoration = "manual";
  // Freeze static links before History API navigation changes the document URL.
  for (const scope of [document, document.querySelector("#reader-template").content]) {
    for (const link of scope.querySelectorAll('a[href^="."], link[rel="icon"], .brand-mark img')) {
      const attr = link.tagName === "IMG" ? "src" : "href";
      link.setAttribute(attr, new URL(link.getAttribute(attr), location.href).pathname);
    }
  }
  applyTheme(readStoredTheme());
  void loadGitHubStarCount();
  // Legacy boolean records remain untouched: an original-link click used to
  // count as read, so they cannot establish an actual percentage.
  mergeReadingProgress(loadReadingProgress());
  try { ui.lastReadPostId = localStorage.getItem(LAST_READ_KEY); } catch { /* Storage may be disabled. */ }
  if (location.protocol === "file:") {
    renderLocalPreviewHelp();
    return;
  }
  try {
    const response = await fetch(siteAsset("./catalog.json"), { cache: "no-cache" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const raw = await response.json();
    ui.catalog = normalizeCatalog(raw);
    const validPostIds = new Set(ui.catalog.posts.map((post) => post.id));
    ui.readPostIds = new Set([...ui.readPostIds].filter((postId) => validPostIds.has(postId)));
    const legacyId = new URLSearchParams(location.search).get("article");
    if (currentRoute().split("?")[0] === "/" && /^[1-9]\d*$/.test(legacyId || "")) {
      history.replaceState(null, "", hrefFor(`/article/${legacyId}`));
    }
    migrateLegacyRoute();
    renderRoute();
  } catch (error) {
    console.error("Unable to load catalog", error);
    main.replaceChildren(createElement("section", { className: "error-state" }, [
      createElement("p", { className: "eyebrow", text: "Catalog unavailable" }),
      createElement("h1", { text: "知识坐标暂时无法展开" }),
      createElement("p", { text: "catalog.json 加载失败。请稍后刷新，或前往 GitHub 查看静态元数据。" }),
      externalLink("在 GitHub 查看索引 ↗", "https://github.com/caojiaolong/spaces-index", "button button-primary"),
    ]));
  }
}

start();
scheduleScrollState();
