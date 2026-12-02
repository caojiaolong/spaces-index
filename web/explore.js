/* Explore controls share the same URL state as links, pagination and history. */
function makeTagFilter(catalog, state) {
  const group = createElement("div", { className: "filter-group tag-filter" });
  const input = createElement("input", { id: "tag-filter", className: "text-input", type: "search",
    value: state.tag, placeholder: "搜索标签", attrs: { autocomplete: "off" } });
  const suggestions = createElement("div", { className: "tag-suggestions", attrs: { hidden: true, role: "group", "aria-label": "标签建议" } });
  function apply(tag) {
    updateExplore(state, { tag: tag.trim() }, { focus: "tag-filter" });
  }
  function suggest() {
    const query = normalizeText(input.value.trim());
    const matches = catalog.tagOptions.filter(option => option.key.includes(query)).slice(0, 6);
    suggestions.replaceChildren(...matches.map(({tag, count}) => createElement("button", {
      type: "button", className: "tag-suggestion", on: { click: () => apply(tag) },
    }, [tag, createElement("span", { text: count })])));
    suggestions.hidden = !matches.length;
  }
  input.addEventListener("focus", suggest);
  input.addEventListener("input", suggest);
  input.addEventListener("keydown", event => {
    if (event.key === "ArrowDown" && !event.isComposing) {
      event.preventDefault();
      suggest();
      suggestions.querySelector("button")?.focus();
    }
  });
  const form = createElement("form", { className: "tag-entry", on: { submit: event => {
    event.preventDefault(); apply(input.value);
  } } }, [input, createElement("button", { type: "submit", attrs: { "aria-label": "应用标签筛选" } }, searchIcon())]);
  group.addEventListener("focusout", event => {
    if (!group.contains(event.relatedTarget)) suggestions.hidden = true;
  });
  group.addEventListener("keydown", event => {
    if (event.key === "Escape" && !suggestions.hidden) {
      event.stopPropagation(); input.focus(); suggestions.hidden = true;
    }
  });
  group.append(createElement("label", { className: "filter-label", text: "标签", attrs: { for: input.id } }), form, suggestions);
  return group;
}

function makeYearRange(catalog, state) {
  const years = catalog.posts.map(post => Number(post.date.slice(0, 4))).filter(year => year >= 1000);
  const group = createElement("div", { className: "filter-group year-filter", attrs: { role: "group", "aria-label": "发表年份范围" } });
  if (!years.length) { group.hidden = true; return group; }
  const min = Math.min(...years), max = Math.max(...years);
  const [from, to = from] = state.year.split("-");
  const slider = createElement("div", { className: "year-slider" });
  const value = createElement("span", { className: "year-value" });
  const caption = createElement("div", { className: "year-heading" }, [createElement("span", { className: "filter-label", text: "发表年份" }), value]);
  const handles = [[from || min, "起始年份"], [to || max, "结束年份"]].map(([initial, name], i) =>
    createElement("input", { type: "range", id: i ? "year-to" : "year-from", attrs: { min, max, value: initial, "aria-label": name, disabled: min === max } }));
  const [low, high] = handles;
  function paint() {
    const start = low.valueAsNumber, end = high.valueAsNumber;
    value.textContent = start === end ? String(start) : `${start} — ${end}`;
    slider.style.setProperty("--from", `${100 * (start - min) / (max - min || 1)}%`);
    slider.style.setProperty("--to", `${100 * (end - min) / (max - min || 1)}%`);
    low.style.zIndex = end === max && start === max ? "2" : "";
    low.setAttribute("aria-valuemax", end);
    high.setAttribute("aria-valuemin", start);
  }
  function commit(handle) {
    const year = low.valueAsNumber === min && high.valueAsNumber === max ? "" :
      low.value === high.value ? low.value : `${low.value}-${high.value}`;
    if (year !== state.year) updateExplore(state, { year }, { focus: handle.id });
  }
  handles.forEach(handle => {
    handle.addEventListener("input", () => {
      if (low.valueAsNumber > high.valueAsNumber) handle.value = handle === low ? high.value : low.value;
      paint();
    });
    handle.addEventListener("change", () => commit(handle));
  });
  let drag;
  function move(event) {
    const rect = slider.getBoundingClientRect();
    const year = Math.round(min + Math.max(0, Math.min(1, (event.clientX - rect.left - 8) / (rect.width - 16))) * (max - min));
    if (!drag.handle) {
      if (drag.from === drag.to && year === drag.from) return;
      drag.handle = year < (drag.from + drag.to) / 2 ? low : high;
      drag.handle.focus({ preventScroll: true });
    }
    drag.handle.value = drag.handle === low ? Math.min(year, high.valueAsNumber) : Math.max(year, low.valueAsNumber);
    paint();
  }
  slider.addEventListener("pointerdown", event => {
    if (!event.isPrimary || event.button !== 0 || min === max) return;
    event.preventDefault();
    drag = { from: low.valueAsNumber, to: high.valueAsNumber };
    slider.setPointerCapture(event.pointerId);
    move(event);
  });
  slider.addEventListener("pointermove", event => { if (drag && event.isPrimary) move(event); });
  slider.addEventListener("pointerup", event => {
    if (!drag || !event.isPrimary) return;
    if (drag.handle) commit(drag.handle);
    drag = null;
  });
  slider.addEventListener("pointercancel", () => {
    if (!drag) return;
    low.value = drag.from; high.value = drag.to; drag = null; paint();
  });
  slider.append(...handles); paint();
  group.append(caption, slider);
  return group;
}

let bodyIndexRequest, bodyIndex;
function loadBodyIndex(url) {
  if (!bodyIndexRequest) bodyIndexRequest = fetch(siteAsset(url)).then(async response => {
    if (!response.ok) throw Error("正文索引读取失败");
    // Some static hosts also send Content-Encoding for .gz and fetch decodes it.
    const bytes = new Uint8Array(await response.arrayBuffer());
    const file = new Blob([bytes]);
    const json = bytes[0] === 31 && bytes[1] === 139
      ? await new Response(file.stream().pipeThrough(new DecompressionStream("gzip"))).json()
      : JSON.parse(await file.text());
    bodyIndex = new Map(Object.entries(json.articles).map(([id, entry]) => {
      const blocks = Array.isArray(entry) ? entry : [[null, entry]];
      return [id, { blocks, normalized: normalizeText(blocks.map(([, text]) => text).join(" ")) }];
    }));
    return bodyIndex;
  }).catch(error => { bodyIndexRequest = null; throw error; });
  return bodyIndexRequest;
}
