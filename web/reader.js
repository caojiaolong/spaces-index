"use strict";
(function () {
  let mathReady;
  let mathQueue = Promise.resolve();
  const adaptedMathItems = new WeakSet();
  const countedViews = new Set();
  const viewRequests = new Map();

  function fetchReadCount(endpoint, id) {
    const url = `${endpoint}/${id}`;
    if (viewRequests.has(url)) return viewRequests.get(url);
    const key = `spaces-read-count:${url}`;
    let counted = countedViews.has(url);
    // Reserve the write before sending it so a reload during the request does
    // not submit a second increment when the first response is lost.
    try {
      counted ||= sessionStorage.getItem(key) === "1";
      sessionStorage.setItem(key, "1");
    } catch { /* In-memory deduplication still covers same-page navigation. */ }
    countedViews.add(url);
    const result = fetch(url, {
      method: counted ? "GET" : "POST",
      credentials: "omit",
      cache: "no-store",
      keepalive: !counted,
    }).then(async response => {
      if (!response.ok) return null;
      const { views } = await response.json();
      return Number.isSafeInteger(views) && views >= 0 ? views : null;
    }).catch(() => null).finally(() => viewRequests.delete(url));
    viewRequests.set(url, result);
    return result;
  }
  function compatibleTex(source, display) {
    // Older equation exports use \cdot in this one array preamble.
    const tex = source.includes("\\verb") ? source : source.replace(
      /(^|[^\\])(\\begin\s*\{array\}\s*\{\s*)\\cdot(?=\s*\{20\}\s*\{c\}\s*\})/g, "$1$2*"
    );
    if (!display) return tex;
    // An outer tag closes this legacy numbered block. Preserve all the
    // author-supplied numbers by placing the closing tag on its final row.
    const aligned = /^\s*\\begin\{aligned\}([\s\S]+)\\end\{aligned\}\s*(\\tag\{\d+\})\s*$/.exec(tex);
    if (!aligned || /\\(?:begin|end|verb)\b/.test(aligned[1])) return tex;
    const rows = aligned[1].split(/\\\\/);
    if (rows.length < 2 || !rows.slice(0, -1).every(row => /\\tag\{\d+\}\s*$/.test(row)) ||
        /\\tag\b/.test(rows[rows.length - 1])) return tex;
    return "\\begin{align}" + aligned[1].trimEnd() + aligned[2] + "\\end{align}";
  }

  function ensureMathJax() {
    if (mathReady) return mathReady;
    const packages = ["base", "action", "ams", "amscd", "bbox", "boldsymbol", "braket", "bussproofs", "cancel", "cases",
      "centernot", "color", "colortbl", "empheq", "enclose", "extpfeil", "gensymb", "html", "mathtools", "mhchem",
      "newcommand", "noerrors", "upgreek", "unicode", "verb", "configmacros", "tagformat", "textcomp", "textmacros"];
    window.MathJax = {
      loader: { paths: { fonts: new URL("./vendor/mathjax/extensions", siteBase).href },
        load: [...packages.filter(name => !["base", "ams", "newcommand", "configmacros", "textmacros"].includes(name))
          .map(name => `[tex]/${name}`), "a11y/assistive-mml"] },
      tex: { inlineMath: [["$", "$"], ["\\(", "\\)"]], tags: "ams", processEnvironments: true,
        // Keep the previous extension set, loaded exclusively from local assets.
        // Source \require{AMScd} stays untouched; amscd is already loaded.
        packages,
        textmacros: { packages: { "[+]": ["spaces-text-underscore"] } },
        macros: { require: ["", 1] }, maxBuffer: 20000 },
      output: { font: "mathjax-tex", fontPath: new URL("./vendor/mathjax/tex-font", siteBase).href,
        displayAlign: "center", displayOverflow: "overflow", linebreaks: { inline: false } },
      chtml: { matchFontHeight: false },
      options: { enableMenu: false, enableEnrichment: false, enableSpeech: false, enableBraille: false,
        enableExplorer: false, enableAssistiveMml: true,
        menuOptions: { settings: { enrich: false, speech: false, braille: false, assistiveMml: true } } },
      startup: {
        typeset: false,
        ready() {
          // Identifiers in \text{...} may contain an unescaped underscore.
          // Keep normal subscript parsing in math mode and the original TeX.
          const tex = MathJax._.input.tex;
          new tex.TokenMap.MacroMap("spaces-text-underscore", {
            "_": (parser, char) => { parser.text += char; },
          });
          tex.Configuration.Configuration.create("spaces-text-underscore", {
            parser: "text",
            priority: 0,
            handler: { character: ["spaces-text-underscore"] },
          });
          MathJax.startup.defaultReady();
          const input = MathJax.startup.document.inputJax[0];
          const compile = input.compile.bind(input);
          input.compile = (item, document) => {
            const source = item.math;
            const compatible = compatibleTex(source, item.display);
            if (compatible === source) return compile(item, document);
            adaptedMathItems.add(item);
            item.math = compatible;
            try {
              return compile(item, document);
            } finally {
              item.math = source;
            }
          };
        },
      }
    };

    mathReady = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = siteAsset("./vendor/mathjax/tex-chtml-nofont.js");
      script.onload = () => MathJax.startup.promise.then(resolve, reject);
      script.onerror = () => { mathReady = null; script.remove(); reject(new Error("公式组件加载失败")); };
      document.head.append(script);
    });
    return mathReady;
  }
  function returnRoute(value) {
    const route = typeof value === "string" ? value.replace(/^#/, "") : "";
    const [path, query] = route.split("?", 2);
    if (path === "/") return "/";
    if (!/^\/(?:explore|topics|series)(?:\/[^/\\#?]+)?\/?$/.test(path) ||
        path.split("/").some(part => [".", ".."].includes(safeDecode(part)))) return "/explore/";
    const topic = /^\/topics\/([^/]+)\/?$/.exec(path);
    const target = topic ? topicPath(safeDecode(topic[1])) : path;
    return target.replace(/\/?$/, "/") + (query ? "?" + query : "");
  }
  function summaryMathTarget(node) {
    const source = node.textContent;
    const hasMath = /\$|\\(?:\(|\[|begin\{)/;
    if (!hasMath.test(source)) return null;
    if (!source.endsWith("…") || !source.includes("\\begin{")) return node;
    // A cut-off array can contain complete inner environments. Keep that
    // entire fragment literal while still typesetting any preceding formulas.
    const open = [];
    for (const match of source.matchAll(/\\(begin|end)\{([^{}]+)\}/g)) {
      if (match[1] === "begin") open.push(match);
      else if (open.at(-1)?.[2] === match[2]) open.pop();
    }
    if (!open.length) return node;
    const end = open[0].index;
    const prefix = source.slice(0, end);
    if (!hasMath.test(prefix)) return null;
    const span = document.createElement("span");
    span.textContent = prefix;
    node.replaceChildren(span, source.slice(end));
    return span;
  }
  function typesetSummaries(view) {
    const summaries = [...view.querySelectorAll(".post-summary:not(.body-excerpt)")].map(summaryMathTarget).filter(Boolean);
    if (!summaries.length) return;
    const originals = summaries.map(node => node.textContent);
    // Serialize list rendering with the reader, which owns its equation labels.
    mathQueue = mathQueue.then(async () => {
      if (!summaries[0].isConnected) return;
      await ensureMathJax();
      if (!summaries[0].isConnected) return;
      MathJax.texReset();
      let items;
      try {
        await MathJax.typesetPromise(summaries);
        items = MathJax.startup.document.getMathItemsWithin(summaries);
      } finally {
        MathJax.typesetClear(summaries);
      }
      for (const item of items) {
        const formula = item.typesetRoot;
        if (!formula || item.display === null) continue;
        // A reference to a label in the full article has no number in an excerpt.
        if (formula.querySelector("mjx-merror, [data-mml-node=merror]") || /\\(?:eqref|ref)\{/.test(item.math)) {
          formula.replaceWith(item.start.delim + item.math + item.end.delim);
        }
      }
    }).catch(() => {
      summaries.forEach((node, index) => { node.textContent = originals[index]; });
    });
  }
  function href(id, from) {
    return hrefFor(`/article/${id}`, new URLSearchParams({ from: returnRoute(from) }));
  }
  function readingPercent({ top, bottom, scroll, viewport, insetTop = 0, insetBottom = 0 }) {
    if (![top, bottom, scroll, viewport, insetTop, insetBottom].every(Number.isFinite) || bottom <= top) return 0;
    const visibleBottom = viewport - insetBottom;
    if (bottom <= visibleBottom + .5 && top < visibleBottom) return 100;
    const start = Math.max(0, top + scroll - insetTop);
    const end = bottom + scroll - visibleBottom;
    // Never round 99.x up to completion before the final line is visible.
    return Math.max(0, Math.min(99, Math.floor((scroll - start) / Math.max(1, end - start) * 100)));
  }
  function mount(view, id, options) {
    const controller = new AbortController();
    const { signal } = controller;
    const catalog = options.catalog;
    const from = returnRoute(options.from);
    const current = () => !signal.aborted && view.isConnected;

  const $ = selector => view.querySelector(selector);
  const status = $("#reader-status");
  const articleNode = $("#article");
  const sourceNode = $("#markdown-source");
  const lensNode = $("#ubk-lens");
  const lensTab = $("#show-lens");
  const copyGptLens = $("#copy-gpt-lens");
  const copyAgentSkill = $("#copy-agent-skill");
  const equationReturn = $("#equation-return");
  const lensMeta = catalog.ubkLenses?.[id] || null;
  let lensDataPromise = null;
  let lensRendered = false;
  const STOP_TYPE_LABELS = {
    formula: "核心推导",
    turning_point: "直觉转折",
    concept: "概念锚点",
    definition: "关键定义",
    theorem: "定理结论",
    example: "典型算例",
    algorithm: "算法步骤",
  };
  const RELATION_LABELS = {
    throughline: "跨篇主线",
    prerequisite: "前置基础",
    builds_on: "承接演进",
    extends: "延伸拓展",
    uses: "方法复用",
    contrasts_with: "对比参照",
    contrasts: "对比参照",
    supports: "论证支撑",
    elaborates: "展开阐释",
    instance_of: "概念归属",
    defines: "给出定义",
    generalizes: "推广泛化",
    shared_concept: "共同概念",
  };
  const DISCOURSE_MOVE_LABELS = {
    problem_framing: "问题引入",
    chapter_setup: "背景铺垫",
    argument_support: "论据支撑",
    derivation_step: "公式推导",
    claim_statement: "核心论断",
    method_proposal: "方法提出",
    comparison_analysis: "对比分析",
    limitation_discussion: "边界与局限",
    conclusion_summary: "归纳小结",
    definition_introduction: "概念定义",
    intuition_building: "直觉解释",
  };
  const DISCOURSE_FUNC_LABELS = {
    explanation: "原理阐释",
    contrast: "对比转折",
    proof: "严格证明",
    derivation: "代数推导",
    evidence_report: "实验/图表",
    definition: "定义设定",
    summary: "阶段小结",
    description: "背景说明",
    elaboration: "细节展开",
  };
  function publicLensBaseUrl() {
    try {
      const resolved = new URL(siteAsset("./"), location.href);
      if (resolved.protocol === "https:" && !/^(localhost|127\.0\.0\.1|\[::1\])$/i.test(resolved.hostname)) {
        return resolved.href.replace(/\/$/, "");
      }
    } catch { /* Fall back to canonical public mirror on localhost/file:. */ }
    return "https://caojiaolong.github.io/spaces-index";
  }
  function formatAgentConnectGuide(articleTitle) {
    const base = publicLensBaseUrl();
    const skillUrl = `${base}/skills/spaces-index/SKILL.md`;
    return [
      `# 本地 Coding Agent 零安装直连科学空间（基于 Understand Book .ubk 预构建语义底座）`,
      ``,
      `无需打开网页、无需安装 MCP 二进制、无需下载几百兆仓库。本地 Antigravity / Codex / Claude Code / Cursor 可直接通过静态 HTTPS 接口按需读取全站校验原文 + 495 篇大模型专题 .ubk 预构建知识图谱（概念与关系边、核心论断 Claims、Pass-1 逐段论证脉络、公式符号字典）：`,
      ``,
      `## 方式一：一行命令装入本地 Agent Skill（永久生效，零依赖）`,
      `- Antigravity / Gemini CLI:`,
      `  mkdir -p ~/.gemini/skills/spaces-index && curl -fsSL ${skillUrl} -o ~/.gemini/skills/spaces-index/SKILL.md`,
      `- Codex CLI:`,
      `  mkdir -p ~/.codex/skills/spaces-index && curl -fsSL ${skillUrl} -o ~/.codex/skills/spaces-index/SKILL.md`,
      `- Claude Code:`,
      `  mkdir -p ~/.claude/skills/spaces-index && curl -fsSL ${skillUrl} -o ~/.claude/skills/spaces-index/SKILL.md`,
      `- Windows PowerShell (Antigravity / Codex / Claude 通用):`,
      `  New-Item -ItemType Directory -Force "$HOME/.agents/skills/spaces-index" | Out-Null; Invoke-WebRequest "${skillUrl}" -OutFile "$HOME/.agents/skills/spaces-index/SKILL.md"`,
      ``,
      `## 方式二：直接粘贴给本地 Agent 立即查询本篇（《${articleTitle}》#${id}）`,
      `请直接用联网/HTTP 工具按需读取以下同源静态接口（严格区分苏剑林老师 CC BY-NC-ND 2.5 CN 原文与 .ubk 系统辅助解读）：`,
      `1. 本篇 .ubk 全量预构建语义包（含核心论断 claims、Pass-1 逐段论证链 discourse、概念图谱 conceptEdges、关键停靠点 keyStops、公式符号字典 formulas）：`,
      `   ${base}/lens/${id}.json`,
      `2. 本篇经过公式一致性校验的完整 LaTeX Markdown 原文：`,
      `   ${base}/mirror/${id}/article.md`,
      `3. 跨篇 495 篇专题主线与 6,500+ 概念路由总索引：`,
      `   ${base}/lens/index.json`,
      ``,
      `（如需完全断网离线 SQLite FTS5 秒级检索或交互式数学可视化阅读器，可前往 https://github.com/adaelon/understand-book-hub 下载单文件 .ubk 书包）`,
    ].join("\n");
  }
  function makeEl(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }
  function cleanLensTex(raw) {
    return String(raw || "")
      .replace(/\\label\s*\{[^{}]*\}/g, "")
      .replace(/\\tag\*?\s*\{[^{}]*\}/g, "")
      .trim();
  }
  function wrapDisplayTex(raw) {
    const tex = cleanLensTex(raw);
    if (!tex) return "";
    if (/^(?:\$\$|\\\[|\\\(|\$)/.test(tex)) return tex;
    if (/^\\begin\{aligned\*?\}/.test(tex)) return `$$${tex}$$`;
    if (/^\\begin\{(?:equation|align|gather)\*?\}/.test(tex)) {
      return tex
        .replace(/^\\begin\{(equation|align|gather)\}/, "\\begin{$1*}")
        .replace(/\\end\{(equation|align|gather)\}\s*$/, "\\end{$1*}");
    }
    return `$$${tex}$$`;
  }
  function wrapSymbolTex(raw) {
    const sym = cleanLensTex(raw);
    if (!sym) return "";
    if (/^(?:\$|\\\()/.test(sym)) return sym;
    if (/[\u4e00-\u9fff]/.test(sym) && !/[\\^_{}=]/.test(sym)) return sym;
    return `$${sym}$`;
  }
  function fetchLensData() {
    if (!lensMeta) return Promise.resolve(null);
    if (!lensDataPromise) {
      lensDataPromise = fetch(siteAsset(`./lens/${id}.json`), { cache: "no-store", signal })
        .then(res => (res.ok ? res.json() : null))
        .catch(() => null);
    }
    return lensDataPromise;
  }
  function formatLensAppendix(data) {
    if (!data) return "";
    const lines = [
      "",
      "",
      "---",
      "",
      "## 附：Understand Book (.ubk) 预构建结构化导读参考（系统辅助解读，非原作者正文）",
    ];
    if (data.partHeading) lines.push(`- 所属专题脉络：${data.partHeading}`);
    if (data.topConcepts?.length) lines.push(`- 核心概念：${data.topConcepts.slice(0, 14).join("、")}`);
    if (data.claims?.length) {
      lines.push("", "### 核心论断 (Claims)");
      for (const cl of data.claims.slice(0, 12)) {
        lines.push(`- [${cl.section || "正文"}] ${cl.text}`);
      }
    }
    if (data.discourse?.length) {
      lines.push("", "### Pass-1 逐段论证推进脉络");
      for (const d of data.discourse.slice(0, 16)) {
        const move = DISCOURSE_MOVE_LABELS[d.rhetoricalMove] || DISCOURSE_FUNC_LABELS[d.localFunction] || d.mode || "论证步骤";
        lines.push(`- [${d.section || "正文"} · ${move}] ${d.summary}`);
      }
    }
    if (data.keyStops?.length) {
      lines.push("", "### 关键推导停靠点");
      for (const stop of data.keyStops.slice(0, 8)) {
        lines.push(`- [${stop.section || "正文"}] ${stop.title}：${stop.reason}`);
      }
    }
    if (data.formulas?.length) {
      lines.push("", "### 核心公式符号速查");
      for (const f of data.formulas.slice(0, 24)) {
        const params = (f.parameters || []).map(p => `${p.symbol}: ${p.meaning}`).join("；");
        lines.push(`- [${f.section || "正文"}] ${f.meaning}${params ? `（符号：${params}）` : ""}`);
      }
    }
    return lines.join("\n");
  }
  let hideGptSelection = () => {};
  let disposeGpt = () => {};
  const equationPreview = document.createElement("aside");
  equationPreview.id = "equation-preview";
  equationPreview.className = "equation-preview";
  equationPreview.setAttribute("role", "tooltip");
  equationPreview.hidden = true;
  document.body.append(equationPreview);
  let previewOrigin, previewTimer, previewHideTimer;
  function hideEquationPreview() {
    clearTimeout(previewTimer); clearTimeout(previewHideTimer);
    if (previewOrigin?.getAttribute("aria-describedby") === equationPreview.id) previewOrigin.removeAttribute("aria-describedby");
    previewOrigin = null;
    equationPreview.hidden = true;
    equationPreview.replaceChildren();
  }
  function showEquationPreview(link) {
    if (!current() || articleNode.hidden) return;
    const target = document.getElementById(link.dataset.equation);
    if (!target || !articleNode.contains(target)) return;
    const formula = target.closest("mjx-container");
    if (!formula) return;
    hideEquationPreview();
    previewOrigin = link;
    const heading = document.createElement("div"); heading.className = "equation-preview-heading";
    const label = document.createElement("strong"); label.textContent = link.dataset.equationLabel || "公式预览";
    const hint = document.createElement("span"); hint.textContent = "点击编号跳转";
    heading.append(label, hint);
    const content = document.createElement("div"); content.className = "equation-preview-content";
    const clone = formula.cloneNode(true);
    // Reuse the already typeset formula, keeping source labels and the original
    // MathJax document untouched. A preview must never become an anchor target.
    for (const node of [clone, ...clone.querySelectorAll("*")]) {
      for (const name of ["id", "tabindex", "href", "data-equation", "aria-describedby"]) node.removeAttribute(name);
    }
    clone.removeAttribute("aria-label");
    content.append(clone);
    equationPreview.append(heading, content);
    equationPreview.style.width = "";
    equationPreview.hidden = false;
    // Fit ordinary equations without cutting off their right-hand side; long
    // derivations remain scrollable without shrinking the formula's type.
    equationPreview.style.width = `${Math.min(innerWidth - 24, Math.max(320, Math.min(760, clone.scrollWidth + 54)))}px`;
    link.setAttribute("aria-describedby", equationPreview.id);
    const box = link.getBoundingClientRect(), popup = equationPreview.getBoundingClientRect();
    const margin = 12, minTop = (document.querySelector("#site-header")?.getBoundingClientRect().bottom || 0) + margin;
    const below = box.bottom + margin;
    const top = below + popup.height < innerHeight - margin ? below : box.top - popup.height - margin;
    equationPreview.style.left = `${Math.max(margin, Math.min(innerWidth - popup.width - margin, box.left + box.width / 2 - popup.width / 2))}px`;
    equationPreview.style.top = `${Math.max(minTop, Math.min(innerHeight - popup.height - margin, top))}px`;
  }
  function queueEquationPreview(link) {
    clearTimeout(previewTimer); clearTimeout(previewHideTimer);
    previewTimer = setTimeout(() => showEquationPreview(link), 180);
  }
  function leaveEquationPreview() {
    clearTimeout(previewTimer);
    previewHideTimer = setTimeout(hideEquationPreview, 140);
  }
  equationPreview.addEventListener("pointerenter", () => clearTimeout(previewHideTimer), { signal });
  equationPreview.addEventListener("pointerleave", leaveEquationPreview, { signal });
  addEventListener("scroll", hideEquationPreview, { passive: true, signal });
  addEventListener("resize", hideEquationPreview, { signal });
  document.addEventListener("keydown", event => { if (event.key === "Escape") hideEquationPreview(); }, { signal });
  const imageViewer = $("#image-viewer");
  const viewerImage = $("#image-viewer-image");
  const viewerSize = $("#image-viewer-size");
  const viewerStage = $(".image-viewer-stage");
  const viewerZoomIn = $("#image-viewer-zoom-in");
  const viewerZoomOut = $("#image-viewer-zoom-out");
  let imageOrigin;
  let imageOffset = 0;
  let imageScale = 1, fitScale = 1, panX = 0, panY = 0;
  let fittingImage = true;
  let imageDrag;
  const imageReady = () => imageViewer.open && viewerImage.complete && viewerImage.naturalWidth > 0;
  const clamp = (value, limit) => Math.max(-limit, Math.min(limit, value));
  function panLimits() {
    return { x: Math.max(0, (viewerImage.naturalWidth * imageScale - viewerStage.clientWidth + 32) / 2),
      y: Math.max(0, (viewerImage.naturalHeight * imageScale - viewerStage.clientHeight + 32) / 2) };
  }
  function paintImage() {
    if (!imageReady()) return;
    const limits = panLimits();
    panX = clamp(panX, limits.x); panY = clamp(panY, limits.y);
    viewerImage.style.transform = `translate(-50%, -50%) translate(${panX}px, ${panY}px) scale(${imageScale})`;
    viewerImage.style.visibility = "visible";
    $("#image-viewer-scale").textContent = `${Math.round(imageScale * 100)}%`;
    viewerZoomOut.disabled = imageScale <= Math.min(.1, fitScale) + .00001;
    viewerZoomIn.disabled = imageScale >= 5 - .00001;
    viewerSize.disabled = false;
    viewerSize.textContent = fittingImage ? "原始尺寸" : "适应窗口";
    viewerSize.setAttribute("aria-pressed", String(!fittingImage));
    viewerStage.classList.toggle("can-pan", limits.x > 0 || limits.y > 0);
  }
  function layoutImage() {
    if (!imageReady()) return;
    fitScale = Math.min(1, Math.max(1, viewerStage.clientWidth - 32) / viewerImage.naturalWidth,
      Math.max(1, viewerStage.clientHeight - 32) / viewerImage.naturalHeight);
    viewerImage.style.width = `${viewerImage.naturalWidth}px`;
    viewerImage.style.height = `${viewerImage.naturalHeight}px`;
    if (fittingImage) { imageScale = fitScale; panX = 0; panY = 0; }
    else imageScale = Math.max(Math.min(.1, fitScale), imageScale);
    paintImage();
  }
  function zoomImage(scale, clientX, clientY) {
    if (!imageReady()) return;
    const next = Math.max(Math.min(.1, fitScale), Math.min(5, scale));
    const box = viewerStage.getBoundingClientRect();
    const x = clientX == null ? 0 : clientX - box.left - box.width / 2;
    const y = clientY == null ? 0 : clientY - box.top - box.height / 2;
    // Keep the image point beneath the pointer stationary while zooming.
    panX = x - (x - panX) * next / imageScale;
    panY = y - (y - panY) * next / imageScale;
    imageScale = next; fittingImage = false;
    paintImage();
  }
  function fitImage() {
    fittingImage = true; layoutImage();
  }
  function endImageDrag() {
    const pointerId = imageDrag?.id;
    imageDrag = null;
    viewerStage.classList.remove("is-dragging");
    if (pointerId != null && viewerStage.hasPointerCapture(pointerId)) viewerStage.releasePointerCapture(pointerId);
  }
  viewerImage.addEventListener("load", layoutImage, { signal });
  viewerImage.addEventListener("error", () => {
    if (imageViewer.open) $("#image-viewer-title").textContent = "图片未能加载";
  }, { signal });
  const imageResize = new ResizeObserver(layoutImage);
  imageResize.observe(viewerStage);
  function openImage(image) {
    imageOrigin = image;
    imageOffset = image.getBoundingClientRect().top;
    fittingImage = true; panX = 0; panY = 0;
    viewerImage.style.visibility = "hidden";
    viewerZoomIn.disabled = viewerZoomOut.disabled = viewerSize.disabled = true;
    $("#image-viewer-scale").textContent = "—";
    $("#image-viewer-title").textContent = "图片预览";
    viewerImage.referrerPolicy = "no-referrer";
    viewerImage.src = image.currentSrc || image.src;
    viewerImage.alt = image.alt;
    $("#image-viewer-original").href = image.dataset.originalSrc || image.src;
    const caption = image.closest(".reader-figure")?.querySelector(".image-caption")?.textContent || image.alt;
    $("#image-viewer-caption").textContent = caption;
    $("#image-viewer-caption").hidden = !caption;
    viewerSize.textContent = "原始尺寸";
    viewerSize.setAttribute("aria-pressed", "false");
    imageViewer.showModal();
    document.body.classList.add("image-viewer-open");
    layoutImage();
  }
  $("#image-viewer-close").addEventListener("click", () => imageViewer.close(), { signal });
  imageViewer.addEventListener("close", () => {
    endImageDrag();
    document.body.classList.remove("image-viewer-open");
    if (current() && imageOrigin?.isConnected) {
      imageOrigin.focus({ preventScroll: true });
      scrollTo({ top: scrollY + imageOrigin.getBoundingClientRect().top - imageOffset, behavior: "instant" });
    }
  }, { signal });
  imageViewer.addEventListener("click", event => {
    const box = imageViewer.getBoundingClientRect();
    if (event.target === imageViewer && (event.clientX < box.left || event.clientX > box.right ||
        event.clientY < box.top || event.clientY > box.bottom)) imageViewer.close();
  }, { signal });
  viewerSize.addEventListener("click", () => {
    if (fittingImage) zoomImage(1);
    else fitImage();
  }, { signal });
  viewerZoomIn.addEventListener("click", () => zoomImage(imageScale * 1.25), { signal });
  viewerZoomOut.addEventListener("click", () => zoomImage(imageScale / 1.25), { signal });
  viewerStage.addEventListener("wheel", event => {
    event.preventDefault();
    const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? viewerStage.clientHeight : 1);
    zoomImage(imageScale * Math.exp(clamp(-delta * .002, 1)), event.clientX, event.clientY);
  }, { signal, passive: false });
  viewerStage.addEventListener("pointerdown", event => {
    if (!event.isPrimary || event.button !== 0 || !imageReady() || !viewerStage.classList.contains("can-pan")) return;
    event.preventDefault();
    viewerStage.focus({ preventScroll: true });
    imageDrag = { id: event.pointerId, x: event.clientX, y: event.clientY, panX, panY };
    viewerStage.setPointerCapture(event.pointerId);
    viewerStage.classList.add("is-dragging");
  }, { signal });
  viewerStage.addEventListener("pointermove", event => {
    if (!imageDrag || imageDrag.id !== event.pointerId) return;
    panX = imageDrag.panX + event.clientX - imageDrag.x;
    panY = imageDrag.panY + event.clientY - imageDrag.y;
    paintImage();
  }, { signal });
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
    viewerStage.addEventListener(type, event => {
      if (imageDrag?.id === event.pointerId) endImageDrag();
    }, { signal });
  }
  imageViewer.addEventListener("keydown", event => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    if (["+", "=", "-", "0"].includes(event.key)) {
      event.preventDefault();
      if (event.key === "0") fitImage();
      else zoomImage(imageScale * (event.key === "-" ? .8 : 1.25));
    } else if (event.target === viewerStage && event.key.startsWith("Arrow")) {
      event.preventDefault();
      if (event.key === "ArrowLeft") panX += 40;
      if (event.key === "ArrowRight") panX -= 40;
      if (event.key === "ArrowUp") panY += 40;
      if (event.key === "ArrowDown") panY -= 40;
      paintImage();
    }
  }, { signal });
  articleNode.addEventListener("click", event => {
    if (event.target.tagName !== "IMG" || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault(); openImage(event.target);
  }, { signal });
  articleNode.addEventListener("keydown", event => {
    if (event.target.tagName !== "IMG" || !["Enter", " "].includes(event.key)) return;
    event.preventDefault(); openImage(event.target);
  }, { signal });
  const equationOrigins = [];
  const mirrorFor = articleId => catalog.posts.find(post => post.id === articleId)?.mirror;
  const minReadingSize = 14, maxReadingSize = 22;
  let readingSize = 18;
  let refreshReadingLayout = () => {};
  let flushReadingProgress = () => {};
  let readingResize;
  let inlineFormulas = [];
  function fitInlineMath() {
    if (!current() || articleNode.hidden) return;
    // Normal inline math keeps MathJax's baseline. Only overlong expressions
    // become scrollable, so clipping never disturbs ordinary subscripts.
    const overflow = inlineFormulas.map(formula => ({ formula,
      wide: formula.querySelector("mjx-math").getBoundingClientRect().width > formula.clientWidth + 1 }));
    for (const { formula, wide } of overflow) formula.classList.toggle("math-inline-overflow", wide);
  }
  const mathResize = new ResizeObserver(fitInlineMath);
  mathResize.observe(articleNode);
  try { readingSize = Number(localStorage.getItem("spaces-reader-font")) || 18; } catch { /* Default size. */ }
  function resizeText(delta) {
    readingSize = Math.max(minReadingSize, Math.min(maxReadingSize, readingSize + delta));
    articleNode.style.setProperty("--reading-size", `${readingSize}px`);
    $("#font-smaller").disabled = readingSize <= minReadingSize;
    $("#font-larger").disabled = readingSize >= maxReadingSize;
    try { localStorage.setItem("spaces-reader-font", String(readingSize)); } catch { /* Optional preference. */ }
    requestAnimationFrame(refreshReadingLayout);
  }
  resizeText(0);
  $("#font-smaller").addEventListener("click", () => resizeText(-1));
  $("#font-larger").addEventListener("click", () => resizeText(1));
  const familyKey = "spaces-reader-font-family";
  const families = [{ value: "default", label: "默认" }, { value: "hei", label: "黑体" },
    { value: "song", label: "宋体" }, { value: "kai", label: "楷体" }];
  let preferredFamily;
  try { preferredFamily = localStorage.getItem(familyKey); } catch { /* Use the default font. */ }
  articleNode.dataset.font = families.find(family => family.value === preferredFamily)?.value || "default";
  $(".reading-family").append(createSelect({
    id: "reader-font-family", label: "正文字体", value: articleNode.dataset.font, options: families,
    updatesInPlace: true, alignEnd: true,
    onChange(value) {
      articleNode.dataset.font = value;
      try { localStorage.setItem(familyKey, value); } catch { /* Apply for this article. */ }
      requestAnimationFrame(() => { fitInlineMath(); refreshReadingLayout(); });
    },
  }));
  const inlineTools = matchMedia("(max-width: 1150px)");
  $("#toc-panel").open = !inlineTools.matches;
  inlineTools.addEventListener("change", event => { $("#toc-panel").open = !event.matches; }, { signal });
  let activePane = "reading";
  function setEquationReturnLabel(text) {
    const arrow = makeEl("span", "", "↩");
    arrow.setAttribute("aria-hidden", "true");
    equationReturn.replaceChildren(arrow, ` ${text}`);
  }
  function showPane(mode) {
    activePane = mode;
    hideEquationPreview();
    hideGptSelection();
    articleNode.hidden = mode !== "reading";
    sourceNode.hidden = mode !== "source";
    lensNode.hidden = mode !== "lens";
    const targetPane = mode === "source" ? sourceNode : mode === "lens" ? lensNode : articleNode;
    targetPane.classList.add("reader-switched");
    $("#show-reading").setAttribute("aria-pressed", String(mode === "reading"));
    $("#show-source").setAttribute("aria-pressed", String(mode === "source"));
    lensTab.setAttribute("aria-pressed", String(mode === "lens"));
    equationReturn.hidden = mode !== "reading" || !equationOrigins.length;
    if (mode === "source") sourceNode.focus();
    else if (mode === "lens") {
      void ensureLensRendered();
      lensNode.focus({ preventScroll: true });
    } else {
      requestAnimationFrame(refreshReadingLayout);
    }
  }
  function showSource(show) {
    showPane(show ? "source" : "reading");
  }
  let highlightedEquation;
  let highlightTimer;
  const scrollBehavior = () => matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth";
  function highlightEquation(destination) {
    highlightedEquation?.classList.remove("is-equation-target");
    clearTimeout(highlightTimer);
    highlightedEquation = destination;
    destination.classList.add("is-equation-target");
    highlightTimer = setTimeout(() => destination.classList.remove("is-equation-target"), 3000);
  }
  function jumpToBodyBlock(blockIndex, origin) {
    hideEquationPreview();
    const target = articleNode.querySelector(`[data-body-block="${blockIndex}"]`);
    if (!target) {
      showPane("reading");
      return;
    }
    const crossPane = activePane !== "reading";
    if (origin) {
      equationOrigins.push({
        link: origin,
        offset: origin.getBoundingClientRect().top,
        left: scrollX,
        pane: activePane,
      });
      setEquationReturnLabel("返回导读处");
    }
    showPane("reading");
    highlightEquation(target);
    target.scrollIntoView({ block: "start", behavior: crossPane ? "instant" : scrollBehavior() });
    target.tabIndex = -1;
    target.focus({ preventScroll: true });
    requestAnimationFrame(refreshReadingLayout);
  }
  function jumpToEquation(targetId, origin) {
    hideEquationPreview();
    if (!targetId?.startsWith("mjx-eqn:")) return;
    const target = document.getElementById(targetId);
    if (!target || !articleNode.contains(target)) {
      status.textContent = "未找到对应公式，请结合 Markdown 源码或原文阅读。";
      return;
    }
    if (origin) {
      // Keep the reference's viewport offset so returning also survives font
      // changes and late image layout shifts. No extra SPA history entries.
      equationOrigins.push({ link: origin, offset: origin.getBoundingClientRect().top, left: scrollX, pane: "reading" });
      setEquationReturnLabel("返回引用处");
    }
    showSource(false);
    const formula = target.closest("mjx-container");
    const destination = formula?.closest(".math-scroll") || formula || target;
    highlightEquation(destination);
    destination.scrollIntoView({ block: "start", behavior: scrollBehavior() });
    (formula || destination).focus({ preventScroll: true });
    requestAnimationFrame(refreshReadingLayout);
  }
  equationReturn.addEventListener("click", () => {
    const origin = equationOrigins.pop();
    const targetPane = origin?.pane || "reading";
    const crossPane = activePane !== targetPane;
    showPane(targetPane);
    if (!origin?.link.isConnected) return;
    requestAnimationFrame(() => {
      if (!current() || !origin.link.isConnected) return;
      const top = scrollY + origin.link.getBoundingClientRect().top - origin.offset;
      origin.link.focus({ preventScroll: true });
      scrollTo({ top, left: origin.left, behavior: crossPane ? "instant" : scrollBehavior() });
      highlightEquation(origin.link.closest("mjx-container") || origin.link);
      requestAnimationFrame(refreshReadingLayout);
    });
  }, { signal });
  async function ensureLensRendered() {
    if (lensRendered || !lensMeta) return;
    lensRendered = true;
    const loading = makeEl("p", "ubk-lens-empty", "正在载入预构建公式符号与跨篇导读…");
    lensNode.replaceChildren(loading);
    const data = await fetchLensData();
    if (!current()) return;
    if (!data) {
      lensRendered = false;
      lensNode.replaceChildren(makeEl("p", "ubk-lens-empty", "导读数据暂不可用，请直接阅读经过校验的原文。"));
      return;
    }
    const rootFrag = document.createDocumentFragment();

    // 1. Attribution & Zero-Install Local Coding Agent Connect Card
    const banner = makeEl("aside", "ubk-lens-banner");
    const bannerHead = makeEl("div", "ubk-lens-banner-head");
    const badgeText = data.partHeading
      ? `UBK.V1 预构建语义底座 · ${data.partHeading}`
      : "UBK.V1 预构建语义底座 · 系统辅助解读";
    bannerHead.append(makeEl("span", "ubk-lens-badge", badgeText));
    const links = makeEl("div", "ubk-lens-links");
    const skillLink = makeEl("a", "", "零安装 SKILL.md ↗");
    skillLink.href = siteAsset("./skills/spaces-index/SKILL.md");
    skillLink.target = "_blank";
    skillLink.rel = "noopener noreferrer";
    const hubLink = makeEl("a", "", "下载单文件 .ubk 书包 ↗");
    hubLink.href = data.attribution?.hubUrl || "https://github.com/adaelon/understand-book-hub";
    hubLink.target = "_blank";
    hubLink.rel = "noopener noreferrer";
    const appLink = makeEl("a", "", "Understand Book 阅读器 ↗");
    appLink.href = data.attribution?.readerUrl || "https://github.com/adaelon/understand-book";
    appLink.target = "_blank";
    appLink.rel = "noopener noreferrer";
    links.append(skillLink, hubLink, appLink);
    bannerHead.append(links);

    const agentBar = makeEl("div", "ubk-agent-bar");
    const agentDesc = makeEl(
      "span",
      "",
      "本地 Agent 原生直连：无需打开网页、无需安装 MCP 或下载整库，Antigravity / Codex / Claude Code / Cursor 可零安装按需拉取全站原文 + 概念图谱 + 核心论断 + Pass-1 论证链 + 公式符号字典。"
    );
    const agentBtn = makeEl("button", "ubk-agent-copy", "复制本地 Agent 零安装接入指令");
    agentBtn.type = "button";
    agentBtn.addEventListener("click", async () => {
      const guide = formatAgentConnectGuide(data.title || "");
      try {
        await SpacesMirror.copy(guide);
        agentBtn.textContent = "已复制 Agent 零安装指令 ✓";
        setTimeout(() => {
          if (current()) agentBtn.textContent = "复制本地 Agent 零安装接入指令";
        }, 2400);
      } catch {
        $("#copy-agent-skill")?.click();
      }
    }, { signal });
    agentBar.append(agentDesc, agentBtn);

    banner.append(
      bannerHead,
      makeEl(
        "div",
        "",
        data.attribution?.notice ||
          "本面板数据由 Understand Book (.ubk, ubk.v1) 自动预构建生成，属于系统辅助解读，非苏剑林老师撰写，亦不改动任何正文或 Markdown 原文。"
      ),
      agentBar
    );
    rootFrag.append(banner);

    // Sub-navigation tabs across all 4 .ubk prebuilt layers
    const subNav = makeEl("div", "ubk-subnav");
    subNav.setAttribute("role", "tablist");
    subNav.setAttribute("aria-label", "UBK 预构建知识层");
    const overviewPane = makeEl("div", "ubk-subpane ubk-lens");
    const claimsPane = makeEl("div", "ubk-subpane ubk-lens");
    const discoursePane = makeEl("div", "ubk-subpane ubk-lens");
    const formulasPane = makeEl("div", "ubk-subpane ubk-lens");
    claimsPane.hidden = true;
    discoursePane.hidden = true;
    formulasPane.hidden = true;

    const subDefs = [
      { id: "overview", label: `概念图谱 & 跨篇导读 (${data.concepts?.length || data.topConcepts?.length || 0})`, pane: overviewPane },
      { id: "claims", label: `核心论断 Claims (${data.claims?.length || 0})`, pane: claimsPane },
      { id: "discourse", label: `Pass-1 论证脉络 (${data.discourse?.length || 0})`, pane: discoursePane },
      { id: "formulas", label: `公式符号字典 (${data.formulas?.length || 0})`, pane: formulasPane },
    ];
    const subBtns = [];
    const typesetPanes = new Set();
    const mathTargets = [];
    function typesetSubPane(targetId) {
      if (typesetPanes.has(targetId)) return;
      const def = subDefs.find(item => item.id === targetId);
      if (!def) return;
      typesetPanes.add(targetId);
      mathQueue = mathQueue.catch(() => {}).then(async () => {
        if (!current() || !def.pane.isConnected) return;
        await ensureMathJax();
        if (!current()) return;
        await MathJax.typesetPromise([def.pane]);
        for (const item of MathJax.startup.document.getMathItemsWithin([def.pane])) {
          const formula = item.typesetRoot;
          if (!formula || item.display === null) continue;
          if (formula.querySelector("mjx-merror, [data-mml-node='merror']")) {
            formula.replaceWith(item.start.delim + item.math + item.end.delim);
          }
        }
        for (const dup of def.pane.querySelectorAll("[id^='mjx-eqn:']")) {
          dup.removeAttribute("id");
        }
      });
    }
    function selectSubPane(targetId) {
      for (const def of subDefs) {
        const active = def.id === targetId;
        def.pane.hidden = !active;
      }
      for (const btn of subBtns) {
        btn.setAttribute("aria-selected", String(btn.dataset.subpane === targetId));
      }
      typesetSubPane(targetId);
    }
    for (const def of subDefs) {
      const btn = makeEl("button", "ubk-subtab", def.label);
      btn.type = "button";
      btn.dataset.subpane = def.id;
      btn.setAttribute("role", "tab");
      btn.setAttribute("aria-selected", String(def.id === "overview"));
      btn.addEventListener("click", () => selectSubPane(def.id), { signal });
      subBtns.push(btn);
      subNav.append(btn);
    }
    rootFrag.append(subNav, overviewPane, claimsPane, discoursePane, formulasPane);

    // --- PANE 1: Overview, Cross-Article Routes, Concept Graph Edges & Key Stops ---
    if (data.topConcepts?.length || data.relatedArticles?.length) {
      const relSec = makeEl("section", "ubk-lens-section");
      const relHead = makeEl("div", "ubk-lens-section-head");
      relHead.append(
        makeEl("h2", "", "跨篇脉络与核心概念"),
        makeEl("span", "ubk-lens-meta", `${data.relatedArticles?.length || 0} 篇关联 · 点击概念可全站检索`)
      );
      relSec.append(relHead);
      if (data.topConcepts?.length) {
        const chips = makeEl("div", "ubk-lens-concepts");
        for (const concept of data.topConcepts) {
          const chip = makeEl("a", "ubk-lens-chip", concept);
          chip.href = hrefFor("/explore", new URLSearchParams({ q: concept }));
          chip.title = `在探索页搜索“${concept}”`;
          chips.append(chip);
        }
        relSec.append(chips);
      }
      if (data.relatedArticles?.length) {
        const relGrid = makeEl("div", "ubk-lens-related-grid");
        for (const rel of data.relatedArticles) {
          const card = makeEl("a", "ubk-lens-rel-card");
          card.href = mirrorFor(rel.id) ? href(rel.id, from) : `https://spaces.ac.cn/archives/${rel.id}`;
          if (!mirrorFor(rel.id)) {
            card.target = "_blank";
            card.rel = "noopener noreferrer";
          }
          const kicker = makeEl("div", "ubk-lens-kicker");
          kicker.append(
            makeEl("span", "ubk-lens-tag", RELATION_LABELS[rel.relation] || "跨篇关联"),
            makeEl("span", "", `#${rel.id}`)
          );
          card.append(kicker, makeEl("strong", "", rel.title));
          if (rel.via?.length) {
            card.append(makeEl("span", "ubk-lens-rel-via", `关联线索：${rel.via.join(" · ")}`));
          }
          relGrid.append(card);
        }
        relSec.append(relGrid);
      }
      overviewPane.append(relSec);
    }

    if (data.keyStops?.length) {
      const stopSec = makeEl("section", "ubk-lens-section");
      const stopHead = makeEl("div", "ubk-lens-section-head");
      stopHead.append(
        makeEl("h2", "", "关键推导停靠点"),
        makeEl("span", "ubk-lens-meta", `${data.keyStops.length} 个核心节点`)
      );
      stopSec.append(stopHead);
      const stopGrid = makeEl("div", "ubk-lens-grid");
      for (const stop of data.keyStops) {
        const card = makeEl("article", "ubk-lens-card");
        const top = makeEl("div", "ubk-lens-card-top");
        const kicker = makeEl("div", "ubk-lens-kicker");
        kicker.append(
          makeEl("span", "ubk-lens-tag", STOP_TYPE_LABELS[stop.stopType] || "关键节点"),
          makeEl("span", "", stop.section || "正文")
        );
        top.append(kicker);
        if (Number.isInteger(stop.bodyBlock)) {
          const jump = makeEl("button", "ubk-lens-jump", "定位正文 ↩");
          jump.type = "button";
          jump.addEventListener("click", () => jumpToBodyBlock(stop.bodyBlock, jump), { signal });
          top.append(jump);
        }
        card.append(top, makeEl("h3", "", stop.title), makeEl("p", "ubk-lens-reason", stop.reason));
        stopGrid.append(card);
      }
      stopSec.append(stopGrid);
      overviewPane.append(stopSec);
    }

    if (data.conceptEdges?.length) {
      const edgeSec = makeEl("section", "ubk-lens-section");
      const edgeHead = makeEl("div", "ubk-lens-section-head");
      edgeHead.append(
        makeEl("h2", "", "概念与论断关系图谱"),
        makeEl("span", "ubk-lens-meta", `精选 ${Math.min(24, data.conceptEdges.length)} / ${data.conceptEdges.length} 条语义边（完整图谱可供本地 Agent 拉取）`)
      );
      edgeSec.append(edgeHead);
      const edgeList = makeEl("div", "ubk-edge-list");
      for (const edge of data.conceptEdges.slice(0, 24)) {
        const item = makeEl("div", "ubk-edge-item");
        const sName = edge.sourceName.length > 26 ? edge.sourceName.slice(0, 26) + "…" : edge.sourceName;
        const tName = edge.targetName.length > 26 ? edge.targetName.slice(0, 26) + "…" : edge.targetName;
        item.append(
          makeEl("span", "ubk-edge-node", sName),
          makeEl("span", "ubk-edge-rel", `→ ${RELATION_LABELS[edge.relation] || edge.relation} →`),
          makeEl("span", "ubk-edge-node", tName)
        );
        edgeList.append(item);
      }
      edgeSec.append(edgeList);
      overviewPane.append(edgeSec);
    }

    // --- PANE 2: Core Claims ---
    if (data.claims?.length) {
      const claimSec = makeEl("section", "ubk-lens-section");
      const claimHead = makeEl("div", "ubk-lens-section-head");
      const cTitleGrp = makeEl("div", "ubk-lens-kicker");
      cTitleGrp.append(makeEl("h2", "", "本篇核心论断 (Claims)"));
      const cMeta = makeEl("span", "ubk-lens-meta", `共 ${data.claims.length} 条论断`);
      cTitleGrp.append(cMeta);
      const cFilter = makeEl("input", "ubk-lens-filter");
      cFilter.type = "search";
      cFilter.placeholder = "筛选核心论断或章节…";
      cFilter.setAttribute("aria-label", "筛选核心论断");
      claimHead.append(cTitleGrp, cFilter);
      claimSec.append(claimHead);
      const cGrid = makeEl("div", "ubk-lens-grid");
      const cEmpty = makeEl("p", "ubk-lens-empty", "没有匹配的论断。");
      cEmpty.hidden = true;
      const cEntries = [];
      data.claims.forEach((cl, idx) => {
        const card = makeEl("article", "ubk-lens-card");
        const top = makeEl("div", "ubk-lens-card-top");
        const kicker = makeEl("div", "ubk-lens-kicker");
        kicker.append(makeEl("span", "ubk-lens-tag", `论断 ${idx + 1}`), makeEl("span", "", cl.section || "正文"));
        top.append(kicker);
        if (Number.isInteger(cl.bodyBlock)) {
          const jump = makeEl("button", "ubk-lens-jump", "定位正文 ↩");
          jump.type = "button";
          jump.addEventListener("click", () => jumpToBodyBlock(cl.bodyBlock, jump), { signal });
          top.append(jump);
        }
        card.append(top, makeEl("p", "ubk-lens-meaning", cl.text));
        cEntries.push({ card, searchCorpus: normalizeText(`${cl.section} ${cl.text}`) });
        cGrid.append(card);
      });
      cFilter.addEventListener("input", () => {
        const q = normalizeText(cFilter.value);
        let vis = 0;
        for (const item of cEntries) {
          const ok = !q || item.searchCorpus.includes(q);
          item.card.hidden = !ok;
          if (ok) vis++;
        }
        cEmpty.hidden = vis > 0;
        cMeta.textContent = q ? `匹配 ${vis} / ${cEntries.length} 条论断` : `共 ${cEntries.length} 条论断`;
      }, { signal });
      claimSec.append(cGrid, cEmpty);
      claimsPane.append(claimSec);
    } else {
      claimsPane.append(makeEl("p", "ubk-lens-empty", "本篇暂无单独提取的核心论断记录。"));
    }

    // --- PANE 3: Pass-1 Paragraph-by-Paragraph Discourse & Argumentation Spine ---
    if (data.discourse?.length) {
      const discSec = makeEl("section", "ubk-lens-section");
      const discHead = makeEl("div", "ubk-lens-section-head");
      const dTitleGrp = makeEl("div", "ubk-lens-kicker");
      dTitleGrp.append(makeEl("h2", "", "Pass-1 逐段论证推进脉络"));
      const dMeta = makeEl("span", "ubk-lens-meta", `共 ${data.discourse.length} 步论证节点`);
      dTitleGrp.append(dMeta);
      const dFilter = makeEl("input", "ubk-lens-filter");
      dFilter.type = "search";
      dFilter.placeholder = "筛选论证步骤、逻辑动作或章节…";
      dFilter.setAttribute("aria-label", "筛选 Pass-1 论证脉络");
      discHead.append(dTitleGrp, dFilter);
      discSec.append(discHead);
      const dGrid = makeEl("div", "ubk-lens-grid");
      const dEmpty = makeEl("p", "ubk-lens-empty", "没有匹配的论证步骤。");
      dEmpty.hidden = true;
      const dEntries = [];
      const lidStepIndex = new Map(data.discourse.map((d, i) => [d.lid, i + 1]));
      data.discourse.forEach((d, idx) => {
        const card = makeEl("article", "ubk-lens-card");
        const top = makeEl("div", "ubk-lens-card-top");
        const kicker = makeEl("div", "ubk-lens-kicker");
        const moveLabel = DISCOURSE_MOVE_LABELS[d.rhetoricalMove] || DISCOURSE_FUNC_LABELS[d.localFunction] || "论证推进";
        const funcLabel = DISCOURSE_FUNC_LABELS[d.localFunction] || "";
        kicker.append(
          makeEl("span", "ubk-lens-tag", `#${idx + 1} ${moveLabel}`),
          makeEl("span", "", d.section || "正文")
        );
        if (funcLabel && funcLabel !== moveLabel) {
          kicker.append(makeEl("span", "", `· ${funcLabel}`));
        }
        top.append(kicker);
        if (Number.isInteger(d.bodyBlock)) {
          const jump = makeEl("button", "ubk-lens-jump", "定位正文 ↩");
          jump.type = "button";
          jump.addEventListener("click", () => jumpToBodyBlock(d.bodyBlock, jump), { signal });
          top.append(jump);
        }
        card.append(top, makeEl("p", "ubk-lens-meaning", d.summary));
        if (d.relations?.length) {
          const relLine = makeEl("div", "ubk-discourse-rel");
          for (const rel of d.relations) {
            const targetStep = lidStepIndex.get(rel.targetLid);
            const relName = RELATION_LABELS[rel.type] || rel.type;
            relLine.append(
              makeEl("span", "", `↳ ${relName}：${targetStep ? `第 ${targetStep} 步` : rel.targetLid}`)
            );
          }
          card.append(relLine);
        }
        dEntries.push({
          card,
          searchCorpus: normalizeText(`${d.section} ${moveLabel} ${funcLabel} ${d.summary}`),
        });
        dGrid.append(card);
      });
      dFilter.addEventListener("input", () => {
        const q = normalizeText(dFilter.value);
        let vis = 0;
        for (const item of dEntries) {
          const ok = !q || item.searchCorpus.includes(q);
          item.card.hidden = !ok;
          if (ok) vis++;
        }
        dEmpty.hidden = vis > 0;
        dMeta.textContent = q ? `匹配 ${vis} / ${dEntries.length} 步论证节点` : `共 ${dEntries.length} 步论证节点`;
      }, { signal });
      discSec.append(dGrid, dEmpty);
      discoursePane.append(discSec);
    } else {
      discoursePane.append(makeEl("p", "ubk-lens-empty", "本篇暂无 Pass-1 逐段论证记录。"));
    }

    // --- PANE 4: Searchable Formula Symbol Dictionary ---
    if (data.formulas?.length) {
      const formSec = makeEl("section", "ubk-lens-section");
      const formHead = makeEl("div", "ubk-lens-section-head");
      const titleGroup = makeEl("div", "ubk-lens-kicker");
      titleGroup.append(makeEl("h2", "", "公式符号字典"));
      const countMeta = makeEl("span", "ubk-lens-meta", `共 ${data.formulas.length} 处公式`);
      titleGroup.append(countMeta);
      const filterInput = makeEl("input", "ubk-lens-filter");
      filterInput.type = "search";
      filterInput.placeholder = "筛选符号、物理含义或章节…";
      filterInput.setAttribute("aria-label", "筛选本篇公式符号");
      formHead.append(titleGroup, filterInput);
      formSec.append(formHead);

      const formGrid = makeEl("div", "ubk-lens-grid");
      const emptyFilter = makeEl("p", "ubk-lens-empty", "没有匹配的公式或符号，请尝试其他关键词。");
      emptyFilter.hidden = true;
      const entries = [];

      data.formulas.forEach((formula, idx) => {
        const card = makeEl("article", "ubk-lens-card");
        const top = makeEl("div", "ubk-lens-card-top");
        const kicker = makeEl("div", "ubk-lens-kicker");
        kicker.append(
          makeEl("span", "ubk-lens-tag", `式 ${idx + 1}`),
          makeEl("span", "", formula.section || "正文")
        );
        top.append(kicker);
        if (Number.isInteger(formula.bodyBlock)) {
          const jump = makeEl("button", "ubk-lens-jump", "定位正文 ↩");
          jump.type = "button";
          jump.addEventListener("click", () => jumpToBodyBlock(formula.bodyBlock, jump), { signal });
          top.append(jump);
        }
        card.append(top);

        const dispTex = wrapDisplayTex(formula.latex);
        if (dispTex) {
          const fBox = makeEl("div", "ubk-lens-formula-box", dispTex);
          card.append(fBox);
          mathTargets.push(fBox);
        }
        if (formula.meaning) {
          card.append(makeEl("p", "ubk-lens-meaning", formula.meaning));
        }
        if (formula.parameters?.length) {
          const tableWrap = makeEl("div", "ubk-lens-table-wrap");
          const table = makeEl("table", "ubk-lens-params");
          const thead = document.createElement("thead");
          const hRow = document.createElement("tr");
          hRow.append(makeEl("th", "", "符号"), makeEl("th", "", "本处含义与定义域"));
          thead.append(hRow);
          const tbody = document.createElement("tbody");
          for (const param of formula.parameters) {
            const row = document.createElement("tr");
            const symCell = makeEl("td", "ubk-lens-symbol", wrapSymbolTex(param.symbol));
            mathTargets.push(symCell);
            const descCell = document.createElement("td");
            descCell.append(document.createTextNode(param.meaning || ""));
            const extras = [
              param.label,
              param.domain ? `域: ${wrapSymbolTex(param.domain)}` : "",
              param.unit ? `单位: ${param.unit}` : "",
            ].filter(Boolean);
            if (extras.length) {
              const domEl = makeEl("div", "ubk-lens-domain", extras.join(" · "));
              if (param.domain) mathTargets.push(domEl);
              descCell.append(domEl);
            }
            row.append(symCell, descCell);
            tbody.append(row);
          }
          table.append(thead, tbody);
          tableWrap.append(table);
          card.append(tableWrap);
        }
        const searchCorpus = normalizeText(
          [
            formula.section,
            formula.latex,
            formula.meaning,
            ...(formula.parameters || []).flatMap(p => [p.symbol, p.label, p.meaning, p.domain]),
          ]
            .filter(Boolean)
            .join(" ")
        );
        entries.push({ card, searchCorpus });
        formGrid.append(card);
      });

      filterInput.addEventListener("input", () => {
        const q = normalizeText(filterInput.value);
        let visible = 0;
        for (const item of entries) {
          const matched = !q || item.searchCorpus.includes(q);
          item.card.hidden = !matched;
          if (matched) visible++;
        }
        emptyFilter.hidden = visible > 0;
        countMeta.textContent = q ? `匹配 ${visible} / ${entries.length} 处公式` : `共 ${entries.length} 处公式`;
      }, { signal });

      formSec.append(formGrid, emptyFilter);
      formulasPane.append(formSec);
    } else {
      formulasPane.append(makeEl("p", "ubk-lens-empty", "本篇暂无单独拆解的公式符号记录。"));
    }

    const foot = makeEl("footer", "ubk-lens-foot");
    foot.append(
      document.createTextNode("预构建知识底座由 Understand Book (ubk.v1) 提供 · 原文版权归苏剑林老师（CC BY-NC-ND 2.5 CN）所有 · "),
      (() => {
        const a = makeEl("a", "", "获取单文件 SQLite 离线 .ubk 书包 ↗");
        a.href = data.attribution?.hubUrl || "https://github.com/adaelon/understand-book-hub";
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        return a;
      })()
    );
    rootFrag.append(foot);
    lensNode.replaceChildren(rootFrag);
    typesetSubPane("overview");
  }
  function installMathInteractions() {
    const mathDocument = MathJax.startup.document;
    for (const item of mathDocument.getMathItemsWithin([articleNode])) {
      const formula = item.typesetRoot;
      if (!formula || item.display === null) continue;
      // MathJax retains the unexpanded input and its original delimiters.
      // Never derive copied text from rendered glyphs or rewrite the saved Markdown.
      formula.dataset.latex = item.start.delim + item.math + item.end.delim;
      if (/^\\(?:eqref|ref)\{[^}]+\}$/.test(item.math.trim())) continue;
      formula.tabIndex = 0;
      formula.setAttribute("role", "math");
      formula.setAttribute("aria-label", "公式，按 Ctrl+C（或 ⌘C）复制 LaTeX");
    }
    const labels = Object.values(mathDocument.inputJax[0].parseOptions.tags.allLabels);
    for (const link of articleNode.querySelectorAll("mjx-container a")) {
      const hash = new URL(link.getAttribute("href"), location.href).hash;
      let targetId;
      try { targetId = decodeURIComponent(hash.slice(1)); } catch { continue; }
      if (!targetId.startsWith("mjx-eqn:")) continue;
      const label = labels.find(item => item.id === targetId);
      link.setAttribute("href", href(id, from) + `&equation=${encodeURIComponent(targetId)}`);
      link.setAttribute("aria-label", label ? `跳转到公式 (${label.tag})` : "跳转到对应公式");
      link.dataset.equationLabel = label ? `公式 (${label.tag})` : "公式预览";
      link.removeAttribute("title");
      link.setAttribute("tabindex", "0");
      link.dataset.equation = targetId;
      link.addEventListener("pointerenter", event => { if (event.pointerType === "mouse") queueEquationPreview(link); }, { signal });
      link.addEventListener("pointerleave", leaveEquationPreview, { signal });
      link.addEventListener("focus", () => { if (link.matches(":focus-visible")) queueEquationPreview(link); }, { signal });
      link.addEventListener("blur", hideEquationPreview, { signal });
      link.addEventListener("click", event => {
        if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        jumpToEquation(targetId, link);
      }, { signal });
    }
  }
  function containingFormula(node) {
    const formula = (node.nodeType === Node.ELEMENT_NODE ? node : node.parentElement)?.closest("mjx-container[data-latex]");
    return formula && articleNode.contains(formula) ? formula : null;
  }
  function formulaTextRange(formula) {
    const math = formula.querySelector("mjx-math");
    if (!math) return null;
    const walker = document.createTreeWalker(math, NodeFilter.SHOW_TEXT, {
      acceptNode: node => node.parentElement.closest("mjx-labels") ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT
    });
    const texts = [];
    while (walker.nextNode()) if (walker.currentNode.textContent) texts.push(walker.currentNode);
    if (!texts.length) return null;
    const range = document.createRange();
    range.setStart(texts[0], 0);
    range.setEnd(texts.at(-1), texts.at(-1).length);
    return range;
  }
  function textFromRange(range, keepPartial = false) {
    const blocks = new Set("P DIV H1 H2 H3 H4 H5 H6 BLOCKQUOTE PRE UL OL LI TR".split(" "));
    let formulaCount = 0;
    const partialFormulas = [];
    function textOf(node) {
      if (!range.intersectsNode(node)) return "";
      if (node.nodeType === Node.TEXT_NODE) {
        return node.textContent.slice(node === range.startContainer ? range.startOffset : 0,
          node === range.endContainer ? range.endOffset : node.length);
      }
      if (node.nodeType !== Node.ELEMENT_NODE) return "";
      if (node.matches("script, style, template, noscript, [hidden], mjx-assistive-mml, mjx-labels")) return "";
      const style = getComputedStyle(node);
      if (style.display === "none" || style.visibility === "hidden") return "";
      if (node.matches("mjx-container[data-latex]") && articleNode.contains(node)) {
        formulaCount++;
        const visible = keepPartial && formulaTextRange(node);
        if (visible && (range.compareBoundaryPoints(Range.START_TO_START, visible) > 0 ||
            range.compareBoundaryPoints(Range.END_TO_END, visible) < 0)) {
          const selected = [...node.querySelector("mjx-math").childNodes].map(textOf).join("");
          if (selected) partialFormulas.push({ selected, latex: node.dataset.latex });
          return selected;
        }
        return node.dataset.latex;
      }
      if (node.nodeName === "BR") return "\n";
      const text = [...node.childNodes].map(textOf).join("");
      return blocks.has(node.nodeName) || node.classList?.contains("math-scroll") ? `\n${text}\n` : text;
    }
    const ancestor = containingFormula(range.commonAncestorContainer) || range.commonAncestorContainer;
    return { text: textOf(ancestor).replace(/^\n+|\n+$/g, ""), formulaCount, partialFormulas };
  }
  document.addEventListener("copy", event => {
    if (!current() || !event.clipboardData || articleNode.hidden) return;
    // An input can retain an unrelated document selection while it has focus.
    if (document.activeElement?.matches("input, textarea") || document.activeElement?.isContentEditable) return;
    const selection = getSelection();
    if (!selection) return;
    const focused = document.activeElement?.closest("mjx-container[data-latex]");
    if (selection.isCollapsed && focused && articleNode.contains(focused)) {
      event.clipboardData.setData("text/plain", focused.dataset.latex);
      event.preventDefault(); return;
    }
    if (!selection.rangeCount || selection.isCollapsed) return;
    const range = selection.getRangeAt(0).cloneRange();
    // A selection can start in the title or use the article's parent as its
    // boundary. Check intersection, not whether both endpoints are descendants.
    if (!range.intersectsNode(articleNode)) return;
    const first = containingFormula(range.startContainer);
    const last = containingFormula(range.endContainer);
    // Preserve deliberate character selection within a formula, but copying all
    // its visible text should copy the same source as selecting its container.
    if (first && first === last) {
      // Equation numbers are laid out separately and aren't part of the
      // expression the reader drags across to select the complete formula.
      const visible = formulaTextRange(first);
      if (!visible) return;
      if (range.compareBoundaryPoints(Range.START_TO_START, visible) > 0 ||
          range.compareBoundaryPoints(Range.END_TO_END, visible) < 0) return;
    }
    if (first) range.setStartBefore(first);
    if (last) range.setEndAfter(last);
    const { text, formulaCount } = textFromRange(range);
    if (!formulaCount) return;
    event.clipboardData.setData("text/plain", text);
    event.preventDefault();
  }, { signal });
  function installAi(title, markdown) {
    const markdownUrl = SpacesMirror.publicMarkdownUrl(id, { localPreview: catalog.localPreview });
    const prompt = extra => SpacesMirror.questionPrompt({ id, title, markdownUrl, ...extra });
    const handoff = $("#gpt-handoff"), handoffText = $("#gpt-handoff-text");
    const menu = $("#gpt-options");
    const providerList = $("#ai-provider");
    const menuPanel = $(".reader-gpt-menu"), menuToggle = menu.querySelector("summary");
    let provider = SpacesMirror.preferredAi();
    const providerButtons = [];
    providerList.replaceChildren();
    function providerIcon(item) {
      const icon = document.createElement("span"); icon.className = "ai-provider-icon";
      icon.setAttribute("aria-hidden", "true"); icon.style.setProperty("--ai-icon", `url("${siteAsset(item.icon)}")`);
      return icon;
    }
    function labelWithIcon(node, text, item) {
      const label = document.createElement("span"); label.className = "ai-action-label"; label.textContent = text;
      const arrow = document.createElement("span"); arrow.className = "ai-action-arrow";
      arrow.textContent = "↗"; arrow.setAttribute("aria-hidden", "true");
      node.replaceChildren(providerIcon(item), label, arrow);
    }
    for (const item of SpacesMirror.aiProviders) {
      const button = document.createElement("button"); button.type = "button"; button.className = "ai-provider-option";
      button.dataset.aiProvider = item.id; button.setAttribute("role", "radio"); button.setAttribute("aria-label", item.name);
      const name = document.createElement("span"); name.className = "ai-provider-name"; name.textContent = item.label;
      button.append(providerIcon(item), name);
      if (item.id === "chatgpt") {
        const badge = document.createElement("span"); badge.className = "ai-provider-default"; badge.textContent = "默认"; button.append(badge);
      }
      const check = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      check.setAttribute("viewBox", "0 0 16 16"); check.setAttribute("class", "ai-provider-check"); check.setAttribute("aria-hidden", "true");
      const path = document.createElementNS("http://www.w3.org/2000/svg", "path"); path.setAttribute("d", "m3.5 8 3 3 6-6"); check.append(path);
      button.append(check); providerList.append(button); providerButtons.push(button);
      button.addEventListener("click", () => chooseProvider(item.id, true), { signal });
    }
    const popup = document.createElement("div"); popup.className = "selection-actions";
    popup.setAttribute("role", "group"); popup.setAttribute("aria-label", "选段操作"); popup.hidden = true;
    const ask = document.createElement("a"); ask.id = "ask-gpt-selection";
    ask.target = "_blank"; ask.rel = "noopener noreferrer";
    popup.append(ask); document.body.append(popup);
    let timer, snapshot, dragging = false, interacting = false;
    const fullPrompt = prompt({});
    let fullUrl;
    hideGptSelection = () => { clearTimeout(timer); popup.hidden = true; snapshot = null; };
    function refreshProvider() {
      for (const button of providerButtons) {
        const selected = button.dataset.aiProvider === provider.id;
        button.setAttribute("aria-checked", String(selected)); button.tabIndex = selected ? 0 : -1;
      }
      fullUrl = SpacesMirror.aiUrl(fullPrompt, provider.id);
      const full = $("#ask-gpt");
      full.href = fullUrl || provider.url;
      labelWithIcon(full, `全文问 ${provider.label}`, provider);
      full.title = `请 ${provider.name} 获取 Markdown 全文；失败时尝试 GitHub 原始文件，也可复制全文或上传文件`;
      labelWithIcon(ask, `问 ${provider.label}`, provider);
      $("#ai-provider-hint").textContent = provider.query ? `${provider.label} · 链接提问` : `${provider.label} · 复制后粘贴`;
      const heading = $("#gpt-handoff-title"); heading.replaceChildren(providerIcon(provider), document.createTextNode(`向 ${provider.name} 提问`));
      const open = $("#gpt-handoff-open"); open.href = provider.url; labelWithIcon(open, `打开 ${provider.name}`, provider);
      if (menu.open) positionMenu();
    }
    refreshProvider();
    function chooseProvider(identifier, close) {
      provider = SpacesMirror.setPreferredAi(identifier);
      hideGptSelection(); refreshProvider();
      if (close) { menu.open = false; menuToggle.focus({ preventScroll: true }); }
    }
    providerList.addEventListener("keydown", event => {
      const index = providerButtons.indexOf(event.target);
      if (index < 0 || !["ArrowDown", "ArrowRight", "ArrowUp", "ArrowLeft", "Home", "End"].includes(event.key)) return;
      event.preventDefault();
      const next = event.key === "Home" ? 0 : event.key === "End" ? providerButtons.length - 1 :
        (index + (["ArrowDown", "ArrowRight"].includes(event.key) ? 1 : -1) + providerButtons.length) % providerButtons.length;
      chooseProvider(providerButtons[next].dataset.aiProvider, false); providerButtons[next].focus({ preventScroll: true });
    }, { signal });
    function positionMenu() {
      if (menu.open && !positionDropdown($(".reader-gpt-actions"), menuPanel)) menu.open = false;
    }
    menu.addEventListener("toggle", positionMenu, { signal });
    menu.addEventListener("focusout", event => {
      if (event.relatedTarget && !menu.contains(event.relatedTarget)) menu.open = false;
    }, { signal });
    menu.addEventListener("keydown", event => {
      if (event.key === "Escape" && menu.open) { menu.open = false; menuToggle.focus({ preventScroll: true }); }
    }, { signal });
    addEventListener("scroll", positionMenu, { passive: true, signal });
    addEventListener("resize", positionMenu, { signal });
    function showHandoff(text, note) {
      hideGptSelection(); hideEquationPreview(); menu.open = false;
      handoffText.value = text;
      $("#gpt-handoff-note").textContent = note;
      $("#gpt-handoff-status").textContent = "";
      handoff.showModal(); document.body.classList.add("gpt-handoff-open");
    }
    async function copyHandoff() {
      try {
        await SpacesMirror.copy(handoffText.value);
        if (current() && handoff.open) $("#gpt-handoff-status").textContent = `已复制完整提问内容。打开 ${provider.name} 后粘贴即可。`;
      } catch {
        if (!current() || !handoff.open) return;
        handoffText.focus(); handoffText.select();
        $("#gpt-handoff-status").textContent = "浏览器未允许自动复制。已选中完整内容，请按 Ctrl+C（或 ⌘C），手机上长按复制。";
      }
    }
    function prepareHandoff(text, longNote) {
      showHandoff(text, provider.query ? longNote : `提问已准备好。复制后打开 ${provider.name} 粘贴即可。`);
      if (!provider.query) void copyHandoff();
    }
    $("#ask-gpt").addEventListener("click", event => {
      if (!fullUrl) { event.preventDefault(); prepareHandoff(fullPrompt, `提问链接较长，请复制完整内容后到 ${provider.name} 粘贴。`); }
      menu.open = false;
    }, { signal });
    $("#copy-gpt-full").addEventListener("click", () => {
      showHandoff(prompt({ markdown }), `链接读取失败时，将完整原文粘贴到 ${provider.name}，或下载 Markdown 后上传。这里保留全部署名、来源与许可。`);
      void copyHandoff();
    }, { signal });
    if (lensMeta && copyGptLens) {
      copyGptLens.hidden = false;
      copyGptLens.addEventListener("click", async () => {
        const data = await fetchLensData();
        if (!current()) return;
        const appendix = formatLensAppendix(data);
        showHandoff(
          prompt({ markdown }) + appendix,
          `已附上完整校验原文与 Understand Book (.ubk) 核心论断 / Pass-1 论证脉络 / 公式符号字典参考（原文与系统辅助解读已明确分隔），粘贴到 ${provider.name} 即可深挖推导。`
        );
        void copyHandoff();
      }, { signal });
    }
    if (copyAgentSkill) {
      copyAgentSkill.hidden = false;
      copyAgentSkill.addEventListener("click", async () => {
        showHandoff(
          formatAgentConnectGuide(title),
          "无需打开网页、无需安装 MCP 或下载仓库：复制下方一行命令装入本地 Antigravity / Codex / Claude Code，或直接把查询指令发给你的本地 Agent。"
        );
        $("#gpt-handoff-title").textContent = "本地 Coding Agent 零安装直连 (.ubk)";
        try {
          await SpacesMirror.copy(handoffText.value);
          if (current() && handoff.open) {
            $("#gpt-handoff-status").textContent = "已复制！在终端执行安装命令或直接粘贴给本地 Antigravity / Codex / Claude Code 即可。";
          }
        } catch {
          handoffText.focus();
          handoffText.select();
        }
      }, { signal });
    }
    handoff.addEventListener("close", () => refreshProvider(), { signal });
    $("#gpt-handoff-copy").addEventListener("click", copyHandoff, { signal });
    $("#gpt-handoff-download").addEventListener("click", () => $("#download-markdown").click(), { signal });
    $("#gpt-handoff-close").addEventListener("click", () => handoff.close(), { signal });
    handoff.addEventListener("close", () => { document.body.classList.remove("gpt-handoff-open"); $("#ask-gpt").focus({ preventScroll: true }); }, { signal });
    function positionPopup() {
      if (!snapshot || popup.hidden) return;
      const margin = 12, header = document.querySelector("#site-header")?.getBoundingClientRect().bottom || 0;
      const nav = document.querySelector(".main-nav")?.getBoundingClientRect();
      const bottom = nav && nav.top > innerHeight / 2 && nav.bottom >= innerHeight - 30 ? nav.top - margin : innerHeight - margin;
      const rects = [...snapshot.range.getClientRects()].filter(r => r.width && r.height && r.bottom > header && r.top < bottom);
      const rect = rects.at(-1);
      if (!rect) { popup.hidden = true; return; }
      const box = popup.getBoundingClientRect();
      let top = rect.bottom + 16;
      if (top + box.height > bottom) top = rect.top - box.height - 16;
      popup.style.left = `${Math.max(margin, Math.min(innerWidth - box.width - margin, rect.left + rect.width / 2 - box.width / 2))}px`;
      popup.style.top = `${Math.max(header + margin, Math.min(bottom - box.height, top))}px`;
    }
    function updateSelection() {
      if (interacting || dragging) return;
      const selection = getSelection();
      if (!current() || articleNode.hidden || handoff.open || imageViewer.open ||
          document.activeElement?.matches("input, textarea") || !selection?.rangeCount || selection.isCollapsed) { hideGptSelection(); return; }
      const range = selection.getRangeAt(0).cloneRange();
      if (!articleNode.contains(range.startContainer) || !articleNode.contains(range.endContainer)) { hideGptSelection(); return; }
      const { text, partialFormulas } = textFromRange(range, true);
      if (!text.trim()) { hideGptSelection(); return; }
      const textPrompt = prompt({ selection: text, partialFormulas });
      snapshot = { range, prompt: textPrompt, url: SpacesMirror.aiUrl(textPrompt, provider.id) };
      ask.href = snapshot.url || provider.url;
      ask.title = partialFormulas.length ? "解释选中字符，并附完整原始公式作为上下文" : "结合 Markdown 全文解释选段";
      hideEquationPreview(); popup.hidden = false; positionPopup();
    }
    function queueSelection() {
      if (interacting) return;
      hideGptSelection();
      timer = setTimeout(updateSelection, 180);
    }
    document.addEventListener("selectionchange", queueSelection, { signal });
    articleNode.addEventListener("pointerdown", () => { dragging = true; hideGptSelection(); }, { signal });
    document.addEventListener("pointerup", event => {
      dragging = false;
      if (!popup.contains(event.target)) interacting = false;
      if (!interacting) queueSelection();
    }, { signal });
    document.addEventListener("pointercancel", () => { dragging = false; interacting = false; queueSelection(); }, { signal });
    ask.addEventListener("pointerdown", event => {
      interacting = true; clearTimeout(timer);
      // Keep mouse selections intact; touch selection menus remain native.
      if (event.pointerType === "mouse") event.preventDefault();
    }, { signal });
    ask.addEventListener("click", event => {
      const saved = snapshot; interacting = false;
      if (!saved) { event.preventDefault(); return; }
      if (!saved.url) { event.preventDefault(); prepareHandoff(saved.prompt, `选段较长，已保留完整内容与原始公式。请复制后打开 ${provider.name} 粘贴，没有截断。`); }
      else hideGptSelection();
    }, { signal });
    document.addEventListener("pointerdown", event => { if (!menu.contains(event.target)) menu.open = false; }, { signal });
    document.addEventListener("keydown", event => { if (event.key === "Escape") { hideGptSelection(); menu.open = false; } }, { signal });
    addEventListener("scroll", positionPopup, { passive: true, signal });
    addEventListener("resize", positionPopup, { signal });
    disposeGpt = () => {
      hideGptSelection(); popup.remove();
      menu.open = false; providerList.replaceChildren();
      if (handoff.open) handoff.close();
      document.body.classList.remove("gpt-handoff-open");
    };
  }
  function safeUrl(value, mail = false) {
    const url = new URL(value, `https://spaces.ac.cn/archives/${id}`);
    if (!(mail ? ["https:", "http:", "mailto:"] : ["https:", "http:"]).includes(url.protocol) || url.username || url.password) throw new Error("正文链接格式不受支持");
    return url.href;
  }
  function localSourceHref(url) {
    if (!["spaces.ac.cn", "kexue.fm"].includes(url.hostname) || url.hash) return null;
    const linkedId = url.pathname.match(/^\/archives\/([1-9]\d*)\/?$/)?.[1];
    if (linkedId && mirrorFor(linkedId)) return href(linkedId, from);

    const match = url.pathname.match(/^\/(search|tag)\/([^/]+)\/?$/);
    if (!match || url.search) return null;
    const term = safeDecode(match[2]);
    const isKnownTag = match[1] === "tag" && catalog.tagsByName.has(normalizeText(term));
    return hrefFor("/explore", new URLSearchParams({ [isKnownTag ? "tag" : "q"]: term }));
  }
  const tags = new Set("p div span h1 h2 h3 h4 h5 h6 blockquote strong b em i u del s a img hr br pre code sup sub font center table thead tbody tfoot tr th td caption ul ol li dl dt dd video audio source type".split(" "));
  function render(node, images) {
    if (typeof node === "string") return document.createTextNode(node);
    if (node.tag === "attachment") {
      const details = document.createElement("details"); details.className = "source-attachment";
      const summary = document.createElement("summary"); summary.textContent = `原文嵌入内容（${node.attrs.kind}）`;
      const note = document.createElement("p"); note.textContent = "保留在原文中的位置。此预览不执行脚本或旧插件，可查看原始信息。";
      details.append(summary, note);
      if (node.attrs.url) {
        try {
          const link = document.createElement("a"); link.href = safeUrl(node.attrs.url);
          link.target = "_blank"; link.rel = "noopener noreferrer"; link.textContent = "查看原始资源"; details.append(link);
        } catch { /* Preserve unusable addresses in the original source below. */ }
      }
      const pre = document.createElement("pre"); const code = document.createElement("code"); code.textContent = node.attrs.source;
      pre.append(code); details.append(pre); return details;
    }
    if (!tags.has(node.tag)) throw new Error("正文包含不受支持的格式");
    const attrs = node.attrs || {};
    if (node.tag === "img") {
      if (!attrs.src) {
        const missing = document.createElement("span"); missing.className = "source-attachment source-missing-image";
        missing.textContent = "［原文图片缺少地址］"; return missing;
      }
      const original = safeUrl(attrs.src);
      const local = images[attrs.src];
      const approved = typeof local === "string" && local.startsWith(`./mirror/${id}/images/`) && /^\.\/mirror\/[1-9]\d*\/images\/[a-f0-9]{64}\.(jpg|png|gif|webp|svg|avif|bmp|ico)$/.test(local);
      const image = document.createElement("img");
      image.src = approved ? siteAsset(local) : original;
      image.dataset.originalSrc = original;
      if (approved) image.addEventListener("error", () => { image.src = original; }, { once: true, signal });
      image.alt = attrs.alt || ""; image.loading = "lazy";
      image.referrerPolicy = "no-referrer";
      image.tabIndex = 0;
      image.setAttribute("role", "button");
      image.setAttribute("aria-haspopup", "dialog");
      image.setAttribute("aria-label", image.alt ? `放大图片：${image.alt}` : "放大图片");
      image.title = "点击放大图片";
      return image;
    }
    const element = document.createElement(node.tag);
    if (node.tag === "a" && attrs.href) {
      const original = new URL(safeUrl(attrs.href, true));
      const local = localSourceHref(original);
      element.href = local || original.href;
      if (!local) {
        element.target = "_blank";
        element.rel = "noopener noreferrer";
      }
    }
    for (const key of ["title", "colspan", "rowspan", "start", "value", "color"]) {
      if (attrs[key] !== undefined) element.setAttribute(key, attrs[key]);
    }
    if (attrs.hidden !== undefined) element.hidden = true;
    if (["video", "audio", "source"].includes(node.tag) && attrs.src) element.src = safeUrl(attrs.src);
    if (["video", "audio"].includes(node.tag)) { element.controls = true; element.preload = "none"; }
    for (const child of node.children || []) element.append(render(child, images));
    if (node.tag === "table") {
      const scroll = document.createElement("div"); scroll.className = "table-scroll"; scroll.append(element); return scroll;
    }
    return element;
  }
  function formatImageCaptions(captions) {
    // Match only an adjacent paragraph identified by the verified source HTML.
    // Neither an image's alt text nor the following body paragraph implies a caption.
    const images = [...articleNode.querySelectorAll("img, .source-missing-image")];
    const compact = text => text.replace(/\s+/g, " ").trim();
    for (const { imageIndex, text } of captions) {
      const image = images[imageIndex];
      if (!image || typeof text !== "string") continue;
      let block = image, next;
      while (block !== articleNode) {
        next = block.nextSibling;
        while (next?.nodeType === Node.TEXT_NODE && !next.textContent.trim()) next = next.nextSibling;
        if (next) break;
        block = block.parentElement;
      }
      if (block === articleNode || !next || next.nodeType !== Node.ELEMENT_NODE || next.tagName !== "P" ||
          next.querySelector("img") || compact(next.textContent) !== compact(text)) continue;
      next.classList.add("image-caption");
      next.id = `image-caption-${imageIndex + 1}`;
      image.classList.add("captioned-image");
      image.setAttribute("aria-describedby", next.id);
      // Group the existing nodes without changing their text, links or order.
      const figure = document.createElement("figure"); figure.className = "reader-figure";
      figure.setAttribute("aria-labelledby", next.id);
      block.before(figure);
      figure.append(block, next);
    }
  }
  async function load() {
  try {
    SpacesMirror.path(id);
    const post = catalog.posts.find(item => item.id === id);
    const mirror = post?.mirror;
    if (!mirror) throw new Error("这篇文章的 Markdown 尚未开放或已下架，请从索引访问原文。");
    options.onOpen?.(id);
    const response = await fetch(siteAsset(SpacesMirror.path(id, "json")), { cache: "no-store", signal });
    if (!response.ok) throw new Error("Markdown 暂不可用，请阅读原文。");
    const article = await response.json();
    const markdown = await SpacesMirror.verify(article.markdown, mirror.sha256);
    if (!current()) return;
    const title = article.metadata.title;
    $("#reader-title").textContent = title;
    document.title = `${title} · Markdown · 科学空间索引`;
    $("#reader-original").href = `https://spaces.ac.cn/archives/${id}`;
    const topic = post?.topics?.[0];
    $("#reader-date").textContent = article.metadata.date;
    $("#reader-date").dateTime = article.metadata.date;
    $("#reader-number").textContent = `ARTICLE / ${id.padStart(5, "0")}`;
    if (topic) { $("#reader-topic").textContent = topic; $("#reader-topic").href = topicHref(topic); }
    if (post?.seriesId) {
      $("#reader-series").hidden = false;
      $("#reader-series").replaceChildren(articleIcon("series"), `${post.series} ${post.seriesIndex != null ? `· 第 ${post.seriesIndex} 篇` : ""} ↗`);
      $("#reader-series").href = seriesHref(post.seriesId);
      const series = catalog.series.find(item => item.id === post.seriesId);
      const position = series?.postIds.indexOf(id) ?? -1;
      for (const [offset, label] of [[-1, "← 上一篇"], [1, "下一篇 →"]]) {
        const nextId = position >= 0 ? series.postIds[position + offset] : null;
        const nextPost = catalog.posts.find(item => item.id === nextId);
        if (!nextPost) continue;
        const link = document.createElement("a"); link.href = mirrorFor(nextId) ? href(nextId, from) : nextPost.url;
        const small = document.createElement("span"); small.textContent = label;
        const title = document.createElement("strong"); title.textContent = nextPost.title;
        link.append(small, title); $("#series-pagination").append(link);
      }
    }
    const fragment = document.createDocumentFragment();
    const bodyStart = article.tree.findIndex(node => node?.tag === "hr") + 1;
    article.tree.forEach((node, index) => {
      let element = render(node, article.images || {});
      if (index >= bodyStart && (typeof node !== "string" || node.trim())) {
        if (element.nodeType === Node.TEXT_NODE) {
          const span = document.createElement("span"); span.append(element); element = span;
        }
        element.dataset.bodyBlock = String(index);
      }
      fragment.append(element);
    });
    articleNode.replaceChildren(fragment);
    formatImageCaptions(article.captions || []);
    const validationNote = mirror.formulaCount == null ? "正文逐字校验通过；原文公式定界符存在异常。" : `正文与 ${mirror.formulaCount} 段公式通过自动一致性校验。`;
    if (mirror.warnings?.length) {
      const notice = document.createElement("aside"); notice.className = "source-warnings";
      for (const warning of mirror.warnings) { const p = document.createElement("p"); p.textContent = warning; notice.append(p); }
      articleNode.before(notice);
    }
    const attribution = articleNode.querySelector(":scope > blockquote");
    if (attribution) {
      const details = document.createElement("details"); details.className = "reader-attribution";
      const summary = document.createElement("summary"); summary.textContent = "查看完整署名、来源与许可 · CC BY-NC-ND 2.5 CN";
      details.append(summary, attribution); $("#reader-credits").append(details);
    }
    articleNode.querySelector(":scope > h1")?.remove();
    articleNode.querySelector(":scope > hr")?.remove();
    const blocks = [...articleNode.querySelectorAll("[data-body-block]")];
    const match = normalizeText(options.match);
    const blockMatches = node => normalizeText(node.textContent).includes(match) ||
      [...node.querySelectorAll("img")].some(img => normalizeText(img.alt).includes(match));
    let hit;
    if (match) {
      const indexed = blocks.find(node => node.dataset.bodyBlock === options.block);
      const target = indexed || blocks.find(blockMatches);
      if (target) hit = [...target.querySelectorAll("p, li, td, pre")].find(blockMatches) || target;
    }
    const characters = articleNode.textContent.replace(/\s/g, "").length;
    $("#reader-length").textContent = `约 ${Math.max(1, Math.ceil(characters / 400))} 分钟阅读`;
    if (catalog.readCountsEndpoint) {
      const label = $("#reader-views");
      label.dataset.viewCount = id;
      updateViewCountLabel(label);
      const showReadCount = async () => {
        if (!current() || document.visibilityState !== "visible") return;
        document.removeEventListener("visibilitychange", showReadCount);
        const count = await fetchReadCount(catalog.readCountsEndpoint, id);
        recordViewCount(id, count);
      };
      document.addEventListener("visibilitychange", showReadCount, { signal });
      void showReadCount();
    }
    const toc = $("#reader-toc"); toc.replaceChildren();
    const headings = [...articleNode.querySelectorAll("h2, h3")];
    let requestedHeading = options.section;
    let wasAtEnd = false;
    function clearRequestedHeading() { requestedHeading = null; }
    for (const type of ["wheel", "touchstart", "pointerdown"]) {
      window.addEventListener(type, clearRequestedHeading, { passive: true, signal });
    }
    window.addEventListener("keydown", event => {
      if (["ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End", " "].includes(event.key)) clearRequestedHeading();
    }, { signal });
    headings.forEach((heading, index) => {
      heading.id = `section-${index + 1}`;
      const link = document.createElement("a");
      link.href = href(id, from) + `&section=${heading.id}`;
      link.textContent = heading.textContent;
      link.dataset.target = heading.id;
      link.dataset.depth = heading.tagName.slice(1);
      heading.tabIndex = -1;
      link.addEventListener("click", event => {
        if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        showSource(false);
        requestedHeading = heading.id;
        heading.scrollIntoView({ block: "start", behavior: "auto" });
        heading.focus({ preventScroll: true });
        requestAnimationFrame(updateProgress);
      }, { signal });
      toc.append(link);
    });
    if (!headings.length) toc.textContent = "本篇没有章节标题";
    let scrollQueued = false;
    let readingReady = false;
    const placeKey = "spaces-reader-place-" + id;
    const readingLine = () => document.querySelector("#site-header").getBoundingClientRect().bottom + 20;
    let lastPlace = "";
    function savePlace() {
      if (!readingReady || !current() || articleNode.hidden || !blocks.length) return;
      const line = readingLine();
      if (articleNode.getBoundingClientRect().top > line) return;
      // DOM order follows the verified body even after figures and formulas are laid out.
      let low = 0, high = blocks.length;
      while (low < high) {
        const mid = (low + high) >>> 1;
        if (blocks[mid].getBoundingClientRect().top <= line) low = mid + 1;
        else high = mid;
      }
      const block = blocks[Math.max(0, low - 1)], box = block.getBoundingClientRect();
      const fraction = Math.max(0, Math.min(1, (line - box.top) / Math.max(1, box.height)));
      const value = JSON.stringify({ block: block.dataset.bodyBlock, fraction: +fraction.toFixed(3), hash: mirror.sha256 });
      if (lastPlace === value) return;
      lastPlace = value;
      try { localStorage.setItem(placeKey, value); } catch { /* Progress still works without storage. */ }
    }
    function restorePlace() {
      let place;
      try { place = JSON.parse(localStorage.getItem(placeKey)); } catch { /* Older records only have a percentage. */ }
      const block = place?.hash === mirror.sha256 && blocks.find(node => node.dataset.bodyBlock === place.block);
      if (block && Number.isFinite(place.fraction) && place.fraction >= 0 && place.fraction <= 1) {
        const box = block.getBoundingClientRect();
        scrollBy({ top: box.top + box.height * place.fraction - readingLine(), behavior: "instant" });
      } else if (options.percent > 0) {
        const box = articleNode.getBoundingClientRect();
        scrollBy({ top: box.top - readingLine() + Math.max(0, box.height - innerHeight + readingLine()) * options.percent / 100, behavior: "instant" });
      }
    }
    function updateProgress() {
      scrollQueued = false;
      if (!current() || articleNode.hidden || imageViewer.open || $("#gpt-handoff").open) return;
      if (readingReady && document.visibilityState !== "hidden") {
        const box = articleNode.getBoundingClientRect();
        const navigation = document.querySelector(".main-nav")?.getBoundingClientRect();
        const insetBottom = navigation && navigation.top > innerHeight / 2 && navigation.bottom >= innerHeight - 30
          ? innerHeight - navigation.top : 0;
        let progress = readingPercent({ top: box.top, bottom: box.bottom, scroll: scrollY, viewport: innerHeight,
          insetTop: document.querySelector("#site-header")?.getBoundingClientRect().bottom || 0, insetBottom });
        // Lazy images must settle before the end of a shorter provisional layout
        // can count as completion; failed image loads retain their source link.
        if (progress === 100) {
          for (const image of articleNode.querySelectorAll("img")) {
            if (image.complete) continue;
            // A TOC jump can skip an image's lazy-loading viewport entirely.
            image.loading = "eager";
            progress = 99;
          }
        }
        options.onProgress?.(progress);
      }
      const atEnd = Math.ceil(scrollY + innerHeight) >= document.documentElement.scrollHeight - 1;
      if (wasAtEnd && !atEnd) requestedHeading = null;
      wasAtEnd = atEnd;
      const requested = requestedHeading && headings.find(heading => heading.id === requestedHeading);
      const currentHeading = atEnd && (requested || scrollY > 0)
        ? (requested && requested.getBoundingClientRect().top >= 0 ? requested : headings.at(-1))
        : headings.findLast(heading => heading.getBoundingClientRect().top < 180) || headings[0];
      for (const link of toc.querySelectorAll("a")) {
        const active = link.dataset.target === currentHeading?.id; link.classList.toggle("is-current", active);
        if (active) link.setAttribute("aria-current", "location"); else link.removeAttribute("aria-current");
      }
    }
    refreshReadingLayout = updateProgress;
    flushReadingProgress = () => { savePlace(); updateProgress(); };
    addEventListener("scrollend", savePlace, { signal });
    document.addEventListener("visibilitychange", () => { if (document.hidden) savePlace(); }, { signal });
    addEventListener("scroll", () => { if (!scrollQueued) { scrollQueued = true; requestAnimationFrame(updateProgress); } }, { passive: true, signal });
    addEventListener("resize", () => requestAnimationFrame(updateProgress), { signal });
    readingResize = new ResizeObserver(() => requestAnimationFrame(updateProgress));
    readingResize.observe(articleNode);
    articleNode.addEventListener("load", updateProgress, { capture: true, signal });
    articleNode.addEventListener("error", updateProgress, { capture: true, signal });
    addEventListener("pagehide", flushReadingProgress, { signal });
    updateProgress();
    sourceNode.value = markdown;
    installAi(title, markdown);
    $("#reader-actions").hidden = false;
    status.textContent = validationNote + "正在排版公式…";
    $("#show-source").addEventListener("click", () => showPane("source"), { signal });
    $("#show-reading").addEventListener("click", () => showPane("reading"), { signal });
    if (lensMeta) {
      lensTab.hidden = false;
      lensTab.textContent = "结构化导读 & Agent (.ubk)";
      lensTab.addEventListener("click", () => showPane("lens"), { signal });
    }
    $("#share-article").addEventListener("click", event =>
      SpacesMirror.shareArticle(id, $("#reader-copy-status"), { localPreview: catalog.localPreview }, event.currentTarget), { signal });
    $("#copy-markdown").addEventListener("click", async () => {
      try {
        await SpacesMirror.copy(markdown);
        if (current()) SpacesMirror.copied($("#copy-markdown"), $("#reader-copy-status"), "Markdown 已复制");
      } catch {
        if (!current()) return;
        $("#copy-markdown").classList.remove("is-copied");
        showSource(true); sourceNode.select();
        $("#reader-copy-status").textContent = "浏览器未允许自动复制。已选中完整 Markdown，请按 Ctrl+C（或 ⌘C）复制。";
      }
    }, { signal });
    $("#download-markdown").addEventListener("click", () => SpacesMirror.download(id, markdown), { signal });
    mathQueue = mathQueue.catch(() => {}).then(async () => {
      try {
        await ensureMathJax();
        if (!current()) return;
        MathJax.typesetClear();
        MathJax.texReset();
        await MathJax.typesetPromise([articleNode]);
        await document.fonts.ready;
        if (!current()) return;
        inlineFormulas = [...articleNode.querySelectorAll('mjx-container:not([display="true"])')];
        fitInlineMath();
        for (const formula of articleNode.querySelectorAll('mjx-container[display="true"]')) {
          const scroll = document.createElement("span"); scroll.className = "math-scroll";
          formula.before(scroll); scroll.append(formula);
        }
        installMathInteractions();
        const usedCompatibility = MathJax.startup.document.getMathItemsWithin([articleNode])
          .some(item => adaptedMathItems.has(item));
        const mathError = articleNode.querySelector('mjx-merror, [data-mml-node="merror"]');
        status.textContent = mathError
          ? "部分公式无法排版；Markdown 保留了原始 LaTeX，请结合源码与原文阅读。"
          : validationNote + "公式已排版。" + (usedCompatibility ? "部分公式使用兼容格式，Markdown 保留原始 LaTeX。" : "");
        if (!mathError && mirror.formulaCount != null && !usedCompatibility) {
          const credits = $("#reader-credits");
          const details = credits.querySelector("details");
          if (details) details.querySelector("summary").textContent = "查看署名、来源、许可与正文校验";
          (details || credits).append(status);
        }
      } catch {
        if (current()) status.textContent = "公式排版失败，已保留原始 LaTeX，可查看源码或原文。";
      }
      if (!current()) return;
      options.onReady?.(post);
      if (hit) {
        hit.classList.add("search-passage");
        hit.scrollIntoView({ block: "start", behavior: "instant" });
        setTimeout(() => hit.classList.remove("search-passage"), 3000);
      } else if (options.resume) restorePlace();
      const section = options.section;
      if (/^section-[1-9]\d*$/.test(section || "")) $("#" + section)?.scrollIntoView({ block: "start" });
      if (options.equation) jumpToEquation(options.equation);
      requestAnimationFrame(() => {
        if (!current()) return;
        readingReady = true;
        updateProgress();
      });
    });
  } catch (error) {
    if (!current()) return;
    $("#reader-title").textContent = "Markdown 暂不可用";
    status.textContent = error.message;
    articleNode.replaceChildren();
    sourceNode.value = "";
    $("#reader-actions").hidden = true;
  }
  }
  const back = $("#reader-back");
  back.href = siteRoute(from);
  back.textContent = from === "/" ? "返回首页" : from.startsWith("/series") ? "返回系列目录" : from.startsWith("/topics") ? "返回主题列表" : "返回文章列表";
  void load();
  return () => {
    flushReadingProgress();
    disposeGpt();
    readingResize?.disconnect();
    hideEquationPreview();
    equationPreview.remove();
    endImageDrag();
    imageResize.disconnect();
    if (imageViewer.open) imageViewer.close();
    document.body.classList.remove("image-viewer-open");
    clearTimeout(highlightTimer);
    mathResize.disconnect();
    controller.abort();
    if (window.MathJax?.typesetClear) MathJax.typesetClear([articleNode, lensNode]);
  };
  }
  window.SpacesReader = { mount, href, returnRoute, readingPercent, typesetSummaries };
})();
