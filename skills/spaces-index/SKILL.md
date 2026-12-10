---
name: spaces-index
description: Zero-install Agent-native access to 苏剑林「科学空间」(Scientific Spaces) verified LaTeX Markdown originals + Understand Book (.ubk, ubk.v1) prebuilt knowledge graph (6,900+ canonicalized concepts with bilingual aliases, 17,100+ normalized concept edges, 14,600+ core claims, 19,800+ Pass-1 paragraph-by-paragraph discourse/argumentation steps, and 11,600+ formula symbol dictionaries). Works directly in Antigravity, Codex, Claude Code, and Cursor with zero binary/MCP install and zero upfront bulk download.
---

# Scientific Spaces Index & `.ubk` (`ubk.v1`) Agent-Native Skill

Query 苏剑林「科学空间」verified verbatim LaTeX Markdown originals **and** Understand Book's prebuilt `.ubk` (`ubk.v1`) multi-layer semantic graph directly from your local Coding Agent (**Antigravity / Gemini CLI / Codex / Claude Code / Cursor**) over HTTPS — **without opening any browser webpage, without installing an MCP binary, and without downloading a 500 MB repository**.

## 1. Zero-Install Setup (1 Command)

- **Antigravity / Gemini CLI**:
  `mkdir -p ~/.gemini/skills/spaces-index && curl -fsSL <BASE>/skills/spaces-index/SKILL.md -o ~/.gemini/skills/spaces-index/SKILL.md`
- **Codex CLI**:
  `mkdir -p ~/.codex/skills/spaces-index && curl -fsSL <BASE>/skills/spaces-index/SKILL.md -o ~/.codex/skills/spaces-index/SKILL.md`
- **Claude Code**:
  `mkdir -p ~/.claude/skills/spaces-index && curl -fsSL <BASE>/skills/spaces-index/SKILL.md -o ~/.claude/skills/spaces-index/SKILL.md`

### Active `<BASE>` Endpoint
- Primary Upstream Endpoint: `https://caojiaolong.github.io/spaces-index` (override via `SPACES_INDEX_BASE`; if `<BASE>/lens/index.json` returns `HTTP 404` before `.ubk` lens deployment, fall back to `https://adaelon.github.io/spaces-index`).

## 2. Three-Step Zero-Download Retrieval Protocol

Do **not** fetch dozens of full Markdown articles blindly. Navigate from global concept/spine graph -> single-article `.ubk` prebuilt intelligence -> exact verbatim LaTeX Markdown:

### Step 1: Global Concept Graph, Thematic Spine & Throughlines (`lens/index.json` + `catalog.json`)
- Fetch `<BASE>/lens/index.json`:
  - `spine`: 15 thematic chapters/parts covering Tokenizers, Attention, RoPE (`Transformer升级之路`), Training Dynamics & Optimizers (`Muon`, `AdamW`, `Tiger`), PEFT/MoE, Linear Attention/SSM, Contrastive Embeddings, and Diffusion/Flow (`DDPM`).
  - `throughlines`: 8 cross-article theoretical threads linking prerequisite and follow-up posts.
  - `concepts`: 6,600+ canonicalized technical concepts & entities (with bilingual/synonym `aliases`) mapped directly to `postIds`.
  - `articles`: 495 deep-indexed AI/LLM articles with counts of `claims`, `discourse`, `formulas`, and `stops`.
- For non-LLM posts across all 1,350+ articles on Scientific Spaces, fetch `<BASE>/catalog.json`.

### Step 2: Single-Article `.ubk` Prebuilt Multi-Layer Graph (`lens/<id>.json`)
Fetch `<BASE>/lens/<id>.json` (~40–75 KB) to inspect all prebuilt `.ubk` layers for post `<id>` in one request:
1. **`claims`** (Core Propositions): Every key claim/conclusion proved or argued in the article, anchored to `section` and `bodyBlock`.
2. **`discourse`** (**Pass-1 Argumentation Chain**): Paragraph-by-paragraph `mode`, `localFunction`, `rhetoricalMove` (`problem_framing`, `derivation_step`, `argument_support`, etc.), `summary`, and directed logical `relations` (`supports`, `contrasts`, `elaborates`) between steps.
3. **`concepts` & `conceptEdges`** (Canonicalized Concept Graph): All technical concepts/entities in the article (`aliases` for bilingual synonyms, `relatedPostIds` for cross-article jumps) plus 16-type normalized semantic edges (`builds_on`, `defines`, `explains`, `contrasts`, `contradicts`, `supports`, `applies`, `exemplifies`, `refines`, `variant_of`, `part_of`, `analogous_to`).
4. **`keyStops` & `relatedArticles`**: Critical derivation turning points and top 6 prerequisite/follow-up articles.
5. **`formulas`**: Every formula's `section`, `bodyBlock`, `latex`, plain-Chinese `meaning`, and `parameters` (`symbol`, `meaning`, `label`, `domain`, `unit`).

### Step 3: Verbatim Verified Original Markdown (`mirror/<id>/article.md`)
Fetch `<BASE>/mirror/<id>/article.md` whenever you need exact surrounding prose, proofs, code blocks, or verbatim equations verified against `https://spaces.ac.cn/archives/<id>`.

## 3. Mandatory Attribution & Copyright Separation

- All original articles are authored by **苏剑林（科学空间 `https://spaces.ac.cn/archives/<id>`）** under **`CC BY-NC-ND 2.5 CN`**.
- Always cite the article title and `https://spaces.ac.cn/archives/<id>`.
- Strictly distinguish **苏剑林's verbatim prose/equations** (`mirror/<id>/article.md`) from **Understand Book (`.ubk`, `ubk.v1`) prebuilt auxiliary analysis** (`lens/<id>.json`: `claims`, `discourse`, `conceptEdges`, `formulas.meaning`). Never present `.ubk` summaries as verbatim quotes by the author.

## 4. Optional Offline Single-File `.ubk` SQLite & Local Reader Mode

When offline FTS5 full-text SQL search, local `book-mcp`, or 2-second interactive math playgrounds are desired:
- Download single-file SQLite `.ubk` packages (`application_id = 0x55424B31`, `"UBK1"`) from **`https://github.com/adaelon/understand-book-hub/releases/latest`** (`spaces-llm-20261208.ubk` or MIT skeleton `spaces-llm-20261208-lens.ubk`).
- Query directly with Python stdlib `sqlite3` (`nodes`, `nodes_fts`, `discourse`, `concepts`, `concept_edges`, `formulas`, `formula_parameters`, `structure_key_stops`) or open in **Understand Book Desktop** (`https://github.com/adaelon/understand-book/releases/latest`).
