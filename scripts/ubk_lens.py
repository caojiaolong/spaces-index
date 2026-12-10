"""Optional `.ubk` (Understand Book Package, ubk.v1) semantic lens publisher for spaces-index.

Reads a single-file SQLite `.ubk` package (`application_id = 0x55424B31`, "UBK1" — either a
copyright-free `lens` skeleton or a `full` package) using Python's standard `sqlite3` module,
hydrates section headings, formula display expressions, and `data-body-block` coordinates directly
from `spaces-index`'s own verified `mirror/<id>/article.json`, and emits full Agent-native + reader
JSON (`lens/<id>.json` + `lens/index.json`) covering:
  - Pass-1 paragraph-by-paragraph discourse & argumentation chains (`discourse`)
  - Core article propositions/conclusions (`claims`)
  - Technical concept inventory & typed concept-graph relations (`concepts`, `conceptEdges`)
  - Cross-article spine, throughlines, and key derivation stops (`keyStops`, `relatedArticles`)
  - Formula symbol meanings & parameter domain dictionaries (`formulas`)
without modifying any verified `article.md` or `article.json` file.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

UBK_APP_ID = 0x55424B31  # "UBK1"
PART_LIDS = tuple(f"1.{i}" for i in range(9, 19))
DEFAULT_PART_HEADINGS: dict[str, str] = {
    "1.4": "主阅读路线与学习方法",
    "1.5": "微调、规模规律与架构取舍路线",
    "1.6": "四个进阶专题阅读路线",
    "1.7": "合集使用前提与公式兼容说明",
    "1.8": "全书十个专题篇目总览",
    "1.9": "分词、词向量与 Tokenizer",
    "1.10": "Transformer、注意力与预训练模型",
    "1.11": "Transformer 升级之路与位置编码 (RoPE)",
    "1.12": "训练动力学、优化器与规模规律",
    "1.13": "参数高效微调、KV Cache 与 MoE 稀疏架构",
    "1.14": "RNN、线性注意力与状态空间模型 (SSM)",
    "1.15": "句向量、对比学习与向量检索",
    "1.16": "VAE、GAN、Flow 与扩散生成模型",
    "1.17": "矩阵分析、范数、概率与信息论基础",
    "1.18": "早期工程实践与经典专题补充",
}
DEFAULT_UBK_CANDIDATES = (
    Path(".cache/ubk/spaces-llm-20261208-lens.ubk"),
    Path(".cache/ubk/spaces-llm-20261208.ubk"),
    Path("data/spaces-llm-20261208-lens.ubk"),
)
DISPLAY_MATH_RE = re.compile(
    r"(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\begin\{((?:equation|align|aligned|gather)\*?)\}[\s\S]+?\\end\{\2\})"
)
INLINE_MATH_RE = re.compile(r"(\$[^$\n]+\$|\\\([^\n]+?\\\))")
ASCII_KEYWORDS_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{2,}")
CJK_CHUNKS_RE = re.compile(r"[\u4e00-\u9fff]{2,5}")
EXISTING_MATH_RE = re.compile(
    r"(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([^\n]+?\\\)|\$[^$\n]+\$)"
)
EQREF_RE = re.compile(r"\\(?:eqref|ref)\{(?:a\d+-)?(?:eq:)?([^{}]+)\}")
DOUBLE_BS_CMD_RE = re.compile(r"\\\\(?=[A-Za-z]{2,})")
NON_CJK_RUN_RE = re.compile(
    r"(?:\\text\{[^{}]*\}|[A-Za-z0-9\\^_{}()\[\]=+\-*/<>|.,:;!'\"~`\s\u00b1\u00d7\u00f7\u2016\u0370-\u03ff\u2190-\u22ff])+"
)
TEX_TRIGGER_RE = re.compile(
    r"\\[A-Za-z]{2,}|[A-Za-z0-9)}\]\u2016]\s*[_^]\s*(?:\{[^{}]+\}|[A-Za-z0-9\\+\-\u2200-\u22ff])|[\u2200-\u22ff]"
)
SNAKE_CASE_ONLY_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]{2,})+$")
LEADING_PLAIN_WORDS_RE = re.compile(r"^((?:[A-Za-z][A-Za-z0-9-]{1,}\s+)+)(?=\\|[A-Za-z0-9(\[\u2016]+\s*[_^=\u2200-\u22ff])")
UNICODE_TEX_MAP: tuple[tuple[str, str], ...] = (
    ("^⊤", "^{\\top}"),
    ("⊤", "\\top "),
    ("∈", "\\in "),
    ("∉", "\\notin "),
    ("×", "\\times "),
    ("÷", "\\div "),
    ("±", "\\pm "),
    ("‖", "\\Vert "),
    ("∑", "\\sum "),
    ("∏", "\\prod "),
    ("≤", "\\le "),
    ("≥", "\\ge "),
    ("≠", "\\ne "),
    ("≈", "\\approx "),
    ("≡", "\\equiv "),
    ("∝", "\\propto "),
    ("→", "\\to "),
    ("⇒", "\\Rightarrow "),
    ("⇔", "\\Leftrightarrow "),
    ("∞", "\\infty "),
    ("⊙", "\\odot "),
    ("⊗", "\\otimes "),
    ("⊕", "\\oplus "),
)


def _unescaped_braces_balanced(s: str) -> bool:
    depth = 0
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    return depth == 0


def normalize_prose_math(text: str | None) -> str:
    """Wrap bare inline LaTeX fragments inside Chinese prose with `$...$` for MathJax."""
    if not text:
        return ""
    cleaned_input = DOUBLE_BS_CMD_RE.sub(r"\\", text)
    parts = EXISTING_MATH_RE.split(cleaned_input)
    out: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            out.append(EQREF_RE.sub(r"\\text{(\1)}", part))
            continue
        plain = EQREF_RE.sub(r"(\1)", part)

        def repl(match: re.Match[str]) -> str:
            chunk = match.group(0)
            if not TEX_TRIGGER_RE.search(chunk):
                return chunk
            lead = len(chunk) - len(chunk.lstrip(" \t\n,.;:?!"))
            trail_stripped = chunk.rstrip(" \t\n,.;:?!")
            core = chunk[lead : len(trail_stripped)]
            prefix = chunk[:lead]
            suffix = chunk[len(trail_stripped) :]
            if not core or not TEX_TRIGGER_RE.search(core):
                return chunk
            lead_words = LEADING_PLAIN_WORDS_RE.match(core)
            if lead_words:
                prefix += lead_words.group(1)
                core = core[lead_words.end() :]
            if not core or not TEX_TRIGGER_RE.search(core):
                return chunk
            if SNAKE_CASE_ONLY_RE.fullmatch(core.strip()):
                return chunk
            if core.lstrip().startswith(("_", "^")):
                return chunk
            if not _unescaped_braces_balanced(core):
                return chunk
            for u_ch, tex_cmd in UNICODE_TEX_MAP:
                if u_ch in core:
                    core = core.replace(u_ch, tex_cmd)
            return f"{prefix}${core.strip()}${suffix}"

        out.append(NON_CJK_RUN_RE.sub(repl, plain))
    return "".join(out)


def _extract_math_spans(raw_block: str) -> list[tuple[int, bool, str]]:
    """Return `(start_offset, is_display, tex)` for every display & inline math span in `raw_block`."""
    spans: list[tuple[int, bool, str]] = []
    occupied: list[tuple[int, int]] = []
    for match in DISPLAY_MATH_RE.finditer(raw_block):
        spans.append((match.start(), True, match.group(1).strip()))
        occupied.append((match.start(), match.end()))
    for match in INLINE_MATH_RE.finditer(raw_block):
        s, e = match.start(), match.end()
        if any(os <= s < oe or os < e <= oe for os, oe in occupied):
            continue
        spans.append((s, False, match.group(1).strip()))
    spans.sort(key=lambda item: item[0])
    return spans


def _lid_sort_key(lid: str) -> tuple[int, ...]:
    return tuple(int(part) if part.isdigit() else 0 for part in (lid or "").split("."))


def _token_matches(token: str, compact_block: str) -> bool:
    if len(token) == 1 and token.isascii() and token.isalpha():
        return bool(re.search(rf"(?<![A-Za-z\\]){re.escape(token)}(?![A-Za-z])", compact_block))
    return token in compact_block


def _norm_title(value: str | None) -> str:
    text = unicodedata.normalize("NFKC", value or "").casefold()
    return re.sub(r"[\s\W_]+", "", text)


def _article_root_lid(lid: str | None) -> str | None:
    if not lid:
        return None
    parts = lid.split(".")
    if len(parts) >= 3 and f"{parts[0]}.{parts[1]}" in PART_LIDS:
        return f"{parts[0]}.{parts[1]}.{parts[2]}"
    return None


def _tree_node_text(node: Any) -> str:
    if isinstance(node, str):
        return node
    if not isinstance(node, dict):
        return ""
    content = "".join(_tree_node_text(child) for child in node.get("children", []))
    if node.get("tag") == "img":
        return node.get("attrs", {}).get("alt", "")
    return content


def _compact(text: str) -> str:
    cleaned = re.sub(r"^#+\s*", "", text.strip())
    cleaned = re.sub(r"^\$\$|\$\$$", "", cleaned).strip()
    cleaned = re.sub(r"^\\begin\{(?:equation|align|aligned|gather)\*?\}", "", cleaned)
    cleaned = re.sub(r"\\end\{(?:equation|align|aligned|gather)\*?\}$", "", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    return re.sub(r"\s+", "", cleaned)


def resolve_ubk_path(root: Path, explicit: Path | str | None = None) -> Path | None:
    raw = explicit or os.environ.get("SPACES_UBK_LENS", "").strip()
    if raw:
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = root / candidate
        if not candidate.is_file():
            raise FileNotFoundError(f"Configured UBK package does not exist: {candidate}")
        return candidate
    for rel in DEFAULT_UBK_CANDIDATES:
        candidate = root / rel
        if candidate.is_file():
            return candidate
    return None


def _probe_tokens(summary_text: str) -> list[str]:
    tokens: list[str] = []
    for word in ASCII_KEYWORDS_RE.findall(summary_text):
        low = word.casefold()
        if low not in {"the", "and", "for", "with", "from"} and low not in tokens:
            tokens.append(low)
    for chunk in CJK_CHUNKS_RE.findall(summary_text):
        if chunk not in {"指出", "说明", "本文", "介绍", "表示", "通过", "可以", "得到", "其中"} and chunk not in tokens:
            tokens.append(chunk)
    return tokens[:8]


def _hydrate_with_article_tree(
    output_dir: Path,
    post_id: str,
    section_lids: list[str],
    formulas: list[dict[str, Any]],
    stops: list[dict[str, Any]],
    discourse_items: list[dict[str, Any]],
    claims: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Hydrate `bodyBlock`, enclosing section heading, and formula LaTeX from `article.json`."""
    formulas = sorted(formulas, key=lambda item: _lid_sort_key(item["lid"]))
    stops = sorted(stops, key=lambda item: _lid_sort_key(item["lid"]))
    discourse_items = sorted(discourse_items, key=lambda item: _lid_sort_key(item["lid"]))
    claims = sorted(claims, key=lambda item: _lid_sort_key(item["lid"]))

    article_json = output_dir / "mirror" / post_id / "article.json"
    if not article_json.is_file():
        formulas_plain = [
            {
                "lid": f["lid"],
                "section": f.get("section") or "引言",
                "latex": f.get("latex") or "",
                "meaning": f["meaning"],
                "parameters": f["parameters"],
            }
            for f in formulas
        ]
        return formulas_plain, stops, discourse_items, claims

    article = json.loads(article_json.read_text(encoding="utf-8"))
    tree = article.get("tree") or []
    hr_idx = next((i for i, n in enumerate(tree) if isinstance(n, dict) and n.get("tag") == "hr"), -1)
    start = hr_idx + 1

    # Build block metadata: (block_index, raw_text, compact_text, active_section_heading, is_heading)
    blocks: list[tuple[int, str, str, str, str | None]] = []
    current_heading = "引言"
    h2_ranges: list[tuple[str, int, int]] = []
    h2_starts: list[tuple[str, int]] = []
    for idx in range(start, len(tree)):
        node = tree[idx]
        raw = _tree_node_text(node).strip()
        tag = node.get("tag") if isinstance(node, dict) else None
        if tag in {"h2", "h3", "h4"} and raw:
            current_heading = raw
        comp = _compact(raw)
        if comp:
            pos = len(blocks)
            if tag == "h2" and raw:
                h2_starts.append((raw, pos))
            blocks.append((idx, raw, comp, current_heading, tag))

    if not blocks:
        return formulas, stops, discourse_items, claims

    for i, (h_text, s_pos) in enumerate(h2_starts):
        e_pos = h2_starts[i + 1][1] if i + 1 < len(h2_starts) else len(blocks)
        h2_ranges.append((h_text, s_pos, e_pos))

    # Map depth=4 UBK section LIDs 1-to-1 onto h2_ranges when counts align (or prefix align)
    sec_lid_map: dict[str, tuple[str, int, int]] = {}
    if section_lids and h2_ranges:
        for s_lid, h_range in zip(section_lids, h2_ranges):
            sec_lid_map[s_lid] = h_range
    intro_end = h2_starts[0][1] if h2_starts else len(blocks)

    def section_window_for_lid(lid: str) -> tuple[str, int, int] | None:
        parts = lid.split(".")
        if len(parts) >= 4:
            sec_lid = ".".join(parts[:4])
            if sec_lid in sec_lid_map:
                return sec_lid_map[sec_lid]
            # Pre-first-section intro paragraphs (e.g. 1.12.86.3 .. 1.12.86.7)
            if section_lids and _lid_sort_key(sec_lid) < _lid_sort_key(section_lids[0]) and intro_end > 0:
                return ("引言", 0, intro_end)
        return None

    cursor = 0
    sub_cursor_by_pos: dict[int, int] = {}
    used_display_blocks: set[int] = set()
    formulas_out: list[dict[str, Any]] = []
    lid_to_block_pos: dict[str, int] = {}

    for f in formulas:
        weighted_tokens: list[tuple[str, int]] = []
        seen_toks: set[str] = set()
        if f.get("latex"):
            c_lat = _compact(f["latex"])[:28]
            if c_lat:
                weighted_tokens.append((c_lat, 6))
                seen_toks.add(c_lat)
        for t in f.get("terms") or []:
            ct = _compact(str(t))
            if len(ct) >= 2 and ct not in seen_toks and not any("\u4e00" <= ch <= "\u9fff" for ch in ct):
                weighted_tokens.append((ct, 4 if len(ct) >= 4 else 2))
                seen_toks.add(ct)
        for p in f.get("parameters") or []:
            cs = _compact(str(p.get("symbol") or ""))
            if len(cs) >= 1 and cs not in seen_toks:
                weighted_tokens.append((cs, 3 if len(cs) >= 3 else 1))
                seen_toks.add(cs)

        win = section_window_for_lid(f["lid"])
        windows: list[tuple[int, int]] = []
        if win is not None:
            # Strictly stay within the deterministic section window so a formula
            # never jumps into a later section and corrupts monotonic `cursor`.
            if cursor >= win[1] and cursor < win[2]:
                windows.append((cursor, win[2]))
            windows.append((win[1], win[2]))
        else:
            windows.append((cursor, min(len(blocks), cursor + 35)))
            windows.append((0, len(blocks)))

        best_pos = None
        if weighted_tokens:
            for window_start, window_end in windows:
                if window_start >= window_end:
                    continue
                best_score = 0
                for pos in range(window_start, window_end):
                    _, raw_b, comp_b, _, tag_b = blocks[pos]
                    if tag_b in {"pre", "h2", "h3", "h4"}:
                        continue
                    spans_b = _extract_math_spans(raw_b)
                    if not spans_b:
                        continue
                    # Match tokens against actual math spans in the block, never Python code or prose!
                    comp_math_only = " ".join(_compact(sp[2]) for sp in spans_b)
                    hit_weight = sum(w for tok, w in weighted_tokens[:10] if _token_matches(tok, comp_math_only))
                    if hit_weight == 0:
                        continue
                    has_display = any(sp[1] for sp in spans_b)
                    reuse_penalty = 2 if (pos in used_display_blocks and len(weighted_tokens) >= 2) else 0
                    backtrack_penalty = 0 if pos >= cursor else 2
                    score = hit_weight * 2 + (2 if has_display else 0) - reuse_penalty - backtrack_penalty
                    if score > best_score:
                        best_score = score
                        best_pos = pos
                if best_pos is not None and (best_score >= 4 or win is not None):
                    break

        latex = f.get("latex") or ""
        section = win[0] if win is not None else (f.get("section") or "引言")
        entry_f: dict[str, Any] = {
            "lid": f["lid"],
            "section": section,
            "latex": latex,
            "meaning": normalize_prose_math(f["meaning"]),
            "parameters": [
                {
                    **p,
                    "meaning": normalize_prose_math(p.get("meaning")),
                }
                for p in (f["parameters"] or [])
            ],
        }
        if best_pos is not None:
            b_idx, raw_b, _, sec_h, _ = blocks[best_pos]
            if best_pos >= cursor and (win is None or best_pos < win[2]):
                cursor = best_pos
            used_display_blocks.add(best_pos)
            lid_to_block_pos[f["lid"]] = best_pos
            entry_f["bodyBlock"] = b_idx
            entry_f["section"] = sec_h
            if not entry_f["latex"]:
                spans = _extract_math_spans(raw_b)
                if spans:
                    min_sub = sub_cursor_by_pos.get(best_pos, 0)
                    best_span_idx = 0
                    best_span_score = -999
                    for s_idx, (_, is_disp, tex_span) in enumerate(spans):
                        comp_span = _compact(tex_span)
                        hit_w = sum(w for tok, w in weighted_tokens if _token_matches(tok, comp_span))
                        if hit_w == 0:
                            continue
                        order_bonus = 2 if s_idx >= min_sub else -2
                        disp_bonus = 2 if is_disp else 0
                        sc = hit_w * 3 + disp_bonus + order_bonus
                        if sc > best_span_score:
                            best_span_score = sc
                            best_span_idx = s_idx
                    if best_span_score > -999:
                        entry_f["latex"] = spans[best_span_idx][2]
                        if best_span_idx >= min_sub:
                            sub_cursor_by_pos[best_pos] = best_span_idx + 1
                    else:
                        disp_only = [sp[2] for sp in spans if sp[1]]
                        entry_f["latex"] = disp_only[0] if disp_only else "  ".join(sp[2] for sp in spans[:3])
        formulas_out.append(entry_f)

    # Second pass: let unmatched formulas inherit section/bodyBlock from same-subsection siblings
    subsec_anchor: dict[str, tuple[int | None, str]] = {}
    for entry_f in formulas_out:
        prefix = ".".join(entry_f["lid"].split(".")[:4])
        if entry_f.get("bodyBlock") is not None and prefix not in subsec_anchor:
            subsec_anchor[prefix] = (entry_f["bodyBlock"], entry_f["section"])
    for entry_f in formulas_out:
        prefix = ".".join(entry_f["lid"].split(".")[:4])
        if entry_f.get("bodyBlock") is None:
            if prefix in subsec_anchor:
                b_idx, sec_h = subsec_anchor[prefix]
                if b_idx is not None:
                    entry_f["bodyBlock"] = b_idx
                entry_f["section"] = sec_h
            else:
                win = section_window_for_lid(entry_f["lid"])
                if win is not None and win[1] < len(blocks):
                    entry_f["bodyBlock"] = blocks[win[1]][0]
                    entry_f["section"] = win[0]
        if not entry_f["latex"] and entry_f.get("parameters"):
            syms = [str(p["symbol"]).strip() for p in entry_f["parameters"][:5] if p.get("symbol")]
            if syms:
                entry_f["latex"] = ", \\; ".join(syms)

    def locate_prose_item(lid: str, text_hint: str, min_pos: int = 0) -> tuple[int | None, str, int]:
        if lid in lid_to_block_pos:
            pos = lid_to_block_pos[lid]
            return blocks[pos][0], blocks[pos][3], pos
        win = section_window_for_lid(lid)
        w_start, w_end = (win[1], win[2]) if win is not None else (0, len(blocks))
        sec_default = win[0] if win is not None else "引言"
        # Check exact prefix formula anchor inside window
        lid_prefix = lid.rsplit(".", 1)[0]
        near = next(
            (pos for flid, pos in lid_to_block_pos.items() if flid == lid or flid.startswith(lid + ".") or flid.startswith(lid_prefix + ".")),
            None,
        )
        probes = _probe_tokens(text_hint)
        best_p = None
        best_sc = 0
        search_from = max(w_start, min_pos) if max(w_start, min_pos) < w_end else w_start
        for p in range(search_from, w_end):
            _, _, comp_b, _, tag = blocks[p]
            if tag in {"h2", "h3"} and p + 1 < w_end:
                continue
            comp_low = comp_b.casefold()
            sc = sum(2 if tok.isascii() else 1 for tok in probes if tok in comp_low)
            if sc > best_sc:
                best_sc = sc
                best_p = p
        if best_p is not None and best_sc >= 2:
            return blocks[best_p][0], blocks[best_p][3], best_p
        if near is not None and w_start <= near < w_end:
            return blocks[near][0], blocks[near][3], near
        fallback_p = min(max(w_start + (1 if w_start < w_end - 1 and blocks[w_start][4] == "h2" else 0), min_pos), len(blocks) - 1)
        if w_start <= fallback_p < w_end:
            return blocks[fallback_p][0], blocks[fallback_p][3], fallback_p
        if w_start < len(blocks):
            return blocks[w_start][0], sec_default, w_start
        return None, sec_default, min_pos

    stops_out: list[dict[str, Any]] = []
    stop_cursor = 0
    for st in stops:
        b_idx, sec_h, stop_cursor = locate_prose_item(
            st["lid"], f"{st.get('title', '')} {st.get('reason', '')}", stop_cursor
        )
        entry_s: dict[str, Any] = {
            "id": st["id"],
            "lid": st["lid"],
            "section": sec_h,
            "stopType": st["stopType"],
            "title": normalize_prose_math(st["title"]),
            "reason": normalize_prose_math(st["reason"]),
        }
        if b_idx is not None:
            entry_s["bodyBlock"] = b_idx
        stops_out.append(entry_s)

    discourse_out: list[dict[str, Any]] = []
    disc_cursor = 0
    for d in discourse_items:
        b_idx, sec_h, disc_cursor = locate_prose_item(d["lid"], d.get("summary", ""), disc_cursor)
        entry_d: dict[str, Any] = {
            "lid": d["lid"],
            "section": sec_h,
            "mode": d["mode"],
            "localFunction": d["localFunction"],
            "rhetoricalMove": d["rhetoricalMove"],
            "summary": normalize_prose_math(d["summary"]),
        }
        if d.get("relations"):
            entry_d["relations"] = d["relations"]
        if b_idx is not None:
            entry_d["bodyBlock"] = b_idx
        discourse_out.append(entry_d)

    claims_out: list[dict[str, Any]] = []
    claim_cursor = 0
    for cl in claims:
        b_idx, sec_h, claim_cursor = locate_prose_item(cl["lid"], cl.get("text", ""), claim_cursor)
        entry_c: dict[str, Any] = {
            "id": cl["id"],
            "lid": cl["lid"],
            "section": sec_h,
            "text": normalize_prose_math(cl["text"]),
        }
        if b_idx is not None:
            entry_c["bodyBlock"] = b_idx
        claims_out.append(entry_c)

    return formulas_out, stops_out, discourse_out, claims_out


def publish_ubk_lenses(
    output_dir: Path,
    catalog_posts: list[dict[str, Any]],
    mirrors: dict[str, Any],
    *,
    root: Path,
    ubk_path: Path | str | None = None,
) -> dict[str, dict[str, int]]:
    resolved = resolve_ubk_path(root, ubk_path)
    if resolved is None or not mirrors:
        return {}

    static_map_path = root / "config" / "ubk_articles.json"
    static_lid_map: dict[str, str] = (
        json.loads(static_map_path.read_text(encoding="utf-8"))
        if static_map_path.is_file()
        else {}
    )

    uri = resolved.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        app_id = conn.execute("PRAGMA application_id").fetchone()[0]
        if app_id != UBK_APP_ID:
            raise ValueError(f"{resolved} is not a valid UBK1 SQLite package (0x{app_id:08x})")

        table_names = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }

        allowed_ids = set(mirrors)
        by_id = {p["id"]: p for p in catalog_posts if p["id"] in allowed_ids}
        by_title = {_norm_title(p["title"]): p for p in catalog_posts if p["id"] in allowed_ids}

        spine_rows = [dict(r) for r in conn.execute("SELECT * FROM structure_spine ORDER BY ord")]
        for r in spine_rows:
            if not r.get("heading"):
                r["heading"] = DEFAULT_PART_HEADINGS.get(r["lid"], r["lid"])
        part_headings = {r["lid"]: r["heading"] for r in spine_rows}
        part_summaries = {r["lid"]: (r.get("summary") or "") for r in spine_rows}

        placeholders = ",".join("?" for _ in PART_LIDS)
        raw_articles = conn.execute(
            f"SELECT lid, parent_lid, heading, ord FROM nodes "
            f"WHERE depth=3 AND kind='section' AND parent_lid IN ({placeholders}) ORDER BY ord",
            PART_LIDS,
        ).fetchall()

        lid_to_pid: dict[str, str] = {}
        pid_to_part: dict[str, str] = {}
        pid_to_part_summary: dict[str, str] = {}
        part_post_ids: dict[str, list[str]] = defaultdict(list)

        for row in raw_articles:
            alid = row["lid"]
            pid = static_lid_map.get(alid)
            if not pid:
                heading = row["heading"] or ""
                leaves = conn.execute(
                    "SELECT text FROM nodes WHERE lid LIKE ? AND is_leaf=1 ORDER BY ord LIMIT 8",
                    (alid + ".%",),
                ).fetchall()
                joined = "\n".join((r["text"] or "") for r in leaves if r["text"])
                m = re.search(r"spaces\.ac\.cn/archives/(\d+)", joined)
                if m:
                    pid = m.group(1)
                elif heading and _norm_title(heading) in by_title:
                    pid = by_title[_norm_title(heading)]["id"]
            if pid and pid in by_id:
                lid_to_pid[alid] = pid
                pid_to_part[pid] = part_headings.get(row["parent_lid"], "")
                pid_to_part_summary[pid] = part_summaries.get(row["parent_lid"], "")
                if pid not in part_post_ids[row["parent_lid"]]:
                    part_post_ids[row["parent_lid"]].append(pid)

        if not lid_to_pid:
            return {}

        # Depth=4 section LIDs per article for 1-to-1 h2 alignment
        sec_lids_by_alid: dict[str, list[str]] = defaultdict(list)
        for r in conn.execute(
            "SELECT lid, parent_lid FROM nodes WHERE depth=4 AND kind='section' ORDER BY ord"
        ):
            if r["parent_lid"] in lid_to_pid:
                sec_lids_by_alid[r["parent_lid"]].append(r["lid"])

        stops_by_alid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in conn.execute("SELECT id, lid, stop_type, title, reason FROM structure_key_stops"):
            alid = _article_root_lid(r["lid"])
            if alid in lid_to_pid:
                stops_by_alid[alid].append(
                    {
                        "id": r["id"],
                        "lid": r["lid"],
                        "section": "引言",
                        "stopType": r["stop_type"],
                        "title": r["title"],
                        "reason": r["reason"],
                    }
                )

        # Pass-1 discourse table (paragraph-by-paragraph argumentation & local summaries)
        discourse_by_alid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        if "discourse" in table_names:
            for r in conn.execute(
                "SELECT lid, mode, local_function, rhetorical_move, local_summary, relations_json FROM discourse"
            ):
                alid = _article_root_lid(r["lid"])
                if alid not in lid_to_pid:
                    continue
                summary = (r["local_summary"] or "").strip()
                if not summary:
                    continue
                # Skip attribution header/footer meta rows
                if r["mode"] == "meta" and any(
                    kw in summary for kw in ("苏剑林", "转载", "科学空间FAQ", "本文地址")
                ):
                    continue
                rels_raw = json.loads(r["relations_json"] or "[]")
                rels = [
                    {
                        "targetLid": rel.get("target_lid"),
                        "type": rel.get("type"),
                        "direction": rel.get("direction"),
                    }
                    for rel in rels_raw
                    if isinstance(rel, dict) and rel.get("target_lid") and rel.get("type")
                ]
                discourse_by_alid[alid].append(
                    {
                        "lid": r["lid"],
                        "mode": r["mode"] or "",
                        "localFunction": r["local_function"] or "",
                        "rhetoricalMove": r["rhetorical_move"] or "",
                        "summary": summary,
                        "relations": rels,
                    }
                )

        params_by_flid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in conn.execute(
            "SELECT formula_lid, symbol, label, meaning, unit, domain FROM formula_parameters ORDER BY ord"
        ):
            sym_clean = DOUBLE_BS_CMD_RE.sub(r"\\", (r["symbol"] or "").strip())
            item: dict[str, Any] = {"symbol": sym_clean, "meaning": r["meaning"]}
            if r["label"]:
                item["label"] = r["label"]
            if r["unit"]:
                item["unit"] = r["unit"]
            if r["domain"]:
                item["domain"] = DOUBLE_BS_CMD_RE.sub(r"\\", r["domain"].strip())
            params_by_flid[r["formula_lid"]].append(item)

        formulas_by_alid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in conn.execute("SELECT formula_lid, latex, overall_meaning, terms_json FROM formulas"):
            alid = _article_root_lid(r["formula_lid"])
            if alid in lid_to_pid:
                raw_terms = json.loads(r["terms_json"] or "[]")
                clean_terms = [DOUBLE_BS_CMD_RE.sub(r"\\", str(t)) for t in raw_terms]
                formulas_by_alid[alid].append(
                    {
                        "lid": r["formula_lid"],
                        "section": "引言",
                        "latex": DOUBLE_BS_CMD_RE.sub(r"\\", (r["latex"] or "").strip()),
                        "terms": clean_terms,
                        "meaning": r["overall_meaning"],
                        "parameters": params_by_flid.get(r["formula_lid"], []),
                    }
                )

        # Concepts, Entities, and Core Claims
        all_nodes_by_id: dict[str, dict[str, Any]] = {}
        concept_info: dict[str, dict[str, Any]] = {}
        claims_by_alid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        pid_concepts: dict[str, list[str]] = defaultdict(list)
        pid_concept_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
        pid_node_ids: dict[str, set[str]] = defaultdict(set)

        concept_cols = {c[1] for c in conn.execute("PRAGMA table_info(concepts)")}
        has_aliases_col = "aliases_json" in concept_cols
        concept_query = (
            "SELECT id, node_type, name, aliases_json, source_lid, occurrences_json FROM concepts"
            if has_aliases_col
            else "SELECT id, node_type, name, '[]' AS aliases_json, source_lid, occurrences_json FROM concepts"
        )

        for r in conn.execute(concept_query):
            cname = (r["name"] or "").strip()
            ntype = r["node_type"] or "concept"
            if not cname:
                continue
            raw_aliases = json.loads(r["aliases_json"] or "[]")
            aliases = [str(a).strip() for a in raw_aliases if str(a).strip() and str(a).strip() != cname]
            occs = json.loads(r["occurrences_json"] or "[]")
            if r["source_lid"]:
                occs = [r["source_lid"], *occs]
            pids: list[str] = []
            seen: set[str] = set()
            for olid in occs:
                alid = _article_root_lid(olid)
                if alid and alid in lid_to_pid:
                    pid = lid_to_pid[alid]
                    if pid not in seen:
                        seen.add(pid)
                        pids.append(pid)
            if not pids:
                continue

            all_nodes_by_id[r["id"]] = {"id": r["id"], "type": ntype, "name": cname, "pids": pids}
            for p in pids:
                pid_node_ids[p].add(r["id"])

            if ntype == "claim":
                src_lid = r["source_lid"] or (occs[0] if occs else "")
                alid = _article_root_lid(src_lid)
                if alid in lid_to_pid:
                    claims_by_alid[alid].append(
                        {"id": r["id"], "lid": src_lid, "text": cname}
                    )
                continue

            if len(cname) > 40:
                continue
            concept_info[r["id"]] = {
                "id": r["id"],
                "type": ntype,
                "name": cname,
                "aliases": aliases,
                "pids": pids,
            }
            for p in pids:
                other_pids = [op for op in pids if op != p]
                rec: dict[str, Any] = {
                    "id": r["id"],
                    "type": ntype,
                    "name": cname,
                    "relatedPostIds": other_pids,
                }
                if aliases:
                    rec["aliases"] = aliases
                pid_concept_records[p].append(rec)
            if len(pids) <= 18:
                for p in pids[:12]:
                    if cname not in pid_concepts[p] and len(pid_concepts[p]) < 18:
                        pid_concepts[p].append(cname)

        related: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

        def link_posts(p1: str, p2: str, rel: str, via: str, score: float) -> None:
            if p1 == p2 or p1 not in by_id or p2 not in by_id:
                return
            entry = related[p1].get(p2)
            if entry is None:
                related[p1][p2] = {"relation": rel, "via": [via], "score": score}
            else:
                entry["score"] += score
                if via not in entry["via"] and len(entry["via"]) < 3:
                    entry["via"].append(via)

        throughlines_out = []
        for r in conn.execute("SELECT * FROM structure_throughlines ORDER BY id"):
            ev = json.loads(r["evidence_lids_json"] or "[]") + json.loads(r["lids_json"] or "[]")
            tl_pids: list[str] = []
            for elid in ev:
                alid = _article_root_lid(elid)
                if alid and alid in lid_to_pid and lid_to_pid[alid] not in tl_pids:
                    tl_pids.append(lid_to_pid[alid])
            for p1 in tl_pids:
                for p2 in tl_pids:
                    link_posts(p1, p2, "throughline", f"跨篇主线：{r['name']}", 3.5)
            throughlines_out.append(
                {
                    "id": r["id"],
                    "name": r["name"],
                    "summary": r["summary"],
                    "postIds": tl_pids,
                }
            )

        edges_by_pid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        edge_cols = {c[1] for c in conn.execute("PRAGMA table_info(concept_edges)")}
        edge_query = (
            "SELECT source, target, edge_type, scope, weight FROM concept_edges"
            if "scope" in edge_cols
            else "SELECT source, target, edge_type, 'local' AS scope, weight FROM concept_edges"
        )
        for r in conn.execute(edge_query):
            n1, n2 = all_nodes_by_id.get(r["source"]), all_nodes_by_id.get(r["target"])
            if n1 and n2 and r["edge_type"] != "same_entity" and n1["name"].casefold() != n2["name"].casefold():
                w = float(r["weight"] or 1.0)
                shared_pids = set(n1["pids"]) & set(n2["pids"])
                target_pids = shared_pids if shared_pids else (set(n1["pids"][:2]) | set(n2["pids"][:2]))
                edge_rec = {
                    "source": n1["id"],
                    "sourceName": n1["name"],
                    "sourceType": n1["type"],
                    "target": n2["id"],
                    "targetName": n2["name"],
                    "targetType": n2["type"],
                    "relation": r["edge_type"],
                    "scope": r["scope"] or "local",
                    "weight": w,
                }
                for p in target_pids:
                    edges_by_pid[p].append(edge_rec)

            c1, c2 = concept_info.get(r["source"]), concept_info.get(r["target"])
            if c1 and c2 and len(c1["pids"]) <= 6 and len(c2["pids"]) <= 6:
                via = f"{c1['name']} → {c2['name']}"
                for p1 in c1["pids"][:3]:
                    for p2 in c2["pids"][:3]:
                        link_posts(p1, p2, r["edge_type"], via, float(r["weight"] or 1.0))

        for c in concept_info.values():
            if 2 <= len(c["pids"]) <= 7:
                for p1 in c["pids"]:
                    for p2 in c["pids"]:
                        link_posts(p1, p2, "shared_concept", c["name"], 1.4)

        lens_dir = output_dir / "lens"
        lens_dir.mkdir(parents=True, exist_ok=True)
        published_meta: dict[str, dict[str, int]] = {}
        index_articles = []

        for alid, pid in sorted(lid_to_pid.items(), key=lambda kv: int(kv[1])):
            post = by_id[pid]
            formulas_out, stops_out, discourse_out, claims_out = _hydrate_with_article_tree(
                output_dir,
                pid,
                sec_lids_by_alid.get(alid, []),
                formulas_by_alid.get(alid, []),
                stops_by_alid.get(alid, []),
                discourse_by_alid.get(alid, []),
                claims_by_alid.get(alid, []),
            )
            rel_sorted = sorted(related.get(pid, {}).items(), key=lambda kv: -kv[1]["score"])[:6]
            rel_out = [
                {
                    "id": rpid,
                    "title": by_id[rpid]["title"],
                    "relation": rinfo["relation"],
                    "via": rinfo["via"],
                }
                for rpid, rinfo in rel_sorted
            ]
            # Deduplicate and rank concept edges for this article (prefer concept<->concept & high weight)
            seen_edges: set[tuple[str, str, str]] = set()
            ranked_edges = sorted(
                edges_by_pid.get(pid, []),
                key=lambda e: (
                    -(e["sourceType"] != "claim" and e["targetType"] != "claim"),
                    -e["weight"],
                ),
            )
            edges_out = []
            for e in ranked_edges:
                ekey = (e["source"], e["relation"], e["target"])
                if ekey in seen_edges:
                    continue
                seen_edges.add(ekey)
                edges_out.append(e)

            concepts_full = sorted(
                pid_concept_records.get(pid, []),
                key=lambda item: (len(item["relatedPostIds"]) == 0, len(item["relatedPostIds"]), item["name"]),
            )

            payload = {
                "schemaVersion": 1,
                "format": "ubk.v1",
                "postId": pid,
                "title": post["title"],
                "partHeading": pid_to_part.get(pid, ""),
                "partSummary": pid_to_part_summary.get(pid, ""),
                "ubkLid": alid,
                "attribution": {
                    "generator": "Understand Book (.ubk)",
                    "format": "ubk.v1",
                    "hubUrl": "https://github.com/adaelon/understand-book-hub",
                    "readerUrl": "https://github.com/adaelon/understand-book",
                    "skillPath": "./skills/spaces-index/SKILL.md",
                    "notice": (
                        "本数据由 Understand Book (.ubk, ubk.v1) 预构建生成（含 Pass-1 逐段论证脉络、核心论断、概念关系图谱与公式符号字典），"
                        "供本地 Coding Agent（Antigravity / Codex / Claude Code）零安装直连查询及网页辅助导读；"
                        "属于系统辅助解读，非苏剑林老师撰写，亦不改动任何正文或 Markdown 原文。"
                    ),
                },
                "topConcepts": pid_concepts.get(pid, []),
                "concepts": concepts_full,
                "conceptEdges": edges_out,
                "claims": claims_out,
                "discourse": discourse_out,
                "keyStops": stops_out,
                "formulas": formulas_out,
                "relatedArticles": rel_out,
            }
            (lens_dir / f"{pid}.json").write_text(
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
                newline="\n",
            )
            published_meta[pid] = {
                "formulas": len(formulas_out),
                "stops": len(stops_out),
                "claims": len(claims_out),
                "discourse": len(discourse_out),
            }
            index_articles.append(
                {
                    "id": pid,
                    "title": post["title"],
                    "part": pid_to_part.get(pid, ""),
                    "formulas": len(formulas_out),
                    "stops": len(stops_out),
                    "claims": len(claims_out),
                    "discourse": len(discourse_out),
                    "concepts": pid_concepts.get(pid, [])[:8],
                }
            )

        merged_concepts: dict[str, dict[str, Any]] = {}
        for c in concept_info.values():
            if len(c["name"]) < 2:
                continue
            key = c["name"].casefold()
            if key not in merged_concepts:
                entry_obj: dict[str, Any] = {
                    "term": c["name"],
                    "type": c["type"],
                    "postIds": list(c["pids"]),
                }
                if c.get("aliases"):
                    entry_obj["aliases"] = list(c["aliases"])
                merged_concepts[key] = entry_obj
            else:
                for p in c["pids"]:
                    if p not in merged_concepts[key]["postIds"]:
                        merged_concepts[key]["postIds"].append(p)
                if c.get("aliases"):
                    ex_al = merged_concepts[key].setdefault("aliases", [])
                    for a in c["aliases"]:
                        if a not in ex_al:
                            ex_al.append(a)

        top_terms = sorted(
            merged_concepts.values(),
            key=lambda x: (-(2 <= len(x["postIds"]) <= 25), -len(x["postIds"]), len(x["term"])),
        )

        (lens_dir / "index.json").write_text(
            json.dumps(
                {
                    "schemaVersion": 1,
                    "format": "ubk.v1",
                    "sourcePackage": resolved.name,
                    "hubUrl": "https://github.com/adaelon/understand-book-hub",
                    "readerUrl": "https://github.com/adaelon/understand-book",
                    "agentEndpoints": {
                        "catalog": "./catalog.json",
                        "lensIndex": "./lens/index.json",
                        "articleLens": "./lens/{id}.json",
                        "verifiedMarkdown": "./mirror/{id}/article.md",
                        "skill": "./skills/spaces-index/SKILL.md",
                    },
                    "articleCount": len(index_articles),
                    "conceptCount": len(top_terms),
                    "spine": [
                        {
                            "lid": r["lid"],
                            "role": r["role"],
                            "heading": r["heading"],
                            "summary": r["summary"],
                            "postIds": part_post_ids.get(r["lid"], []),
                        }
                        for r in spine_rows
                    ],
                    "throughlines": throughlines_out,
                    "articles": index_articles,
                    "concepts": top_terms,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            encoding="utf-8",
            newline="\n",
        )
        return published_meta
    finally:
        conn.close()
