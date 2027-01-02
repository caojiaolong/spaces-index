from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from scripts.build_site import ROOT, build_site
from scripts.ubk_lens import UBK_APP_ID, normalize_prose_math, publish_ubk_lenses
from tests.test_build_site import SAMPLE_POSTS, writable_test_directory
from tests.test_catalog_contract import POST_FIELDS


def _create_minimal_lens_ubk(path: Path, *, app_id: int = UBK_APP_ID) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.execute(f"PRAGMA application_id = {app_id}")
        conn.executescript(
            """
            CREATE TABLE nodes (
                lid TEXT PRIMARY KEY,
                parent_lid TEXT,
                depth INTEGER,
                kind TEXT,
                heading TEXT,
                text TEXT,
                is_leaf INTEGER,
                ord INTEGER
            );
            CREATE TABLE structure_spine (
                ord INTEGER PRIMARY KEY,
                lid TEXT,
                role TEXT,
                heading TEXT,
                summary TEXT
            );
            CREATE TABLE structure_key_stops (
                id TEXT PRIMARY KEY,
                lid TEXT,
                stop_type TEXT,
                title TEXT,
                reason TEXT
            );
            CREATE TABLE structure_throughlines (
                id TEXT PRIMARY KEY,
                name TEXT,
                summary TEXT,
                evidence_lids_json TEXT,
                lids_json TEXT
            );
            CREATE TABLE formulas (
                formula_lid TEXT PRIMARY KEY,
                latex TEXT,
                overall_meaning TEXT,
                terms_json TEXT
            );
            CREATE TABLE formula_parameters (
                formula_lid TEXT,
                ord INTEGER,
                symbol TEXT,
                label TEXT,
                meaning TEXT,
                unit TEXT,
                domain TEXT
            );
            CREATE TABLE concepts (
                id TEXT PRIMARY KEY,
                node_type TEXT,
                name TEXT,
                aliases_json TEXT DEFAULT '[]',
                source_lid TEXT,
                occurrences_json TEXT
            );
            CREATE TABLE concept_edges (
                source TEXT,
                target TEXT,
                edge_type TEXT,
                scope TEXT,
                weight REAL
            );
            CREATE TABLE discourse (
                lid TEXT PRIMARY KEY,
                mode TEXT,
                local_function TEXT,
                rhetorical_move TEXT,
                local_summary TEXT,
                relations_json TEXT
            );
            """
        )
        conn.execute(
            "INSERT INTO structure_spine VALUES (1, '1.12', 'core', NULL, '矩阵优化器脉络')"
        )
        # Skeleton lens mode: heading, text, and formulas.latex are NULL
        conn.execute("INSERT INTO nodes VALUES ('1.12.86', '1.12', 3, 'section', NULL, NULL, 0, 1)")
        conn.execute("INSERT INTO nodes VALUES ('1.12.86.8', '1.12.86', 4, 'section', NULL, NULL, 0, 2)")
        conn.execute("INSERT INTO nodes VALUES ('1.12.87', '1.12', 3, 'section', NULL, NULL, 0, 3)")
        conn.execute(
            "INSERT INTO structure_key_stops VALUES ('stop-1', '1.12.86.8.5', 'formula', 'Muon动量正交化更新', '用msign将动量投影到正交流形')"
        )
        conn.execute(
            "INSERT INTO structure_throughlines VALUES ('tl-1', '谱范数优化主线', '从SGD到Muon', '[\"1.12.86.8.5\", \"1.12.87.2.1\"]', '[]')"
        )
        conn.execute(
            "INSERT INTO discourse VALUES ('1.12.86.8.3', 'analytical', 'definition', 'problem_framing', '定义矩阵参数空间并引出Muon更新规则', '[]')"
        )
        conn.execute(
            "INSERT INTO formulas VALUES ('1.12.86.8.3', NULL, '参数矩阵维度设定', ? )",
            (json.dumps([r"\boldsymbol{W}", r"\mathbb{R}^{n\times m}"]),),
        )
        conn.execute(
            "INSERT INTO formula_parameters VALUES ('1.12.86.8.3', 1, '\\boldsymbol{W}', '参数矩阵', '待优化权重', NULL, '\\mathbb{R}^{n\\times m}')"
        )
        conn.execute(
            "INSERT INTO formulas VALUES ('1.12.86.8.5', NULL, 'Muon参数更新步', ? )",
            (json.dumps([r"\boldsymbol{M}_t", r"\text{msign}"]),),
        )
        conn.execute(
            "INSERT INTO formula_parameters VALUES ('1.12.86.8.5', 1, '\\boldsymbol{M}_t', '动量', 't时刻动量矩阵', NULL, NULL)"
        )
        conn.execute(
            "INSERT INTO concepts VALUES ('c-muon', 'concept', 'Muon优化器', '[\"Muon\", \"Muon optimizer\"]', '1.12.86.8.5', '[\"1.12.87.2.1\"]')"
        )
        conn.execute(
            "INSERT INTO concepts VALUES ('c-adamw', 'concept', 'AdamW', '[]', '1.12.86.8.3', '[]')"
        )
        conn.execute(
            "INSERT INTO concepts VALUES ('claim-1', 'claim', 'Muon通过msign使矩阵参数更新各向同性', '[]', '1.12.86.8.5', '[]')"
        )
        conn.execute(
            "INSERT INTO concept_edges VALUES ('c-muon', 'c-adamw', 'contrasts', 'local', 1.0)"
        )
        conn.commit()
    finally:
        conn.close()


def test_build_site_gracefully_skips_ubk_when_absent() -> None:
    with writable_test_directory() as tmp_path:
        input_path = tmp_path / "posts.json"
        web_dir = tmp_path / "web"
        output_dir = tmp_path / "site"
        web_dir.mkdir()
        (web_dir / "index.html").write_text("<!doctype html><title>Test</title>\n", encoding="utf-8")
        input_path.write_text(json.dumps(SAMPLE_POSTS, ensure_ascii=False), encoding="utf-8")

        catalog = build_site(input_path, output_dir, web_dir=web_dir)
        assert "ubkLenses" not in catalog
        assert not (output_dir / "lens").exists()
        assert all(set(post) == POST_FIELDS for post in catalog["posts"])


def test_publish_ubk_lenses_rejects_non_ubk_sqlite() -> None:
    with writable_test_directory() as tmp_path:
        bad_db = tmp_path / "bad.ubk"
        _create_minimal_lens_ubk(bad_db, app_id=0x12345678)
        with pytest.raises(ValueError, match="not a valid UBK1"):
            publish_ubk_lenses(
                tmp_path / "out",
                [{"id": "10592", "title": "Muon"}],
                {"10592": {"sha256": "abc"}},
                root=tmp_path,
                ubk_path=bad_db,
            )


def test_publish_ubk_lenses_hydrates_display_and_inline_formulas_from_article_tree() -> None:
    with writable_test_directory() as tmp_path:
        ubk_file = tmp_path / "sample-lens.ubk"
        _create_minimal_lens_ubk(ubk_file)
        (tmp_path / "config").mkdir()
        (tmp_path / "config" / "ubk_articles.json").write_text(
            json.dumps({"1.12.86": "10592", "1.12.87": "10122", "1.12.99": "99999"}),
            encoding="utf-8",
        )
        out_dir = tmp_path / "site"
        for pid, title in (("10592", "Muon优化器赏析"), ("10122", "RoPE底数选择")):
            mirror_dir = out_dir / "mirror" / pid
            mirror_dir.mkdir(parents=True)
            article_payload = {
                "tree": [
                    {"tag": "h1", "attrs": {}, "children": [title]},
                    {"tag": "hr", "attrs": {}, "children": []},
                    {"tag": "h2", "attrs": {}, "children": ["算法初探"]},
                    {
                        "tag": "p",
                        "attrs": {},
                        "children": [
                            r"矩阵参数 $\boldsymbol{W}\in\mathbb{R}^{n\times m}$ 的更新如下："
                            "\n"
                            r"\begin{equation}\begin{aligned}\boldsymbol{M}_t &= \beta\boldsymbol{M}_{t-1} + \boldsymbol{G}_t \\ \boldsymbol{W}_t &= \boldsymbol{W}_{t-1} - \eta_t\text{msign}(\boldsymbol{M}_t)\end{aligned}\end{equation}"
                        ],
                    },
                ]
            }
            (mirror_dir / "article.json").write_text(
                json.dumps(article_payload, ensure_ascii=False), encoding="utf-8"
            )

        posts = [
            {"id": "10592", "title": "Muon优化器赏析"},
            {"id": "10122", "title": "RoPE底数选择"},
        ]
        # Notice 99999 is absent from mirrors (e.g. withdrawn or unverified) and must never be published
        mirrors = {"10592": {"sha256": "a"}, "10122": {"sha256": "b"}}

        meta = publish_ubk_lenses(out_dir, posts, mirrors, root=tmp_path, ubk_path=ubk_file)
        assert meta == {
            "10592": {"formulas": 2, "stops": 1, "claims": 1, "discourse": 1},
            "10122": {"formulas": 0, "stops": 0, "claims": 0, "discourse": 0},
        }
        assert not (out_dir / "lens" / "99999.json").exists()

        lens_10592 = json.loads((out_dir / "lens" / "10592.json").read_text(encoding="utf-8"))
        assert lens_10592["partHeading"] == "训练动力学、优化器与规模规律"
        assert lens_10592["formulas"][0]["section"] == "算法初探"
        assert lens_10592["formulas"][0]["bodyBlock"] == 3
        assert r"\boldsymbol{W}\in\mathbb{R}^{n\times m}" in lens_10592["formulas"][0]["latex"]
        assert lens_10592["formulas"][1]["bodyBlock"] == 3
        assert lens_10592["formulas"][1]["latex"].endswith(r"\end{equation}")
        assert lens_10592["keyStops"][0]["bodyBlock"] == 3
        assert lens_10592["claims"][0]["text"] == "Muon通过msign使矩阵参数更新各向同性"
        assert lens_10592["claims"][0]["section"] == "算法初探"
        assert lens_10592["discourse"][0]["rhetoricalMove"] == "problem_framing"
        assert lens_10592["discourse"][0]["section"] == "算法初探"
        assert lens_10592["conceptEdges"][0]["relation"] == "contrasts"
        assert lens_10592["relatedArticles"][0]["id"] == "10122"

        lens_index = json.loads((out_dir / "lens" / "index.json").read_text(encoding="utf-8"))
        assert lens_index["articleCount"] == 2
        assert lens_index["agentEndpoints"]["skill"] == "./skills/spaces-index/SKILL.md"
        muon_entry = next(c for c in lens_index["concepts"] if c["term"] == "Muon优化器")
        assert muon_entry["aliases"] == ["Muon", "Muon optimizer"]
        muon_article_concept = next(c for c in lens_10592["concepts"] if c["id"] == "c-muon")
        assert muon_article_concept["aliases"] == ["Muon", "Muon optimizer"]


def test_reader_js_uses_only_safe_dom_apis() -> None:
    reader_source = (ROOT / "web" / "reader.js").read_text(encoding="utf-8")
    for unsafe_api in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert unsafe_api not in reader_source


def test_normalize_prose_math_wraps_bare_inline_latex_without_touching_plain_words() -> None:
    raw_claim = (
        r"当 \boldsymbol{M}=\text{diag}(\boldsymbol{m}) 为对角阵时，"
        r"\text{msign}(\boldsymbol{M}) = \text{diag}(\text{sign}(\boldsymbol{m}))=\text{sign}(\boldsymbol{M})"
    )
    normalized = normalize_prose_math(raw_claim)
    assert r"$\boldsymbol{M}=\text{diag}(\boldsymbol{m})$" in normalized
    assert r"$\text{msign}(\boldsymbol{M}) = \text{diag}(\text{sign}(\boldsymbol{m}))=\text{sign}(\boldsymbol{M})$" in normalized
    assert normalize_prose_math("learning_rate 和 batch_size 保持不变") == "learning_rate 和 batch_size 保持不变"

