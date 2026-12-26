"""Gradio web UI for DanbooruTagQuery inference.

Uses tag_category.json sidecar — no SQLite, no API calls. Supports an
optional runtime model switcher (HF hub variants) and a harmless ZeroGPU
marker for Hugging Face Spaces (MockSpaces stub when ``spaces`` absent).
"""

from __future__ import annotations

import inspect
import tempfile
import time

import gradio as gr
from PIL import Image

from .core import CATEGORY_MAP, get_category_name
from .generator import DEFAULT_BLACKLIST

DEFAULT_BLACKLIST_TEXT = ", ".join(DEFAULT_BLACKLIST)

try:
    import spaces
except ImportError:
    class MockSpaces:
        def GPU(self, func=None, **kwargs):
            if func is not None and callable(func):
                # Used as @spaces.GPU
                return func

            # Used as @spaces.GPU(...)
            def decorator(f):
                return f
            return decorator

    spaces = MockSpaces()

DEFAULT_TOP_K = None
DEFAULT_MIN_SCORE = 0.2

# Fallback sampling presets if the artifact's meta.json has no "inference"
# block. Shipped artifacts carry their own (measured) presets there.
FALLBACK_PRESETS = {
    "balanced": {
        "label": "⚖️ Balanced (default)", "temperature": 0.9, "top_k": 20, "top_p": None,
        "description": "**Balanced** — the knee point: best accuracy/length trade-off (val F1 0.331, ~17 tags added). Start here.",
    },
    "accurate": {
        "label": "🎯 Most accurate (max F1)", "temperature": 1.5, "top_k": 20, "top_p": None,
        "description": "**Most accurate** — highest hidden-tag F1 in the sweep (0.337), but longer sets (~21 tags) and lower precision (~0.45).",
    },
    "conservative": {
        "label": "🛡️ Conservative (greedy)", "temperature": 0.0, "top_k": None, "top_p": None,
        "description": "**Conservative** — deterministic greedy completion: highest precision (0.65), shortest safe set, same result every run (F1 0.292).",
    },
    "creative": {
        "label": "🎨 Creative", "temperature": 0.7, "top_k": None, "top_p": None,
        "description": "**Creative** — no top-k truncation: genuinely different completions each run (Jaccard 0.27) while F1 stays at greedy level (0.292). Best for inspiration and alternates.",
    },
    "wild": {
        "label": "🌪️ Wild (chaos)", "temperature": 1.5, "top_k": None, "top_p": None,
        "description": "**Wild** — maximum chaos: sets balloon to the length cap and F1 collapses (0.08). Brainstorming only; expect garbage tags.",
    },
}

_CATEGORY_NAMES = sorted(CATEGORY_MAP.values())


def format_tag(tag: str, use_underscore: bool) -> str:
    return tag if use_underscore else tag.replace("_", " ")


def enrich_tags(
    tags_scores: list[tuple[str, float]], cat_map: dict[str, int]
) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for tag, score in tags_scores:
        result[tag] = {
            "score": score,
            "category": cat_map.get(tag, 0),
            "category_name": get_category_name(cat_map, tag),
        }
    return result


def build_app(
    predict_fn,
    cat_map: dict[str, int],
    model_choices: list[str] | None = None,
    get_model_predict_fn=None,
    hf_repo: str | None = None,
    generator=None,
    generator_variants: list[str] | None = None,
    get_generator_fn=None,
    generator_variant: str | None = None,
):
    """Build Gradio app.

    Parameters
    ----------
    predict_fn : callable
        ``predict_fn(pil_image: PIL.Image) -> list[tuple[str, float]]``
        Returns [(tag, score), …] sorted by score descending.
    cat_map : dict[str, int]
        tag -> category_id mapping from tag_category.json.
    model_choices : list[str] | None
        Model variant names for the switcher dropdown. None → no switcher.
    get_model_predict_fn : callable | None
        ``get_model_predict_fn(variant) -> (predict_fn, cat_map)`` used by the
        model switcher at runtime. Required when model_choices is given.
    hf_repo : str | None
        Model card link target (defaults to no card when None).
    """
    state = {
        "all_logits": None,
        "tag_metadata": None,
        "current_image": None,
        "predict_fn": predict_fn,
        "cat_map": cat_map,
    }

    css = """
    #csv-wrap, #compl-wrap { position: relative; }
    #copy-csv-btn, #copy-compl-btn { position: absolute; top: 4px; right: 4px; z-index: 10;
                    min-width: 0; padding: 0 6px; height: 24px;
                    font-size: 13px; line-height: 24px; }

    /* wider layout — don't cap the container */
    .gradio-container { max-width: 100% !important; }
    /* image box fills the left column, matching the params box height on the
       right; object-fit: contain letterboxes (no crop) */
    #dq-image { display: flex; flex-direction: column; }
    #dq-image .image-container,
    #dq-image .image-preview-container {
        flex: 1;
        min-height: 320px;
    }
    #dq-image .image-container img {
        object-fit: contain !important;   /* whole image, padded, no crop */
        width: 100% !important;
        height: 100% !important;
        background: #000;
    }
    """

    # Gradio 6 moved theme/css from Blocks() to launch(); Gradio 5 wants
    # them in Blocks() and REJECTS them in launch(). Branch on major version
    # for construction, and stash for launch-paths via _launch_compat below.
    try:
        _g_major = int(str(gr.__version__).split(".")[0])
    except Exception:
        _g_major = 5
    _blocks_ctx = (gr.Blocks(title="DanbooruTagQuery") if _g_major >= 6
                   else gr.Blocks(title="DanbooruTagQuery", theme=gr.themes.Soft(), css=css))
    with _blocks_ctx as app:
        gr.Markdown("# 🏷️ DanbooruTagQuery")

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(
                    label="Image",
                    type="pil",
                    sources=["upload", "clipboard"],
                    elem_id="dq-image",
                )
                url_input = gr.Textbox(
                    label="Image URL",
                    placeholder="Paste image URL and press Enter",
                )
                with gr.Row():
                    analyze_btn = gr.Button("🔍 Analyze", variant="primary", scale=2)
                    clear_btn = gr.Button("🗑️ Clear", scale=1)
                    if hf_repo:
                        gr.Markdown(
                            f'[📄 **Model Card**](https://huggingface.co/{hf_repo})'
                        )

                model_dropdown = None
                model_status = None
                if model_choices:
                    gr.Markdown("### 🤖 Model")
                    model_dropdown = gr.Dropdown(
                        choices=model_choices,
                        value=model_choices[0] if model_choices else None,
                        label="Model variant",
                        interactive=True,
                    )
                    model_status = gr.Markdown("Ready")

            with gr.Column(scale=1):
                top_k = gr.Number(
                    label="Top-K", value=DEFAULT_TOP_K, minimum=0, step=1
                )
                min_score = gr.Slider(
                    label="Min Score",
                    value=DEFAULT_MIN_SCORE,
                    minimum=0.0,
                    maximum=1.0,
                    step=0.01,
                )
                sort_by = gr.Radio(
                    label="Sort by", choices=["score", "name"], value="score"
                )
                use_underscore = gr.Checkbox(
                    label="Use underscore (_)", value=False
                )
                categories = gr.CheckboxGroup(
                    label="Categories",
                    choices=_CATEGORY_NAMES,
                    value=["general"],
                )

        # ── outputs ──
        # Comma-separated first: Gradio lazily renders unvisited tabs, so a
        # non-first default tab shows nothing on the first Analyze update.
        with gr.Tabs():
            with gr.TabItem("📝 Comma-separated"):
                with gr.Column(elem_id="csv-wrap"):
                    tag_string = gr.Textbox(label="Tags", lines=6, elem_id="csv-text")
                    copy_btn = gr.Button("📋", elem_id="copy-csv-btn")
            with gr.TabItem("📋 Tag list"):
                tag_table = gr.HTML(label="Tags")

        # ── status row ──
        with gr.Row():
            status = gr.Markdown("Ready. Load an image and click **Analyze**.")

        # ── tag score query ──
        gr.Markdown("### 🔍 Tag score query")
        with gr.Row():
            tag_query = gr.Textbox(
                label="Search tag",
                placeholder="Type to search…",
                scale=3,
            )
        tag_query_output = gr.HTML(label="Results")

        # ── Danbooru Tag Generator ──
        gr.Markdown("### 🧩 Danbooru Tag Generator")
        if generator is None:
            gr.Markdown("<i>Tag Generator model not loaded on this deployment.</i>")
            compl_seed = compl_generated = compl_suggest = None
            compl_blacklist = compl_blacklist_on = compl_ignored_status_inner = None
            compl_flood_thr = compl_flood_hops = None
            compl_temp = compl_topk = compl_topp = compl_thr = None
            compl_variant = compl_preset = compl_preset_desc = compl_gen_status = None
            use_seed_btn = complete_btn = None
            gen_state = {"gen": None}
        else:
            def _presets_for(gen):
                return getattr(gen, "presets", None) or FALLBACK_PRESETS

            def _preset_desc(gen, name):
                return _presets_for(gen).get(name, {}).get("description", "")

            def _preset_slider_values(gen, name):
                p = _presets_for(gen).get(name, {})
                return (float(p.get("temperature", 0.9)),
                        float(p.get("top_k") or 0),
                        1.0 if p.get("top_p") is None else float(p.get("top_p")))

            def _default_preset_for(gen):
                presets = _presets_for(gen)
                d = getattr(gen, "default_preset", None)
                return d if d in presets else next(iter(presets), None)

            gen_state = {"gen": generator}
            _presets = _presets_for(generator)
            _def_preset = _default_preset_for(generator)
            _def_temp, _def_topk, _def_topp = _preset_slider_values(generator, _def_preset)
            _variant_choices = list(generator_variants or [])
            _cur_variant = (generator_variant or getattr(generator, "variant", None)
                            or (_variant_choices[0] if _variant_choices else None))
            if _cur_variant and _cur_variant not in _variant_choices:
                _variant_choices = [_cur_variant] + _variant_choices
            gr.Markdown(
                "**What is this?** A tiny 15M-parameter GPT trained on Danbooru tag *sets* "
                "(11,424 tags, order-free). Give it seed tags and it autoregressively "
                "completes the set until it decides the set is finished. It **never sees your "
                "image** — the tagger above is not involved — so completion depends only on "
                "the seeds.\n\n"
                "**What can you do with it?** Fill in tags an artist/image likely has but the "
                "tagger missed, brainstorm alternate tags for a prompt, or explore several "
                "completions of the same seed (re-run with sampling presets below — each run "
                "can differ).\n\n"
                "**Presets** ship with the model (`meta.json`) and come from a val-set sweep "
                "(F1 vs hidden tags + sample diversity). Temperature mainly buys *length*; "
                "removing Top-K buys *wildness*. Tweak the sliders after picking a preset to "
                "customize."
            )
            with gr.Row():
                compl_variant = gr.Dropdown(
                    label="Generator model",
                    choices=_variant_choices,
                    value=_cur_variant,
                    interactive=bool(get_generator_fn),
                    scale=1,
                )
                compl_preset = gr.Dropdown(
                    label="Sampling preset",
                    choices=[(p.get("label", k), k) for k, p in _presets.items()],
                    value=_def_preset,
                    scale=1,
                )
            compl_gen_status = gr.Markdown("")
            compl_preset_desc = gr.Markdown(f"<i>{_preset_desc(generator, _def_preset)}</i>")
            compl_seed = gr.Textbox(
                label="Seed tags", lines=2,
                placeholder="1girl, blonde_hair, school_uniform, …",
            )
            with gr.Row():
                use_seed_btn = gr.Button("⇱ Use analyzed tags as seed", scale=1)
                complete_btn = gr.Button("✨ Complete tags", variant="primary", scale=1)
            with gr.Row():
                compl_temp = gr.Slider(label="Temperature", value=_def_temp, minimum=0.0, maximum=2.0, step=0.05)
                compl_topk = gr.Number(label="Top-K (0 = off)", value=_def_topk, minimum=0, step=1)
                compl_topp = gr.Slider(label="Top-P (1 = off)", value=_def_topp, minimum=0.0, maximum=1.0, step=0.05)
                compl_thr = gr.Number(label="Max new tags", value=40, minimum=0, step=1)
            with gr.Accordion("🙈 Ignored tags (blacklist)", open=False):
                gr.Markdown(
                    "The 🙈 Ignored tags box hides tags you never want generated "
                    "(quality junk, censored, guro…) — they're masked during "
                    "sampling, stripped from seeds, and each generation reports "
                    "what it suppressed.")
                compl_blacklist_on = gr.Checkbox(
                    label="Enable blacklist", value=True)
                compl_blacklist = gr.Textbox(
                    label="Ignored tags (comma-separated)",
                    lines=2,
                    value=DEFAULT_BLACKLIST_TEXT,
                    info="Comma-separated seed tags, expanded via embedding floodfill "
                         "(BFS over cosine neighbours, sliders below). Masked during "
                         "generation and stripped from seeds. Empty = off.",
                )
                with gr.Row():
                    compl_flood_thr = gr.Slider(
                        label="Cosine threshold", minimum=0.40, maximum=0.80,
                        step=0.01, value=0.70, scale=1)
                    compl_flood_hops = gr.Number(
                        label="Hops", minimum=1, maximum=3, step=1, value=2, scale=1)
                compl_ignored_status_inner = gr.Markdown("")
            with gr.Column(elem_id="compl-wrap"):
                compl_generated = gr.Textbox(label="Completed set", lines=3, elem_id="compl-text")
                copy_compl_btn = gr.Button("📋 Copy", elem_id="copy-compl-btn")
            compl_suggest = gr.HTML(label="Top suggestions")

        def refresh_results(
            _top_k, _min_score, _sort_by, _use_underscore, _categories,
        ):
            if state["all_logits"] is None or state["tag_metadata"] is None:
                return "<i>No results yet.</i>", ""

            meta = state["tag_metadata"]
            all_tags = list(meta.keys())
            if _categories:
                all_tags = [
                    t for t in all_tags
                    if meta[t]["category_name"] in _categories
                ]

            items = [(t, meta[t]["score"]) for t in all_tags]
            if _sort_by == "name":
                items.sort(key=lambda x: format_tag(x[0], _use_underscore))
            else:
                items.sort(key=lambda x: x[1], reverse=True)

            items = [(t, s) for t, s in items if s >= _min_score]
            if _top_k is not None and _top_k > 0:
                items = items[:_top_k]

            if not items:
                return "<i>No tags pass the filters.</i>", ""

            rows = []
            for tag, score in items:
                m = meta[tag]
                link = (
                    f'<a href="https://danbooru.donmai.us/posts?tags={tag}"'
                    f' target="_blank">{tag}</a>'
                )
                display = format_tag(tag, _use_underscore)
                rows.append(
                    f"<tr>"
                    f"<td>{link}</td>"
                    f"<td>{display}</td>"
                    f"<td style='text-align:right'>{score:.4f}</td>"
                    f"<td><code>{m['category_name']}</code></td>"
                    f"</tr>"
                )
            table = (
                '<table style="width:100%">'
                '<thead><tr>'
                '<th>Link</th><th>Tag</th>'
                '<th style="text-align:right">Score</th>'
                '<th>Category</th>'
                '</tr></thead>'
                '<tbody>' + "".join(rows) + '</tbody></table>'
            )

            csv = ", ".join(format_tag(t, _use_underscore) for t, _ in items)
            return table, csv

        # ── callbacks ──────────────────────────────────────────────────────

        def on_analyze(image, url):
            if image is None and not url:
                return *refresh_results(
                    top_k.value, min_score.value,
                    sort_by.value, use_underscore.value,
                    categories.value,
                ), "⚠️ No image loaded."

            pil = image
            if pil is None and url:
                import requests as std_requests
                try:
                    resp = std_requests.get(url, timeout=30)
                    resp.raise_for_status()
                    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
                    tmp.write(resp.content)
                    tmp.close()
                    pil = Image.open(tmp.name).convert("RGB")
                except Exception as exc:
                    return "<i>Error loading URL.</i>", "", f"❌ {exc}"

            state["current_image"] = pil
            fn = state["predict_fn"]
            if fn is None:
                return "<i>No model loaded.</i>", "", "❌ No model loaded."

            t0 = time.time()
            all_logits = fn(pil)
            state["all_logits"] = all_logits
            state["tag_metadata"] = enrich_tags(all_logits, state["cat_map"])

            table, csv = refresh_results(
                top_k.value, min_score.value,
                sort_by.value, use_underscore.value,
                categories.value,
            )
            elapsed = time.time() - t0
            n = len(state["tag_metadata"])
            return table, csv, f"✅ {n} tags · {elapsed:.2f}s"

        analyze_btn.click(
            fn=on_analyze,
            inputs=[image_input, url_input],
            outputs=[tag_table, tag_string, status],
        )

        url_input.submit(
            fn=on_analyze,
            inputs=[image_input, url_input],
            outputs=[tag_table, tag_string, status],
        )

        def on_clear():
            state["all_logits"] = None
            state["tag_metadata"] = None
            state["current_image"] = None
            return None, "", "<i>No results yet.</i>", "", "Cleared.", "", ""

        clear_btn.click(
            fn=on_clear,
            inputs=[],
            outputs=[image_input, url_input, tag_table, tag_string, status, tag_query, tag_query_output],
        )

        # param changes → refresh
        for widget in [top_k, min_score, sort_by, use_underscore, categories]:
            widget.change(
                fn=refresh_results,
                inputs=[top_k, min_score, sort_by, use_underscore, categories],
                outputs=[tag_table, tag_string],
            )

        # tag score query (dynamic search)
        def query_tag_score(query):
            meta = state.get("tag_metadata")
            if not meta or not query:
                return ""
            query_l = query.lower()
            matches = sorted(
                [(t, meta[t]["score"]) for t in meta if query_l in t.lower()],
                key=lambda x: x[1], reverse=True,
            )[:20]
            if not matches:
                return "<i>No matching tags.</i>"
            rows = "".join(
                f"<tr><td>{t}</td><td>{s:.4f}</td>"
                f"<td><code>{meta[t]['category_name']}</code></td></tr>"
                for t, s in matches
            )
            return (f"<table style='width:100%'>"
                    f"<tr><th>Tag</th><th>Score</th><th>Category</th></tr>"
                    f"{rows}</table>")

        tag_query.change(
            fn=query_tag_score,
            inputs=[tag_query],
            outputs=[tag_query_output],
        )

        # ── generator callbacks ──
        if generator is not None:
            def _parse_seed(text):
                if not text:
                    return []
                parts = text.split(',') if ',' in text else text.split()
                return [p.strip().lower().replace(' ', '_') for p in parts if p.strip()]

            def on_use_seed(_min_score, _top_k):
                meta = state.get('tag_metadata')
                if not meta:
                    return ''
                items = sorted(meta.items(), key=lambda kv: kv[1]['score'], reverse=True)
                items = [(t, m) for t, m in items if m['score'] >= _min_score]
                if _top_k and _top_k > 0:
                    items = items[:int(_top_k)]
                return ', '.join(t for t, _ in items)

            use_seed_btn.click(
                fn=on_use_seed, inputs=[min_score, top_k], outputs=[compl_seed])

            def on_preset_change(name):
                gen = gen_state.get("gen")
                if gen is None or not name:
                    return 0.9, 20, 1.0, ""
                t, k, p = _preset_slider_values(gen, name)
                return t, k, p, _preset_desc(gen, name)

            compl_preset.change(
                fn=on_preset_change, inputs=[compl_preset],
                outputs=[compl_temp, compl_topk, compl_topp, compl_preset_desc])

            def on_variant_change(variant, preset_name, temp, topk, topp):
                gen = gen_state.get("gen")
                if not variant or get_generator_fn is None:
                    return (gr.Dropdown(value=preset_name), temp, topk, topp,
                            _preset_desc(gen, preset_name) if gen else "", "")
                try:
                    new_gen = get_generator_fn(variant)
                except Exception as exc:
                    return (gr.Dropdown(value=preset_name), temp, topk, topp,
                            _preset_desc(gen, preset_name) if gen else "",
                            f"⚠️ Failed to load {variant}: {exc}")
                gen_state["gen"] = new_gen
                presets = _presets_for(new_gen)
                dname = _default_preset_for(new_gen)
                t, k, p = _preset_slider_values(new_gen, dname)
                choices = [(pr.get("label", kk), kk) for kk, pr in presets.items()]
                return (gr.Dropdown(choices=choices, value=dname), t, k, p,
                        _preset_desc(new_gen, dname),
                        f"✅ Loaded generator **{variant}**")

            compl_variant.change(
                fn=on_variant_change,
                inputs=[compl_variant, compl_preset, compl_temp, compl_topk, compl_topp],
                outputs=[compl_preset, compl_temp, compl_topk, compl_topp,
                         compl_preset_desc, compl_gen_status])

            def _ignored_report(gen_obj, blocked, flood_added=None, flood_label=None):
                stats = getattr(gen_obj, "last_blocked_stats", {}) or {}
                if not blocked:
                    return "🙈 Blacklist: off (no active tags)."
                parts = [f"{len(blocked)} tags blocked"]
                if flood_label:
                    parts.append(flood_label)
                if flood_added:
                    shown = ", ".join(sorted(flood_added)[:12])
                    extra = f" +{len(flood_added) - 12} more" if len(flood_added) > 12 else ""
                    parts.append(f"floodfill added: {shown}{extra}")
                if stats.get("seed_removed"):
                    parts.append("removed from seed: " + ", ".join(stats["seed_removed"]))
                per_tag = stats.get("per_tag", {})
                if per_tag:
                    top = sorted(per_tag.items(), key=lambda kv: -kv[1])[:8]
                    parts.append("suppressed: " + ", ".join(f"{t} ({v:.2f})" for t, v in top))
                else:
                    parts.append("none nearly picked")
                return "🙈 Ignored — " + "; ".join(parts) + "."

            def on_complete(seed_text, blacklist_on, blacklist_text, flood_thr, flood_hops, temp, topk, topp, max_new):
                # Pure seed -> completion. The image/tagger never influences
                # generation (no reranking, no conditioning).
                gen_obj = gen_state.get("gen")
                seed = _parse_seed(seed_text)
                if not seed or gen_obj is None:
                    return '', '<i>No seed tags.</i>', ""
                terms = _parse_seed(blacklist_text) if blacklist_on else []
                blocked_exact = {t for t in terms if t in gen_obj.vocab}
                if blacklist_on:
                    blocked, finfo = gen_obj.floodfill_expand(
                        terms, threshold=float(flood_thr or 0.70), hops=int(flood_hops or 2))
                else:
                    blocked, finfo = set(), {"available": False}
                flood_added, flood_label = set(), None
                if blacklist_on and finfo.get("available"):
                    flood_added = blocked - blocked_exact
                    thr_v, hops_v = float(flood_thr or 0.70), int(flood_hops or 2)
                    flood_label = (f"floodfill @{thr_v:.2f}×{hops_v} "
                                   f"from {', '.join(finfo.get('seeds', [])) or '—'}")
                elif blacklist_on:
                    blocked = blocked_exact
                    flood_label = "floodfill unavailable (embeddings not loaded) — exact tags only"
                gen = gen_obj.generate(
                    seed, temperature=float(temp),
                    top_k=int(topk) if topk else None,
                    top_p=None if topp >= 1.0 else float(topp),
                    max_new=int(max_new) if max_new else 40,
                    blocked_tags=blocked)
                eff_seed = [t for t in seed if t not in blocked]
                rows = []
                for tag, score in gen_obj.next_topk(eff_seed, 20, blocked_tags=blocked):
                    link = (f'<a href="https://danbooru.donmai.us/posts?tags={tag}"'
                            f' target="_blank">{tag}</a>')
                    rows.append(f'<tr><td>{link}</td>'
                                f'<td style="text-align:right">{score:.4f}</td>'
                                f"<td><code>{get_category_name(state['cat_map'], tag)}</code></td></tr>")
                html = ('<table style="width:100%"><thead><tr><th>Tag</th>'
                        '<th style="text-align:right">Score</th><th>Category</th></tr></thead>'
                        f'<tbody>{"".join(rows)}</tbody></table>')
                _msg = _ignored_report(gen_obj, blocked, flood_added, flood_label)
                return (', '.join(eff_seed + gen), html, _msg)

            complete_btn.click(
                fn=on_complete,
                inputs=[compl_seed, compl_blacklist_on, compl_blacklist, compl_flood_thr,
                        compl_flood_hops, compl_temp, compl_topk, compl_topp, compl_thr],
                outputs=[compl_generated, compl_suggest, compl_ignored_status_inner],
            )
            copy_compl_btn.click(
                fn=lambda: None, inputs=[], outputs=[],
                js="""() => { const tb = document.querySelector('#compl-text textarea'); if (tb) { navigator.clipboard.writeText(tb.value); } }""")

        # copy button JS
        copy_btn.click(
            fn=lambda: None,
            inputs=[],
            outputs=[],
            js="""() => {
                const tb = document.querySelector('#csv-text textarea');
                if (tb) { navigator.clipboard.writeText(tb.value); }
            }"""
        )

        # HF ZeroGPU requires @spaces.GPU somewhere in code (harmless stub)
        gpu_hidden_state = gr.State(value=None)

        @spaces.GPU
        def _gpu_dummy(*_args):
            return None

        gpu_hidden_state.change(
            fn=_gpu_dummy, inputs=[gpu_hidden_state], outputs=[gpu_hidden_state]
        )

        # ── model switcher ────────────────────────────────────────────────

        if model_dropdown is not None and get_model_predict_fn is not None:

            def on_model_change(variant):
                if not variant:
                    return "⚠️ No model selected"
                try:
                    fn, cat = get_model_predict_fn(variant)
                    state["predict_fn"] = fn
                    state["cat_map"] = cat
                    state["all_logits"] = None
                    state["tag_metadata"] = None
                    return f"✅ Switched to {variant}"
                except Exception as exc:
                    return f"❌ Failed to load model: {exc}"

            model_dropdown.change(
                fn=on_model_change,
                inputs=[model_dropdown],
                outputs=[model_status],
            )

    app._dtq_theme = gr.themes.Soft()
    app._dtq_css = css
    return app


def _launch_compat(app, **kwargs):
    """app.launch(**kwargs) dropping kwargs the installed Gradio rejects.

    Gradio 5 launch() has no theme/css params; Gradio 6 requires them there.
    Filter by signature so both versions start cleanly.
    """
    try:
        params = inspect.signature(app.launch).parameters
    except (TypeError, ValueError):
        params = {}
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    return app.launch(**kwargs)


def launch(
    predict_fn,
    cat_map: dict[str, int],
    share: bool = False,
    model_choices: list[str] | None = None,
    get_model_predict_fn=None,
    hf_repo: str | None = None,
    generator=None,
    **kwargs,
):
    """Launch Gradio UI with a predict function and category map."""
    app = build_app(
        predict_fn,
        cat_map,
        model_choices=model_choices,
        get_model_predict_fn=get_model_predict_fn,
        hf_repo=hf_repo,
        generator=generator,
    )
    kwargs.setdefault("theme", getattr(app, "_dtq_theme", None))
    kwargs.setdefault("css", getattr(app, "_dtq_css", None))
    _launch_compat(app, share=share, **kwargs)