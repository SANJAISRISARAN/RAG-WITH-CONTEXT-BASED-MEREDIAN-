"""Apply the new Meridian interface.  Usage:  python redesign.py app.py
Writes app_redesigned.py (your original is untouched) and the matching theme."""
import sys
from pathlib import Path

UI = r'''
# ==========================================================================
# interface redesign (these definitions replace the earlier ones)
# ==========================================================================
CSS = r"""
:root{--ink:#091540;--cobalt:#1B2CC1;--sky:#ABD2FA;--line:#E4E8F2;--muted:#5D6580}
.block-container{max-width:1160px;padding-top:3.2rem;padding-bottom:7rem}
#MainMenu,footer{visibility:hidden} header[data-testid="stHeader"]{background:transparent}
h4{font-size:1.05rem!important;font-weight:600!important}
.bar{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:.5rem}
.mer-title{font-size:1.25rem;font-weight:600;color:var(--ink)}
.meta,.side-note,.ev-panel-sub,.ev-section,.ev-foot,.step-text{color:var(--muted);font-size:.82rem}
.side-brand{font-weight:600;font-size:1.05rem}
.side-h{font-weight:600;font-size:.85rem;margin-top:1rem}
[data-testid="stButtonGroup"]{border-bottom:1px solid var(--line);width:100%}
[data-testid="stButtonGroup"] button{border:0;border-bottom:2px solid transparent;border-radius:0;background:transparent}
[data-testid="stBaseButton-segmented_controlActive"]{border-bottom-color:var(--cobalt)!important;background:transparent!important}
[class*="st-key-view_"],[data-testid="stChatMessage"],.ev{animation:fade .25s ease-out backwards}
[data-testid="stChatMessage"]{background:transparent;padding-left:0}
[data-testid="stChatMessage"] p,[data-testid="stChatMessage"] li{line-height:1.7;max-width:68ch}
.ev-panel-title,.step-title{font-weight:600;font-size:.92rem}
.ev{padding:.9rem 0;border-top:1px solid var(--line)}
.ev-head{display:flex;gap:.6rem;font-size:.86rem}
.ev-n,.ev.cited .ev-tag{color:var(--cobalt);font-weight:600}
.ev-src{flex:1;font-weight:600;overflow-wrap:anywhere}.ev-tag{font-size:.78rem}
.ev-bar{display:none}
.ev-text{font-size:.86rem;line-height:1.6;max-height:9rem;overflow-y:auto;margin:.4rem 0}
.ev-text mark{background:#E3F0FD;color:inherit}
.ev-foot{display:flex;gap:1rem}
.ev-empty{color:var(--muted);font-size:.85rem;border-top:1px solid var(--line);padding-top:.9rem}
.step{display:flex;gap:1rem;padding:.8rem 0;border-bottom:1px solid var(--line)}
.step-state{min-width:4.5rem;font-size:.8rem;color:var(--muted)}.step.done .step-state{color:var(--cobalt)}
.st-key-starters button{justify-content:flex-start}
@keyframes fade{from{opacity:0}}
@media(prefers-reduced-motion:reduce){*{animation:none!important}}
"""


def header(model, documents, passages):
    st.markdown(
        f'<div class="bar"><span class="mer-title">Meridian</span><span class="meta">'
        f'Documents: {documents}&emsp;Passages: {passages}&emsp;{html.escape(model or "Not connected")}</span></div>',
        unsafe_allow_html=True,
    )


_old_starters = render_starters
_old_views = {n: globals()[n] for n in ("view_library", "view_inspector", "view_session")}


def render_starters():
    with st.container(key="starters"):
        _old_starters()


def _animated(name):
    def run(*args):
        with st.container(key=name):
            _old_views[name](*args)
    return run


for _name in _old_views:
    globals()[_name] = _animated(_name)

# ---------------- new features: document scope, ask again, project save and restore
_base_sidebar, _base_turn, _base_ask = sidebar, run_turn, view_ask
_base_inspector, _base_session = view_inspector, view_session


def sidebar():
    ss = st.session_state
    if not ss.client and not ss.auto_tried and stored_key():
        ss.auto_tried = True
        connect(stored_key())
    with st.sidebar:
        if ss.client:
            st.selectbox("Model", ss.models, key="model")
        else:
            if not stored_key():
                st.text_input("Groq API key", type="password", key="key_input")
            st.button("Connect to Groq", type="primary", width="stretch",
                      on_click=lambda: connect(stored_key() or ss.get("key_input", "")))
            if ss.connect_error:
                st.error(ss.connect_error)
        process_uploads(st.file_uploader("Add documents", type=SUPPORTED_TYPES, accept_multiple_files=True,
                                         key=f"uploader_{ss.uploader_nonce}"))
        for kind, text in ss.ingest_log:
            {"ok": st.success, "error": st.error, "info": st.info}[kind](text)
        names = {d.doc_id: d.name for d in ss.docs}
        ss["scope"] = [i for i in ss.get("scope", []) if i in names]
        st.multiselect("Search only in", list(names), format_func=names.get, key="scope", placeholder="All documents")
        with st.expander("Search settings"):
            use = importlib.util.find_spec("sentence_transformers") is not None and st.checkbox(
                "Add semantic vectors", key="use_semantic")
            embedder = None
            if use:
                try:
                    embedder = load_embedder()
                except Exception as exc:
                    st.error(f"The embedding model could not be loaded ({exc.__class__.__name__}).")
            ss.index.set_embedder(embedder)
            options = [m for m in MODES if m != "semantic" or embedder is not None]
            if ss.get("mode") not in options:
                ss["mode"] = "hybrid"
            st.selectbox("Method", options, format_func=MODES.get, key="mode")
            st.slider("Passages to retrieve", 1, 10, 5, key="top_k")
            st.slider("Diversity", 0.0, 1.0, 0.2, 0.05, key="diversity")
            st.toggle("Rewrite follow-up questions", value=True, key="rewrite")
        with st.expander("Answer settings"):
            st.selectbox("Answer style", list(STYLES), index=1, key="style")
            st.slider("Temperature", 0.0, 1.0, 0.2, 0.05, key="temperature")
            st.slider("Maximum answer length (tokens)", 256, 4096, 1024, 128, key="max_tokens")
        with st.expander("Ingestion settings"):
            st.slider("Passage size (characters)", 300, 2000, 900, 50, key="chunk_size")
            st.slider("Overlap (characters)", 0, 400, 150, 25, key="overlap")
        st.button("Clear conversation", on_click=clear_conversation, width="stretch", disabled=not ss.messages)
        if ss.client:
            st.button("Disconnect", on_click=disconnect, type="tertiary")
    keys = ("mode", "diversity", "rewrite", "style", "temperature", "max_tokens")
    return {**{k: ss[k] for k in keys}, "k": ss["top_k"]}


def _scoped(fn, *args):
    ss = st.session_state
    if not ss.get("scope"):
        return fn(*args)
    full = ss.index
    part = HybridIndex()
    part.add([c for c in full.chunks if c.doc_id in ss["scope"]])
    part.set_embedder(full._embedder)
    ss.index = part
    try:
        return fn(*args)
    finally:
        ss.index = full


def run_turn(*args):
    return _scoped(_base_turn, *args)


def view_inspector(*args):
    return _scoped(_base_inspector, *args)


def ask_again():
    ss = st.session_state
    last = max(i for i, m in enumerate(ss.messages) if m["role"] == "user")
    ss.queued = ss.messages[last]["content"]
    ss.messages = ss.messages[:last]
    ss.selected = None


def view_ask(settings):
    _base_ask(settings)
    ss = st.session_state
    if ss.messages and ss.client and ss.index.chunks:
        st.button("Ask the last question again", on_click=ask_again,
                  help="Replaces the last answer, using the current settings and document selection.")


def project_json():
    ss = st.session_state
    docs = [{"name": d.name, "kind": d.kind, "segments": d.segments} for d in ss.docs]
    return json.dumps({"documents": docs, "messages": ss.messages}, default=str)


def open_project():
    ss = st.session_state
    try:
        data = json.loads(ss["project_file"].getvalue())
        docs = [make_document(d["name"], d["kind"], d["segments"]) for d in data["documents"]]
        messages = data["messages"]
        if not all("role" in m and "content" in m for m in messages):
            raise ValueError
    except Exception:
        ss.project_note = "That file is not a Meridian project. Nothing was changed."
        return
    remove_all()
    for doc in docs:
        ingest_document(doc)
    ss.messages, ss.selected, ss.probe, ss["scope"] = messages, None, None, []
    ss.project_note = f"Project opened with {len(docs)} documents."


def view_session():
    ss = st.session_state
    st.markdown("#### Project")
    st.caption("Save your documents and conversation to a file, then open it later to carry on.")
    st.download_button("Save project", project_json(), "meridian_project.json", "application/json",
                       disabled=not ss.docs and not ss.messages)
    st.file_uploader("Open a saved project (replaces what is here now)", type=["json"], key="project_file")
    st.button("Open project", on_click=open_project, disabled=ss.get("project_file") is None)
    if ss.get("project_note"):
        st.info(ss.pop("project_note"))
    _base_session()
'''

THEME = """[theme]
base = "light"
primaryColor = "#1B2CC1"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F4F6FB"
textColor = "#091540"

[theme.sidebar]
backgroundColor = "#F7F8FC"
secondaryBackgroundColor = "#FFFFFF"
textColor = "#091540"
primaryColor = "#1B2CC1"

[client]
toolbarMode = "minimal"

[server]
maxUploadSize = 50

[browser]
gatherUsageStats = false
"""

source = Path(sys.argv[1] if len(sys.argv) > 1 else "app.py")
code = source.read_text(encoding="utf-8").rstrip()
if not code.endswith("\nmain()"):
    sys.exit("Expected the file to end with main(). Nothing was changed.")
# view containers are keyed view_*, which the CSS animates on each switch
Path("app_redesigned.py").write_text(code[: -len("main()")] + UI + "\n\nmain()\n", encoding="utf-8")

config = Path(".streamlit/config.toml")
config.parent.mkdir(exist_ok=True)
backup = config.with_suffix(".toml.bak")
if config.exists() and not backup.exists():
    backup.write_bytes(config.read_bytes())
config.write_text(THEME, encoding="utf-8")
print("Done. Run: streamlit run app_redesigned.py")