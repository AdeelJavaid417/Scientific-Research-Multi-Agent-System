"""
Research Chatbot — Frontend v7
Single chatbot. Toggle "Scientific Research Mode" for full CRAG + academic search + Markdown report.
"""
import json, requests
import streamlit as st
from datetime import datetime

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Research Chatbot", page_icon="🔬",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.user-msg {
    background:linear-gradient(135deg,#0061f2,#0099ff); color:#fff;
    border-radius:18px 18px 4px 18px; padding:13px 18px;
    margin:8px 0 8px 20%; word-wrap:break-word;
}
.bot-msg {
    background:#f1f3f5; color:#1a1a2e;
    border-radius:18px 18px 18px 4px; padding:13px 18px;
    margin:8px 20% 8px 0; border-left:4px solid #0061f2; word-wrap:break-word;
}
.bot-msg-web {
    background:#f0fdf4; color:#1a1a2e;
    border-radius:18px 18px 18px 4px; padding:13px 18px;
    margin:8px 20% 8px 0; border-left:4px solid #059669; word-wrap:break-word;
}
.bot-msg-research {
    background:#faf5ff; color:#1a1a2e;
    border-radius:18px 18px 18px 4px; padding:13px 18px;
    margin:8px 20% 8px 0; border-left:4px solid #7c3aed; word-wrap:break-word;
}
.hitl-box {
    background:#fffbeb; border:1px solid #f59e0b;
    border-radius:12px; padding:14px 18px; margin:8px 20% 8px 0;
    border-left:4px solid #f59e0b;
}
.invalid-box {
    background:#fef2f2; border-radius:12px; padding:12px 18px;
    margin:8px 20% 8px 0; border-left:4px solid #ef4444; color:#7f1d1d;
}
.research-mode-banner {
    background:linear-gradient(135deg,#7c3aed,#a855f7); color:#fff;
    border-radius:10px; padding:10px 16px; margin-bottom:10px;
    font-weight:600; font-size:.92em;
}
.step-row    { display:flex;align-items:center;gap:10px;padding:4px 0;font-size:.88em; }
.step-done   { color:#059669; }
.step-active { color:#0061f2;font-weight:700; }
.step-skip   { color:#9ca3af;text-decoration:line-through; }
.step-wait   { color:#9ca3af; }
.verdict-pill { display:inline-block;padding:3px 10px;border-radius:99px;
                font-size:.76em;font-weight:700; }
.vp-CORRECT   { background:#d1fae5;color:#065f46; }
.vp-INCORRECT { background:#fee2e2;color:#991b1b; }
.vp-AMBIGUOUS { background:#fef3c7;color:#92400e; }
.doc-row { background:#f0f7ff;border-radius:6px;padding:7px 11px;
           margin:3px 0;font-size:.83em;border-left:3px solid #0061f2; }
.sess-hdr { background:#e0f2fe;border-radius:8px;padding:9px 14px;
            margin-bottom:6px;border-left:4px solid #0061f2;font-size:.9em; }
</style>
""", unsafe_allow_html=True)


# ── helpers ───────────────────────────────────────────────────────────────────
def api_get(path, timeout=6):
    try:
        r = requests.get(f"{API_URL}{path}", timeout=timeout)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None

def check_api():
    try: return requests.get(f"{API_URL}/health", timeout=4).status_code == 200
    except Exception: return False

def init_state():
    for k,v in {
        "messages":[], "session_id":None, "session_title":None,
        "pending_hitl":None, "input_key":0, "docs_refresh":0,
        "research_mode":False,
    }.items():
        if k not in st.session_state:
            st.session_state[k] = v

def new_session():
    try:
        r = requests.post(f"{API_URL}/sessions/new", params={"title":"New Session"}, timeout=6)
        if r.status_code == 200:
            d = r.json()
            st.session_state.messages      = []
            st.session_state.session_id    = d["session_id"]
            st.session_state.session_title = "New Session"
            st.session_state.pending_hitl  = None
            st.session_state.input_key    += 1
            return
    except Exception: pass
    st.session_state.messages=[];st.session_state.session_id=None
    st.session_state.session_title=None;st.session_state.pending_hitl=None
    st.session_state.input_key+=1


# ── step renderer ─────────────────────────────────────────────────────────────
NORMAL_STEPS = [("thinking","🧠 Understanding question"),
                ("retrieve","🔍 Searching knowledge base"),
                ("generate","📝 Generating answer")]

RESEARCH_STEPS_DISPLAY = [
    ("vector_search","🔍 Searching uploaded papers"),
    ("evaluate",     "📊 CRAG evaluation"),
    ("paper_search", "📚 Semantic Scholar & arXiv"),
    ("web_search",   "🌐 Web supplement"),
    ("refine",       "✂️  Refining knowledge"),
    ("generate",     "📝 Generating report"),
]

def steps_html(step_list, done, active, skipped=None):
    skipped = skipped or set()
    html = ""
    for sid, label in step_list:
        if sid in skipped:
            html += f'<div class="step-row step-skip">⊘ {label}</div>'
        elif sid in done:
            html += f'<div class="step-row step-done">✅ {label}</div>'
        elif sid == active:
            html += f'<div class="step-row step-active">⏳ {label} …</div>'
        else:
            html += f'<div class="step-row step-wait">○ {label}</div>'
    return html


# ── PDF uploader widget ───────────────────────────────────────────────────────
def render_pdf_uploader():
    pdf = st.file_uploader("Upload a PDF", type=["pdf"],
                           key=f"pdf_{st.session_state.docs_refresh}",
                           help="Chunked, filtered, indexed into Qdrant")
    if pdf and st.button("📥 Index to Qdrant", use_container_width=True, type="primary"):
        prog   = st.progress(0, text="Starting…")
        status = st.empty()
        try:
            with requests.post(
                f"{API_URL}/upload-pdf/stream",
                files={"file":(pdf.name, pdf.getvalue(),"application/pdf")},
                stream=True, timeout=300
            ) as resp:
                for raw in resp.iter_lines():
                    if not raw: continue
                    line = raw.decode() if isinstance(raw,bytes) else raw
                    if not line.startswith("data: "): continue
                    try: ev = json.loads(line[6:])
                    except Exception: continue
                    if ev["type"]=="progress":
                        prog.progress(ev["percent"]/100, text=ev["message"])
                    elif ev["type"]=="complete":
                        prog.progress(1.0,text="✅ Done!")
                        note = ev.get("message","")
                        if note: status.info(f"ℹ️ {note}")
                        else:
                            status.success(
                                f"✅ **{ev['filename']}**  \n"
                                f"{ev['chunks_indexed']} quality chunks  |  "
                                f"{ev['chunks_skipped']} junk filtered"
                            )
                        st.session_state.docs_refresh += 1
                        st.rerun()
                    elif ev["type"]=="error":
                        prog.empty(); status.error(f"❌ {ev['message']}")
        except Exception as e:
            prog.empty(); status.error(f"❌ {e}")


# ── sidebar ───────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.header("⚙️ Status")
        api_ok = check_api()
        if api_ok:
            st.success("🟢 API Online")
            stats = api_get("/qdrant-stats")
            if stats: st.metric("📚 Indexed Vectors", stats.get("vectors_count",0))
        else:
            st.error("🔴 API Offline")
            st.code("uvicorn backend.api.main:app --reload")

        st.divider()
        st.header("📤 Upload PDF")
        if api_ok: render_pdf_uploader()
        else: st.warning("Start API to upload")

        st.divider()
        st.header("📄 Your Documents")
        if api_ok:
            docs = api_get(f"/documents?limit=20&_={st.session_state.docs_refresh}")
            if docs:
                for d in docs:
                    did   = d.get("id","")
                    fname = (d.get("filename") or "?")[:26]
                    chunks= d.get("chunks_count",0)
                    c1,c2 = st.columns([4,1])
                    with c1:
                        st.markdown(
                            f'<div class="doc-row">📄 <b>{fname}</b><br>'
                            f'<small style="color:#64748b">{chunks} chunks</small></div>',
                            unsafe_allow_html=True)
                    with c2:
                        if st.button("🗑️",key=f"del_{did}",help="Delete + remove embeddings"):
                            with st.spinner("Delete…"):
                                try:
                                    r = requests.delete(f"{API_URL}/documents/{did}",timeout=15)
                                    if r.status_code==200:
                                        st.session_state.docs_refresh+=1; st.rerun()
                                    else: st.error(r.text)
                                except Exception as e: st.error(str(e))
            else:
                st.info("No documents yet")

        st.divider()
        st.header("💬 Sessions")
        if api_ok:
            if st.button("➕ New Session", use_container_width=True, type="primary"):
                new_session(); st.rerun()
            sessions = api_get("/sessions?limit=15")
            if sessions:
                active = [s for s in sessions if s.get("status")!="deleted"]
                if active:
                    st.caption("Click to resume:")
                    for s in active:
                        sid   = s.get("id","")
                        title = (s.get("query") or "Untitled")[:30]
                        count = s.get("message_count",0)
                        cur   = sid==st.session_state.session_id
                        if st.button(f"{'▶ ' if cur else ''}{title}… ({count})",
                                     key=f"sess_{sid}",use_container_width=True):
                            full = api_get(f"/sessions/{sid}",timeout=8)
                            if full:
                                st.session_state.messages      = full.get("chat_history",[])
                                st.session_state.session_id    = sid
                                st.session_state.session_title = full.get("title") or title
                                st.session_state.pending_hitl  = None
                                st.session_state.input_key    += 1
                                st.rerun()
                else: st.info("No sessions yet")

        st.divider()
        st.header("🧠 Memory")
        st.caption("Auto-extracted from conversations")
        if api_ok:
            records = api_get("/memory/records?limit=10")
            if records:
                type_icons={"research_topic":"🔬","key_fact":"📌",
                            "document_info":"📄","style":"🎨","qa":"💬","insight":"💡"}
                by_type={}
                for r in records:
                    by_type.setdefault(r.get("type","qa"),[]).append(r)
                for mtype,items in by_type.items():
                    icon=type_icons.get(mtype,"•")
                    with st.expander(f"{icon} {mtype.replace('_',' ').title()} ({len(items)})"):
                        for r in items:
                            c=(r.get("content") or "")[:90]
                            st.caption(f"{'☁️' if r.get('synced')=='yes' else '💾'} {c}…")
            else: st.info("No memories yet")

        return api_ok


# ── display one message ───────────────────────────────────────────────────────
def display_msg(msg: dict):
    role  = msg.get("role","")
    text  = msg.get("content","")
    mtype = msg.get("msg_type","normal")

    if role == "user":
        st.markdown(f'<div class="user-msg">{text}</div>', unsafe_allow_html=True)
        return

    if mtype == "invalid":
        st.markdown(f'<div class="invalid-box">{text}</div>', unsafe_allow_html=True)
    elif mtype == "hitl":
        st.markdown(
            f'<div class="hitl-box">🔍 {text}<br><br>'
            f'<b>Would you like me to search the internet for this?</b></div>',
            unsafe_allow_html=True)
    elif mtype == "research":
        verdict = msg.get("verdict","")
        v_html  = ""
        if verdict:
            v_html = f' <span class="verdict-pill vp-{verdict}">CRAG: {verdict}</span>'
        st.markdown(
            f'<div class="bot-msg-research">🔬 Research Report{v_html}</div>',
            unsafe_allow_html=True)
        # Render markdown content in an expander with download
        report  = msg.get("report","")
        topic   = msg.get("topic","research")
        sources = msg.get("sources",[])
        if report:
            with st.expander("📄 View Full Report", expanded=True):
                st.markdown(report)
            # Download button
            ts   = datetime.now().strftime("%Y%m%d_%H%M")
            safe = topic[:40].replace(" ","_").replace("/","-")
            st.download_button(
                label="⬇️ Download Report (.md)",
                data=report,
                file_name=f"research_{safe}_{ts}.md",
                mime="text/markdown",
                key=f"dl_{hash(report)}"
            )
        if sources:
            with st.expander(f"📚 {len(sources)} sources"):
                for s in sources:
                    t   = s.get("title","Unknown")
                    url = s.get("url","")
                    src = s.get("source","")
                    yr  = f" ({s.get('year','')})" if s.get("year") else ""
                    badge = {"semantic_scholar":"📖","arxiv":"📋","web":"🌐","pdf":"📄"}.get(src,"•")
                    if url: st.markdown(f"{badge} [{t}]({url}){yr}")
                    else:   st.caption(f"{badge} {t}{yr}")
    elif mtype == "web_answer":
        st.markdown(f'<div class="bot-msg-web">🌐 {text}</div>', unsafe_allow_html=True)
        sources = msg.get("sources",[])
        if sources:
            with st.expander(f"🌐 {len(sources)} web source(s)"):
                for s in sources:
                    t=s.get("title","Web"); url=s.get("url","")
                    if url: st.markdown(f"• [{t}]({url})")
                    else:   st.caption(f"• {t}")
    else:
        st.markdown(f'<div class="bot-msg">{text}</div>', unsafe_allow_html=True)
        sources = msg.get("sources",[])
        if sources:
            with st.expander(f"📚 {len(sources)} source(s)"):
                for s in sources:
                    t=s.get("title","?"); url=s.get("url","")
                    score=s.get("score",""); src=s.get("source","pdf")
                    badge="🌐" if src=="web" else "📄"
                    line = f"• {t}" + (f" (score:{score})" if score else "")
                    if url: st.markdown(f"{badge} [{t}]({url})")
                    else:   st.markdown(f"{badge} {line}")


# ── stream normal chat ────────────────────────────────────────────────────────
def stream_normal(query: str, web_approved: bool = False):
    prog_ph = st.empty()
    done_s  = set(); active_s = "thinking"
    answer=""; sources=[]; status="answered"
    session_id=st.session_state.session_id; session_title=st.session_state.session_title
    error_msg=None; hitl=False

    prog_ph.markdown(steps_html(NORMAL_STEPS, done_s, active_s), unsafe_allow_html=True)

    try:
        with requests.post(
            f"{API_URL}/chat/stream",
            json={"query":query,"session_id":st.session_state.session_id,
                  "web_search_approved":web_approved},
            stream=True, timeout=180
        ) as resp:
            if resp.status_code != 200: error_msg=resp.text
            else:
                for raw in resp.iter_lines():
                    if not raw: continue
                    line=raw.decode() if isinstance(raw,bytes) else raw
                    if not line.startswith("data: "): continue
                    try: ev=json.loads(line[6:])
                    except Exception: continue
                    t=ev.get("type")
                    if   t=="step_start": active_s=ev.get("step",active_s)
                    elif t=="step_done":  done_s.add(ev.get("step","")); active_s=""
                    elif t=="answer":     answer=ev.get("content","")
                    elif t=="hitl_web":   hitl=True; status="hitl_web"
                    elif t=="sources":    sources=ev.get("sources",[])
                    elif t=="session":
                        session_id=ev.get("session_id",session_id)
                        session_title=ev.get("session_title",session_title) or session_title
                    elif t=="error":      error_msg=ev.get("message",""); break
                    elif t=="done":       done_s={s[0] for s in NORMAL_STEPS}; active_s=""; break
                    prog_ph.markdown(steps_html(NORMAL_STEPS,done_s,active_s),unsafe_allow_html=True)
    except requests.exceptions.ConnectionError: error_msg="Cannot connect to API."
    except Exception as e: error_msg=str(e)
    prog_ph.empty()

    if error_msg:
        st.session_state.messages.append(
            {"role":"assistant","content":f"❌ {error_msg}","msg_type":"invalid","sources":[]})
    elif status=="hitl_web":
        st.session_state.messages.append(
            {"role":"assistant","content":answer,"msg_type":"hitl","sources":[]})
        st.session_state.pending_hitl = query
    elif web_approved:
        st.session_state.messages.append(
            {"role":"assistant","content":answer,"msg_type":"web_answer","sources":sources})
        st.session_state.pending_hitl = None
    else:
        is_invalid = answer.startswith("⚠️")
        st.session_state.messages.append(
            {"role":"assistant","content":answer,
             "msg_type":"invalid" if is_invalid else "normal","sources":sources})
        st.session_state.pending_hitl = None

    if session_id:
        st.session_state.session_id    = session_id
        st.session_state.session_title = session_title or query[:50]


# ── stream research pipeline ──────────────────────────────────────────────────
def stream_research(topic: str):
    prog_ph    = st.empty()
    verdict_ph = st.empty()
    done_s     = set(); active_s = "vector_search"; skipped = set()
    report=""; sources=[]; verdict=""
    session_id=st.session_state.session_id; session_title=st.session_state.session_title
    error_msg=None

    prog_ph.markdown(steps_html(RESEARCH_STEPS_DISPLAY,done_s,active_s,skipped),unsafe_allow_html=True)

    try:
        with requests.post(
            f"{API_URL}/research/stream",
            json={"topic":topic,"session_id":st.session_state.session_id},
            stream=True, timeout=300
        ) as resp:
            if resp.status_code != 200: error_msg=resp.text
            else:
                for raw in resp.iter_lines():
                    if not raw: continue
                    line=raw.decode() if isinstance(raw,bytes) else raw
                    if not line.startswith("data: "): continue
                    try: ev=json.loads(line[6:])
                    except Exception: continue
                    t=ev.get("type")
                    if   t=="step_start": active_s=ev.get("step",active_s)
                    elif t=="step_done":  done_s.add(ev.get("step","")); active_s=""
                    elif t=="step_skip":  skipped.add(ev.get("step",""))
                    elif t=="verdict":
                        verdict=ev.get("verdict","")
                        verdict_ph.markdown(
                            f'<span class="verdict-pill vp-{verdict}">CRAG: {verdict}</span> '
                            f'<small style="color:#6b7280">— {ev.get("reason","")}</small>',
                            unsafe_allow_html=True)
                    elif t=="result":
                        report=ev.get("content",""); sources=ev.get("sources",[])
                        session_id=ev.get("session_id",session_id)
                        session_title=ev.get("session_title",session_title)
                    elif t=="error": error_msg=ev.get("message",""); break
                    prog_ph.markdown(steps_html(RESEARCH_STEPS_DISPLAY,done_s,active_s,skipped),unsafe_allow_html=True)
    except Exception as e: error_msg=str(e)

    prog_ph.empty(); verdict_ph.empty()

    if error_msg:
        st.session_state.messages.append(
            {"role":"assistant","content":f"❌ Research error: {error_msg}","msg_type":"invalid","sources":[]})
    else:
        st.session_state.messages.append({
            "role":"assistant","content":f"Research complete: **{topic}**",
            "msg_type":"research","report":report,"sources":sources,
            "verdict":verdict,"topic":topic
        })

    if session_id:
        st.session_state.session_id    = session_id
        st.session_state.session_title = session_title or f"Research: {topic[:40]}"


# ── main chat UI ──────────────────────────────────────────────────────────────
def render_chat(api_ok):
    # Session header
    if st.session_state.session_id and st.session_state.session_title:
        st.markdown(
            f'<div class="sess-hdr">📌 <b>{st.session_state.session_title}</b>'
            f'  <small style="color:#64748b">· {st.session_state.session_id[:16]}…</small></div>',
            unsafe_allow_html=True)
    else:
        st.info("💡 No active session — send a message or click '➕ New Session' in the sidebar.")

    # ── Research Mode Toggle ──────────────────────────────────────────────────
    with st.container():
        tog_col, desc_col = st.columns([1, 3])
        with tog_col:
            research_mode = st.toggle(
                "🔬 Scientific Research",
                value=st.session_state.research_mode,
                key="research_toggle",
                help=(
                    "ON  → Full CRAG pipeline: Semantic Scholar + arXiv + web search + structured Markdown report with download\n"
                    "OFF → Answers from your uploaded PDFs; web search fallback via HITL if not found"
                )
            )
            st.session_state.research_mode = research_mode
        with desc_col:
            if research_mode:
                st.markdown(
                    '<div class="research-mode-banner">'
                    '🔬 Research Mode — CRAG · Semantic Scholar · arXiv · Downloadable Markdown Report'
                    '</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '<small style="color:#64748b">'
                    '💬 <b>Normal mode</b> — answers from your uploaded PDFs; '
                    'asks before searching the web'
                    '</small>',
                    unsafe_allow_html=True
                )
    st.markdown("---")

    if not api_ok:
        st.warning("⚠️ API offline. Run: `uvicorn backend.api.main:app --reload`")
        return

    # Render messages
    for msg in st.session_state.messages:
        display_msg(msg)

    # HITL buttons (normal mode only)
    if not research_mode and st.session_state.pending_hitl:
        st.markdown("---")
        st.markdown("**Would you like me to search the internet for this?**")
        c1,c2,_ = st.columns([1,1,4])
        with c1:
            if st.button("✅ Yes, search web", type="primary", use_container_width=True):
                pending = st.session_state.pending_hitl
                st.session_state.messages.append({"role":"user","content":"✅ Yes, search the web"})
                st.session_state.pending_hitl = None
                stream_normal(pending, web_approved=True)
                st.rerun()
        with c2:
            if st.button("❌ No", use_container_width=True):
                st.session_state.messages.append({"role":"user","content":"❌ No"})
                st.session_state.messages.append({
                    "role":"assistant","content":
                    "Okay! You can upload a PDF on this topic using the sidebar and I'll answer from it.",
                    "msg_type":"normal","sources":[]})
                st.session_state.pending_hitl = None
                st.rerun()
        return

    st.markdown("---")

    # Input
    placeholder = (
        "e.g. What is CRISPR? How does attention work? (Research Mode ON)"
        if research_mode else
        "e.g. What are the key findings of this paper?"
    )
    c1,c2 = st.columns([8,1])
    with c1:
        query = st.text_input("Ask anything", placeholder=placeholder,
                              label_visibility="collapsed",
                              key=f"input_{st.session_state.input_key}")
    with c2:
        label = "Research" if research_mode else "Send"
        send  = st.button(label, use_container_width=True, type="primary")

    if not (send and query and query.strip()):
        return

    query = query.strip()
    st.session_state.input_key += 1
    st.session_state.messages.append({"role":"user","content":query})

    if research_mode:
        stream_research(query)
    else:
        stream_normal(query, web_approved=False)

    st.rerun()


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    init_state()
    api_ok = render_sidebar()

    st.title("🔬 Research Chatbot")
    st.caption("Answers from your PDFs • HITL web search • Scientific Research Mode • Mem0 memory")

    render_chat(api_ok)

    st.markdown("---")
    st.caption("LangGraph • FastAPI • Streamlit • Qdrant • PostgreSQL • Mem0 • Groq • Tavily • Semantic Scholar • arXiv")


if __name__ == "__main__":
    main()
