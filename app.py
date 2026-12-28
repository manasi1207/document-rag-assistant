import streamlit as st
from rag import DEMO, Retriever, read_pdf, ask
st.set_page_config(page_title="Atlas | Document intelligence",page_icon="📚",layout="wide")
st.title("Atlas")
st.caption("Search documents, retrieve the evidence, and ask grounded questions.")
with st.sidebar:
    st.header("Document library")
    uploads=st.file_uploader("Upload text-based PDFs",type=["pdf"],accept_multiple_files=True)
    backend=st.radio("Retrieval engine",["semantic","tfidf"],format_func=lambda x:"Semantic embeddings (MiniLM)" if x=="semantic" else "TF-IDF (offline)")
    mode=st.radio("Answer mode",["extractive","llm"],format_func=lambda x:"Evidence quotes (offline)" if x=="extractive" else "Local / configured LLM")
    if mode=="llm": st.warning("Evidence is sent to the configured LLM endpoint. Use only documents you are authorized to process.")
    if st.button("Build index",type="primary"):
        try:
            passages=[p for f in uploads for p in read_pdf(f.getvalue(),f.name)] if uploads else DEMO
            with st.spinner("Indexing passages…"):
                st.session_state.index=Retriever(passages,backend)
            st.session_state.answer=None
        except Exception as e: st.error(str(e))
    if "index" not in st.session_state: st.info("Build an index with your PDFs, or try the example document library.")
if "index" in st.session_state:
    r=st.session_state.index
    st.metric("Indexed passages",len(r.passages))
    st.caption(f"Active engine: {r.backend}")
    with st.form("query"):
        q=st.text_input("Ask a question",placeholder="What is the minimum scholarship CGPA?")
        go=st.form_submit_button("Find answer",type="primary")
    if go and q.strip():
        with st.spinner("Retrieving evidence…"):
            st.session_state.answer=ask(q,r,mode)
    a=st.session_state.get("answer")
    if a:
        st.subheader("Answer")
        st.write(a["answer"])
        st.caption(f"Answer mode: {a['mode']}")
        for s in a["sources"]:
            with st.expander(f"[{s['id']}] {s['source']} — page {s['page']} · similarity {s['score']:.3f}"):
                st.write(s["quote"])
else:
    st.markdown("#### Try the demo")
    st.write("Example questions: How many books may students borrow? When do scholarship applications close? How long must an internship last?")
