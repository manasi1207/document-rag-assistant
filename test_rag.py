from io import BytesIO
import pytest
from pypdf import PdfWriter
from rag import DEMO, Retriever, ask, chunk_text, read_pdf
from evaluate import evaluate

def test_chunk_overlap():
    words=[str(i) for i in range(30)]
    chunks=chunk_text(" ".join(words),"x",1,size=10,overlap=2)
    assert chunks[1].text.split()[:2]==["8","9"]

def test_retrieval_and_sources():
    r=Retriever(DEMO,"tfidf")
    a=ask("What is the minimum scholarship CGPA?",r)
    assert "8.5" in a["answer"]
    assert any(s["source"]=="Scholarship handbook" for s in a["sources"])

def test_abstain():
    assert ask("What is the capital of Mars?",Retriever(DEMO,"tfidf"))["abstained"]

def test_no_text_pdf():
    w=PdfWriter();w.add_blank_page(width=200,height=100);b=BytesIO();w.write(b)
    with pytest.raises(ValueError,match="No selectable text"): read_pdf(b.getvalue(),"empty.pdf")

def test_benchmark():
    metrics=evaluate("tfidf")
    assert metrics["recall_at_3"]>=.75
    assert metrics["unsupported_abstention_rate"]==1

def test_llm_unavailable_falls_back(monkeypatch):
    import urllib.request
    def fail(*args, **kwargs):
        raise OSError("offline")
    monkeypatch.setattr(urllib.request,"urlopen",fail)
    result=ask("What is the minimum scholarship CGPA?", Retriever(DEMO,"tfidf"),"llm")
    assert result["mode"]=="extractive fallback" and "8.5" in result["answer"]
