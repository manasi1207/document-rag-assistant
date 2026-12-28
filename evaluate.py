import argparse,json
from rag import DEMO, Retriever, ask

QUESTIONS=[
 ("How many library books may students borrow?","Campus policy","four books"),
 ("When do scholarship applications close?","Scholarship handbook","15 September"),
 ("How long must an internship last?","Internship guide","six weeks"),
 ("Who should damaged lab equipment be reported to?","Lab safety guide","lab supervisor"),
 ("What is the capital of Canada?",None,None),
 ("What is the price of a train ticket?",None,None),
]
def evaluate(backend):
    engine=Retriever(DEMO,backend)
    supported=0; recall=0; exact=0; negatives=0; abstentions=0; rows=[]
    for q,source,answer in QUESTIONS:
        hits=engine.search(q,k=3); result=ask(q,engine)
        if source:
            supported+=1; recall+=any(p.source==source for p,_ in hits)
            exact+=answer.lower() in result["answer"].lower()
        else:
            negatives+=1; abstentions+=result["abstained"]
        rows.append({"question":q,"answer":result["answer"],"abstained":result["abstained"]})
    return {"backend":backend,"labeled_questions":len(rows),"recall_at_3":recall/supported,"expected_answer_match":exact/supported,"unsupported_abstention_rate":abstentions/negatives,"cases":rows}
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--backend",choices=["tfidf","semantic"],default="tfidf")
    args=parser.parse_args(); print(json.dumps(evaluate(args.backend),indent=2))
