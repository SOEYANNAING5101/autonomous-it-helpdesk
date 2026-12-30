from openai import AsyncOpenAI
import os
from ragas.llms import llm_factory
from ragas.embeddings import embedding_factory
from ragas.metrics.collections import Faithfulness, AnswerRelevancy

from eval.judge import judge_model


client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
llm = llm_factory(judge_model,client=client,max_tokens=8000)
embeddings = embedding_factory(
    provider='openai',
    model = 'text-embedding-3-small',
    client = client
)
faithfulness = Faithfulness(llm=llm)
relevancy = AnswerRelevancy(llm=llm,embeddings=embeddings)
async def score_ragas(rows):
    f_scores,r_scores = [], []
    for i,row in enumerate(rows,1):
        f = await faithfulness.ascore(
            user_input=row['q'],
            response=row['answer'],
            retrieved_contexts=[row['context']]
        )
        r = await relevancy.ascore(
            user_input=row['q'],
            response=row['answer']
        )
        print(f"\n{i}. {row['answer']}")
        print("--My answer--")
        print(f"grounded: {row['grounded']}")
        print(f"answers_question: {row['answers_question']}")
        print("--Rag--")
        print(f"Faithfulness: {f.value}")
        print(f"Relevancy: {r.value}")
        f_scores.append(f.value)
        r_scores.append(r.value)
    return {
        "ragas_faithfulness":sum(f_scores)/len(f_scores),
        "ragas_relevancy":sum(r_scores)/len(r_scores),
        }