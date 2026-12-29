import os
import asyncio
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.embeddings import embedding_factory
from ragas.metrics.collections import Faithfulness, AnswerRelevancy

from eval.rag_evaluator import JUDGE_CASES

client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
llm= llm_factory("gpt-6.1-terra",client=client,max_tokens=8000)
embeddings = embedding_factory(
    provider='openai',
    model = 'text-embedding-3-small',
    client = client
)
faithfulness = Faithfulness(llm=llm)
relevancy = AnswerRelevancy(llm=llm,embeddings=embeddings)

async def main():
    for i,case in enumerate(JUDGE_CASES,1):
        f = await faithfulness.ascore(
            user_input=case['q'],
            response=case['answer'],
            retrieved_contexts=case['context']
        )
        r = await relevancy.ascore(
            user_input=case['q'],
            response=case['answer']
        )
        print(f"\n{i}. {case['answer']}")
        print("--My answer--")
        print(f"grounded: {case['grounded']}")
        print(f"answers_question: {case['answers_question']}")
        print("--Rag--")
        print(f"Faithfulness: {f.value}")
        print(f"Relevancy: {r.value}")

if __name__ == '__main__':
    asyncio.run(main())

