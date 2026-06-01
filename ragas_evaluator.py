from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from typing import Dict, List, Optional
import asyncio

# RAGAS imports
try:
    
    from ragas import SingleTurnSample
    from ragas.metrics import BleuScore, NonLLMContextPrecisionWithReference, ResponseRelevancy, Faithfulness, RougeScore
    from ragas import evaluate
    RAGAS_AVAILABLE = True
except ImportError as e:
    print(f"RAGAS import failed: {e}")
    RAGAS_AVAILABLE = False

def evaluate_response_quality(question: str, answer: str, contexts: List[str], openai_key: str, reference: Optional[str] = None) -> Dict[str, float]:
    """Evaluate response quality using RAGAS metrics"""
    if not RAGAS_AVAILABLE:
        return {"error": "RAGAS not available"}
    
    # TODO: Create evaluator LLM with model gpt-3.5-turbo
    evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-3.5-turbo", api_key=openai_key, base_url="https://openai.vocareum.com/v1"))
    
    # TODO: Create evaluator_embeddings with model test-embedding-3-small
    evaluator_embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small", api_key=openai_key, base_url="https://openai.vocareum.com/v1"))
    sample = SingleTurnSample(user_input=question,
                              response=answer,
                              retrieved_contexts=contexts,
                              reference = reference or answer,
                              reference_contexts=contexts)
    # TODO: Define an instance for each metric to evaluate
    faithfulness = Faithfulness(llm = evaluator_llm)
    response_relevancy = ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings)
    #bleu = BleuScore()
    #rouge = RougeScore()
    context_precision = NonLLMContextPrecisionWithReference()
    metrics = { "faithfulness": faithfulness,
              "responce_relevancy": response_relevancy,
              #"bleu_score": bleu,
              #"rouge_score": rouge,
              "context_precision": context_precision
    }
    # TODO: Evaluate the response using the metrics
    async def score_all():
        results = {}
        for name, metric in metrics.items():
            try:
                score = await metric.single_turn_ascore(sample)
                results[name] = round(float(score), 4)
            except Exception as e:
                results[name] = f"error: {str(e)}"
        return results
    # TODO: Return the evaluation results
    return asyncio.run(score_all())

    
