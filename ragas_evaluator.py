from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from typing import Dict, List, Optional
import asyncio
import os
import json
from statistics import mean
import rag_client
import llm_client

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
    def score_all():
        results = {}
        for name, metric in metrics.items():
            try:
                score = metric.single_turn_score(sample)
                results[name] = round(float(score), 4)
            except Exception as e:
                results[name] = f"error: {str(e)}"
        return results
    # TODO: Return the evaluation results
    return score_all()


def load_test_questions(filepath: str):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Evaluation dataset not found: {filepath}")
    else:
        with open(filepath, "r") as f:
            return json.load(f)
        
def run_batch_evaluation(openai_key: str):
    #load the data
    datas = load_test_questions("test_questions.json")
    all_scores = {'faithfulness': [], 'responce_relevancy':[], 'context_precision':[]}
    per_question_result = []
    n_results = 6
    selected_backend = {'directory': 'chroma_db_openai', 'collection_name': 'nasa_space_missions_text', 'display_name': 'chroma_db_openai → nasa_space_missions_text (221608 docs)', 'doc_count': '221608'}
    collection, success, error = rag_client.initialize_rag_system(selected_backend["directory"], selected_backend["collection_name"], openai_key=openai_key)
    
    for data in datas:
        question = data["question"]
        reference = data["reference"]
        try:
            result = rag_client.retrieve_documents(collection, question, n_results)
            context = result["documents"][0] if result and "documents" in result else []
            answer = llm_client.generate_response(openai_key, question, context, conversation_history=[])
            score = evaluate_response_quality(question, answer, context, openai_key, reference)   
            result = {
                "id": data["id"],
                "category": data["category"],
                "question": question,
                "answer": answer,
                "scores": score
            } 
            per_question_result.append(result)
            for metric in all_scores:
                val = score.get(metric)
                if isinstance(val, float):
                    all_scores[metric].append(val)

        except Exception as e:
            result = {
                "id": data["id"],
                "category": data["category"],
                "question": question,
                "answer": None,
                "scores": {"error": str(e)}
            }
            print(f"ERROR: {e}")

    aggregate = {}
    for metric, val in all_scores.items():
        if val:
            aggregate[metric] = {
                "mean": round(mean(val), 4),
                "min": round(min(val), 4),
                "max": round(max(val), 4),
            }
        else:
            aggregate[metric] = {"mean": None, "max": None, "min": None}
    
    print(per_question_result)
    print(aggregate)
    return {
        "per_question": per_question_result,
        "aggregate": aggregate,
    }
    

    
