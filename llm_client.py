from typing import Dict, List
from openai import OpenAI

def generate_response(openai_key: str, user_message: str, context: str, 
                     conversation_history: List[Dict], model: str = "gpt-3.5-turbo") -> str:
    """Generate response using OpenAI with context"""

    # TODO: Define system prompt
    system_prompt = """You are an expert assistant on NASA space missions.
You answer questions based strictly on the context provided from mission transcripts and documents.

Guidelines:
- If the answer cannot be found in the provided context, say so clearly — do not hallucinate or guess.
- Always cite the specific source document or transcript you are referencing 
   (e.g., "a11transcript_pao_textract_full_text", "107-AAG_STS-51L_Mission_Audio_transcript")
- If multiple sources support a claim, cite all of them.
- If a claim is partially supported, explicitly state what is and isn't confirmed by the sources.
- Do not infer or extrapolate beyond what the documents explicitly state.
- Do not elaborate beyond what is explicitly stated in the provided context. If details are not in the context, omit them.
- List only experiments explicitly named in the provided context.
- Do not add descriptions, explanations, or details not present in the context.
- Do not cite sources not present in the context."""

    # TODO: Set context in messages
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Use the following context to answer my question:\n\n{context}"}
    ]

    # TODO: Add chat history
    messages.extend(conversation_history)
    messages.append({"role": "user", "content": user_message})

    # TODO: Creaet OpenAI Client
    client = OpenAI(base_url="https://openai.vocareum.com/v1", api_key = openai_key)
    # TODO: Send request to OpenAI
    response = client.chat.completions.create(model = model, messages= messages)
    # TODO: Return response

    return response.choices[0].message.content