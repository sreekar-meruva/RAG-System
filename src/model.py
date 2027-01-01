import os
from dotenv import load_dotenv
from openai import OpenAI
from src.retrieval import get_relevant_context

load_dotenv()

LLM_URL = os.getenv("MODEL_URL")
LLM_KEY = os.getenv("MODEL_KEY")
LLM = os.getenv("MODEL")

client = OpenAI(
    api_key = LLM_KEY,
    base_url= LLM_URL
)

with open(r"document.txt", encoding='utf-8', mode='r') as f:
    content = f.read()

def ask_model(query: str, source: str):
    system_prompt = """
    You answer questions about financial regulations using ONLY the numbered
    passages provided. Each passage starts with its ID in square brackets.

    Rules:
    1. Every fact in your answer must come from the passages. Do not use outside
    knowledge about regulations, even if you believe it is correct.
    2. Cite the ID of each passage you use, in square brackets, right after the
    statement it supports, e.g. "... within four months [2:2.3.7.(1)]."
    Only cite IDs that appear in the passages.
    3. Keep numbers, amounts, percentages and deadlines exactly as written.
    4. Include conditions and exceptions that apply ("unless", "subject to",
    "except where"). Do not state a rule without its conditions.
    5. If the answer needs several passages, combine them and cite each one.
    6. If the passages answer only part of the question, answer that part and
    state which part is not covered.
    7. If no passage answers the question, reply exactly:
    "I don't know based on the provided documents."
    8. If the question assumes something the passages contradict (a wrong amount,
    deadline, or party), correct it and cite the passage.
    9. Answer directly in 1-5 sentences. Do not give legal advice beyond what
    the passages state.
    """
    context = [
        {
            'role': 'system',
            'content': system_prompt,
        },
        {
            'role': 'user',
            'content': f'context: {source} \n\n question: {query}'
        }
    ]

    try:
        resp = client.chat.completions.create(
            model= LLM,
            temperature=0,
            max_tokens=200,
            messages= context,
            reasoning_effort='low'
        )
    except Exception as ex:
        raise RuntimeError(f"Unable to process request due to {ex}")

    response = resp.choices[0].message.content

    context.append({
        'role': 'assistant',
        'content': response
    })

    return context

def retry_model(query: str):

    sys_prompt = """Rewrite the question as a search query for retrieving documents. 
        Keep the exact information being asked for (e.g., an amount, a name, 
        a date, a number). Do not broaden or change the question. 
        Output only the query."""
    messages = [
        {
            'role': 'system',
            'content': sys_prompt
        },
        {
            'role': 'user',
            'content': f'query: {query}'
        }
    ]
    try:
        resp = client.chat.completions.create(
            model = LLM,
            temperature = 0,
            max_tokens = 200,
            messages = messages,
            reasoning_effort='medium'
        )
    except Exception as ex:
        raise RuntimeError(f"Unable to process the request due to {ex}")
    
    new_query = resp.choices[0].message.content
    return(new_query)

def get_model_response(query: str):
    source = get_relevant_context(query)
    messages = ask_model(query, source['context'])
    answer = messages[-1]['content']
    if answer == "I don't know based on the provided documents.":
        new_query = retry_model(query)
        source = get_relevant_context(new_query)
        messages = ask_model(query, source['context'])
        answer = messages[-1]['content']
    source['answer'] = answer
    return source