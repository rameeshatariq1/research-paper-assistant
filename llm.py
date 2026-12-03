import os
from groq import Groq

_client = None

def chat(messages, temperature=0.2, json_mode=False):
    global _client
    if _client is None:
        _client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    kwargs = dict(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        messages=messages,
        temperature=temperature,
    )
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    return _client.chat.completions.create(**kwargs).choices[0].message.content