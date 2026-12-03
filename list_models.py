import os
from dotenv import load_dotenv
from groq import Groq
load_dotenv()
for m in sorted(Groq(api_key=os.getenv("GROQ_API_KEY")).models.list().data, key=lambda x: x.id):
    print(m.id)