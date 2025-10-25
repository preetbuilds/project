from openai import OpenAI
import os

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
def fetch_citations():
    response = client.chat.completions.create(model="gpt-4",messages=[
            {"role": "user", "content": "How do I join CRED? Include citations for each answer."}
        ])
    message_content = response.choices[0].message.content
    return message_content

