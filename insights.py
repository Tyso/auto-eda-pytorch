import json
import os
from dotenv import load_dotenv

def generate_insights(results):
    """Send only aggregate counts, never raw rows or column names."""
    from openai import OpenAI
    load_dotenv()
    key = os.getenv('OPENAI_API_KEY')
    if not key:
        raise ValueError('Set OPENAI_API_KEY in .env to enable insights.')
    payload = {'summary': results['summary'], 'quality': results['data_quality']}
    client = OpenAI(api_key=key, timeout=30, max_retries=1)
    response = client.chat.completions.create(
        model=os.getenv('OPENAI_MODEL', 'gpt-4o-mini'),
        messages=[{'role':'system','content':'Explain aggregate EDA metrics. Do not invent business context or causal claims. Return JSON with key_findings, recommendations, anomalies and business_insights, each a list of strings.'},
                  {'role':'user','content':json.dumps(payload, default=str)}],
        response_format={'type':'json_object'}, max_tokens=1000)
    data = json.loads(response.choices[0].message.content)
    return {k: [v for v in data.get(k, []) if isinstance(v,str)] for k in
            ('key_findings','recommendations','anomalies','business_insights') if isinstance(data.get(k),list)}
