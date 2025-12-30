from huggingface_hub import InferenceClient
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("HUGGINGFACE_TOKEN")
print("Token loaded:", api_key[:10], "...")

# featherless sağlayıcısını kullan (conversational destekler)
client = InferenceClient(
    api_key=api_key,
    provider="featherless-ai"
)

# model ve mesajları çağrı sırasında ver
resp = client.chat_completion(
    model="mistralai/Mistral-7B-Instruct-v0.2",
    messages=[{"role": "user", "content": "Tell me about the bird House Sparrow."}],
    max_tokens=200,
)

# featherless çıktısı OpenAI'ye benzer bir yapı döner
print(resp.choices[0].message["content"])
