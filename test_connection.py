"""Test that all API keys work."""
import os
from dotenv import load_dotenv

load_dotenv()

print("=" * 50)
print("API Connection Test")
print("=" * 50)

# 1. Gemini test
print("\n[1/3] Testing Gemini API...")
try:
    from google import genai
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents="Say 'hello' in one word.",
    )
    print(f"✓ Gemini works. Response: {response.text.strip()}")
except Exception as e:
    print(f"✗ Gemini FAILED: {e}")
# 2. Tavily test
print("\n[2/3] Testing Tavily API...")
try:
    from tavily import TavilyClient
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    results = client.search("test query", max_results=2)
    print(f"✓ Tavily works. Got {len(results.get('results', []))} results.")
except Exception as e:
    print(f"✗ Tavily FAILED: {e}")

# 3. Groq test (opsiyonel)
print("\n[3/3] Testing Groq API...")
try:
    from groq import Groq
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": "Say 'hello' in one word."}],
        max_tokens=10,
    )
    print(f"✓ Groq works. Response: {response.choices[0].message.content.strip()}")
except Exception as e:
    print(f"✗ Groq FAILED: {e}")

print("\n" + "=" * 50)
print("Test complete.")
print("=" * 50)