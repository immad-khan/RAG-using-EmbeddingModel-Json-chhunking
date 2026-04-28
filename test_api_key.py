import os
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    print("❌ ERROR: GROQ_API_KEY not found in .env file")
    exit(1)

print(f"✓ API Key loaded (first 10 chars): {api_key[:10]}...")

try:
    client = Groq(api_key=api_key)
    
    # Test with a simple API call using your app's model
    print("\n🔍 Testing API connection...")
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "user", "content": "Say 'working' in one word."}
        ],
        max_tokens=10,
        timeout=30
    )
    
    print("✅ API Key is VALID!")
    print(f"📝 Response: {response.choices[0].message.content.strip()}")
    
except Exception as e:
    print(f"❌ API Key FAILED: {str(e)}")
    exit(1)
