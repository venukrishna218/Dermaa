import os
from dotenv import load_dotenv
from groq import Groq

# Load environment variables from .env
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file! Please add it to proceed.")

try:
    client = Groq(api_key=api_key)
    models_response = client.models.list()
    
    available_models = [m.id for m in models_response.data]

    print("=" * 60)
    print("AVAILABLE GROQ MODELS FOR YOUR API KEY:")
    print("=" * 60)
    for model_id in sorted(available_models):
        print(f"  • {model_id}")
    print("=" * 60)

except Exception as e:
    print(f"Error querying Groq API: {e}")