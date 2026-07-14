import asyncio
import os
from litellm import acompletion
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("ZAI_API_KEY")
API_BASE = os.getenv("ZAI_API_BASE")

MODELS_TO_TEST = [
    "glm-4.5-flash",
    "glm-4.5-air",
    "glm-4.5"
]

async def test_model(model_name: str):
    full_model_name = f"openai/{model_name}"
    print(f"Testing model: {full_model_name}...")
    try:
        response = await acompletion(
            model=full_model_name,
            messages=[{"role": "user", "content": "Hello"}],
            api_key=API_KEY,
            api_base=API_BASE,
            max_tokens=10
        )
        print(f"✅ Success! {full_model_name} works.")
        print("Response:", response["choices"][0]["message"]["content"])
        return full_model_name
    except Exception as e:
        print(f"❌ Failed: {e}\n")
        return None

async def main():
    print(f"Using API_BASE: {API_BASE}")
    for model in MODELS_TO_TEST:
        working_model = await test_model(model)
        if working_model:
            print(f"\n=> You can use {working_model} in your .env file.")
            break
    else:
        print("\n=> None of the tested models worked (they might all require balance).")

if __name__ == "__main__":
    asyncio.run(main())
