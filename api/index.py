import os
from flask import Flask, request, jsonify
from openai import OpenAI
from dotenv import load_dotenv
from flask_cors import CORS
# from transformers import pipeline

# Load environment variables
load_dotenv()

app = Flask(__name__)
CORS(app) # Allow connection request from frontend

# Initialize openaiClient/ Hugging Face
client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.environ["HF_TOKEN"],
)

@app.route("/", methods=["GET"])
def home():
    return "Llama is Live !"

@app.route("/api/prompt", methods=["POST"])
def generate_response():
    try:
        # Receive prompt (json from frontend)
        data = request.get_json()
        prompt = data.get("prompt")

        if not prompt:
            return jsonify({"error": "No prompt provided"}), 400
        
        # Generate response using the Llama model
        completion = client.chat.completions.create(
            model="meta-llama/Llama-3.1-8B-Instruct:fireworks-ai",
            messages=[
                {"role": "user", "content": prompt}
            ],
        )

        # Extect model reply 
        response_text = completion.choices[0].message.content

        return jsonify({"response": response_text})
    
    except Exception as e:
        print("Error:", e)
        return jsonify({"error": str(e)}), 500
    
