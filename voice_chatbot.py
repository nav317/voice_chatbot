# @title Start with python
import torch, whisper, asyncio, edge_tts, os
from IPython.display import Audio
from ollama import Client
from dotenv import find_dotenv, load_dotenv

load_dotenv('keys.env') # Explicitly load from keys.env

# 1. Check if GPU (CUDA) is available
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# 2. Load the Whisper model
# Available models: "tiny", "base", "small", "medium", "large"
model_size = "base"
print(f"Loading Whisper model '{model_size}'...")
model = whisper.load_model(model_size, device=device)

# 3. Path to your uploaded audio file
audio_path = "input.mp3"  # Replace with your file name

# 4. Transcribe audio
print("Transcribing audio...")
result = model.transcribe(audio_path)

# 5. Output the result
print("\n--- Transcription Result ---")
print(result["text"])

# 1. Initialize the conversation history (persistent memory in script memory)
messages = [
    {
        "role": "system",
        "content": (
            "You are a helpful and witty assistant named Jarvis."
        ),
    }
]

client = Client(
    host='https://ollama.com',
    headers={'Authorization': 'Bearer ' + os.getenv('OLLAMA_API_KEY')}
)

def chat(user_input):
  # 2. Add user message to history
  messages.append({"role": "user", "content": user_input})

  # 3. Pass the FULL history to the model
  response = client.chat('gpt-oss:120b', messages=messages, stream=False)
  reply = response.message.content

  #reply = response.choices[0].message["content"]

  # 4. Save the assistant's response to history for next turn
  messages.append({"role": "assistant", "content": reply})

  return reply

user_text = result["text"]

bot_response = chat(user_text)
print("Bot: " + bot_response + "\n")

# Step 2: Define the text and output file
text = bot_response
voice = "en-US-AvaNeural"  # Options: en-US-AriaNeural, en-US-GuyNeural, etc.
output_file = "output.mp3"

# Step 3: Define the async function to generate speech
async def generate_speech(text, voice, output_file):
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(output_file)
    print(f"Audio successfully saved to {output_file}")

# Step 4: Run the script using Colab's existing async event loop
await generate_speech(text, voice, output_file)

# Step 5: Play the generated audio inside Colab
Audio(output_file)