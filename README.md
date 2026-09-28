# Voice Chatbot
Takes audio file from the user to convert it into text via whisper which then sends it to an LLM as input, the LLM then gives a text response which gets converted to sound via Text to speech which is released as an audio file

Record voice → Whisper → LLM → TTS reply

> **Note:** In the Python script, replace `audio_path` with the file path you set as your audio input.

## Installation

Run the following commands in your Google Colab notebook to install the required dependencies and system packages:

```bash
# Update package list and install ffmpeg (required by Whisper for audio processing)
!sudo apt update && sudo apt install ffmpeg

# Install Whisper directly from OpenAI's repository
!pip install git+[https://github.com/openai/whisper.git](https://github.com/openai/whisper.git)

# Install remaining Python dependencies
pip install -r requirements.txt

#Usage: Run the main Python script:
python voice_chatbot.py
