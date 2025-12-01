# speech_to_text.py
import whisper
import tempfile
import os

# Load the Whisper model once when this file is imported
model = whisper.load_model("base", device="cpu")

def transcribe_audio_file(file_path: str, lang: str = "ar") -> str:
    """
    Convert speech (MP3/WAV) to text using OpenAI Whisper.
    Args:
        file_path: Path to the audio file.
        lang: Language code (default Arabic "ar").
    Returns:
        Transcribed text string.
    """
    try:
        result = model.transcribe(file_path, language=lang)
        text = result["text"].strip()
        return text
    except Exception as e:
        print(f"❌ Error transcribing audio: {e}")
        return ""
