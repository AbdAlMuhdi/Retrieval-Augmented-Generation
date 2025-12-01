# web/model_image.py
import ollama
import base64

SYSTEM_PROMPT = (
    "أنت خبير أشعة. حلل الصورة الطبية بشكل مهني وبدون تخويف. "
    "إن لم تكن الصورة طبية فقل: لا أعرف."
)

def analyze_medical_image(image_path: str, question: str):
    
    try:


        # Send to Ollama
        response = ollama.chat(
            model="qwen3-vl:8b",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
                {"role": "user", "images": [image_path]},
                
            ],
            stream=False  # make response faster
        )

        msg = response.get("message", {}).get("content")
        return msg.strip() if msg else "⚠️ لا توجد استجابة من النموذج."

    except Exception as e:
        return f"❌ خطأ أثناء تحليل الصورة: {e}"
