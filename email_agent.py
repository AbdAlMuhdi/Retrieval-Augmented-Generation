# email_agent.py
from langchain_ollama import OllamaLLM
import smtplib
from email.mime.text import MIMEText

# 1. Load Ollama model
def load_email_llm():
    return OllamaLLM(
        model="qwen3:14b",   # or your model name
        temperature=0.3
    )


# 2. Create email content using AI
def create_email_content(instruction: str):
    llm = load_email_llm()

    prompt = f"""
    أنت مساعد ذكي في مجال المستشفيات والمواعيد الطبية.
    أنشئ بريداً إلكترونياً رسمياً باللغة العربية الفصحى بناءً على الطلب التالي.
    أخرج النتيجة بصيغة:

    الموضوع: ...
    النص: ...

    الطلب: {instruction}
    """

    response = llm.invoke(prompt)
    text = response if isinstance(response, str) else response["text"]

    # extract subject & body
    subject, body = "بدون موضوع", text
    if "الموضوع:" in text:
        parts = text.split("النص:")
        subject = parts[0].replace("الموضوع:", "").strip() if len(parts) > 0 else "بدون موضوع"
        body = parts[1].strip() if len(parts) > 1 else text

    return subject, body


# 3. Send the email
def send_email(to_email, subject, body):
    sender_email = "aboodhraiz2003@gmail.com"  #  Your Gmail address
    app_password = 'cdiv ppqq byqz ayvu' #  Gmail App Password (not normal password)

    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = subject
    msg["From"] = sender_email
    msg["To"] = to_email

    try:
        with smtplib.SMTP("smtp.gmail.com", 587) as server:
            server.starttls()
            server.login(sender_email, app_password)
            server.send_message(msg)
        print(f"📧 تم إرسال البريد إلى {to_email} بنجاح!")
        return True
    except Exception as e:
        print(f"❌ خطأ أثناء الإرسال: {e}")
        return False


# 4. Main function (for direct call)
def send_ai_email(instruction: str, to_email: str):
    subject, body = create_email_content(instruction)
    success = send_email(to_email, subject, body)
    return success





