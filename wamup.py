import time
import subprocess

VISION_MODEL = "qwen3:14b"


def preload():
    print(f"[PRELOAD] 🚀 Preloading model: {VISION_MODEL}")
    start = time.time()

    try:

        # Warm-up run to load model into GPU memory
        print("[PRELOAD] Warming up (loading into GPU VRAM)...")
        subprocess.check_output(
            ["ollama", "run", VISION_MODEL, "hi"],
            stderr=subprocess.STDOUT
        )

        end = time.time()
        print(f"🔥 [PRELOAD SUCCESS] {VISION_MODEL} is now in GPU memory "
              f"({end - start:.2f} sec)")

    except subprocess.CalledProcessError as e:
        print("❌ [PRELOAD ERROR]:")
        print(e.output.decode())

    except Exception as e:
        print("❌ [PRELOAD ERROR]:", e)
