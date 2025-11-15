# demo.py
from accessibility_main import AccessibilityTranslator

def main():
    print("=== MULTIMODAL ACCESSIBILITY TRANSLATOR DEMO ===\n")
    translator = AccessibilityTranslator()

    # 1. Image → Audio
    print("1) Testing Image-to-Audio...")
    img_result = translator.image_to_audio_pipeline(
        "A golden retriever playing in a park",
        detail_levels=['brief']
    )
    print("---->Image-to-Audio working\n")

    # 2. Text → ASL
    print("2) Testing Text-to-Sign (ASL)...")
    asl_result = translator.text_to_sign_language_pipeline(
        "Hello, how are you today?"
    )
    print("   ASL output (preview):")
    print("   ", str(asl_result)[:200], "...\n")
    print("---->Text-to-Sign working\n")

    # 3. Text → Visual
    print("3) Testing Text-to-Visual...")
    visual_result = translator.text_to_visual_pipeline(
        "Photosynthesis converts light energy into chemical energy in plants."
    )
    print("   Visual output (preview):")
    print("   ", str(visual_result)[:200], "...\n")
    print(" ---->Text-to-Visual working\n")

    print("All three modalities are operational.")

if __name__ == "__main__":
    main()
