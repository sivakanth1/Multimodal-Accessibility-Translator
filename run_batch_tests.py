# run_batch_tests.py

from accessibility_main import AccessibilityTranslator
from evaluation_script import ImageDescriptionEvaluator
from pathlib import Path
import json
import shutil
import re

translator = AccessibilityTranslator()
evaluator = ImageDescriptionEvaluator()

TEST_CASES = [
    "A golden retriever playing with a ball in a sunny park",
    "A classroom with students raising their hands",
    "A sunset over ocean waves at the beach",
    "A busy city street with cars and pedestrians",
    "A family having dinner at a table",
]

results = []


def extract_text_from_brief_output(brief_output):
    """
    Handle different possible types returned by the pipeline:
    - CrewOutput (has .raw)
    - dict coming from JSON or future changes
    - plain string
    """

    # CrewOutput-style object
    if hasattr(brief_output, "raw"):
        return brief_output.raw

    # Dict-style container
    if isinstance(brief_output, dict):
        return (
            brief_output.get("raw")
            or brief_output.get("text")
            or brief_output.get("description")
            or str(brief_output)
        )

    # Fallback: whatever it is, turn it into a string
    return str(brief_output)


def clean_text_for_evaluation(text: str) -> str:
    """
    Remove [PAUSE] and [EMPHASIS: ...] markers to get plain narration text
    for readability / diversity evaluation.
    """
    if not text:
        return ""

    # Remove [PAUSE]
    text = text.replace("[PAUSE]", "")

    # Replace [EMPHASIS: word] with just 'word'
    text = re.sub(r"\[EMPHASIS:\s*([^\]]+)\]", r"\1", text)

    # Normalize whitespace
    text = " ".join(text.split())
    return text


def slugify(text, max_len=30):
    """
    Create a safe short slug from the test input to use in filenames.
    Example: "A golden retriever playing..." -> "a_golden_retriever_playing"
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = text.strip("_")
    if not text:
        text = "description"
    return text[:max_len]


for i, case in enumerate(TEST_CASES, start=1):
    print(f"\nProcessing test case {i}: {case}\n")

    # Run pipeline only for brief level
    pipeline_result = translator.image_to_audio_pipeline(
        case,
        detail_levels=["brief"],
    )

    # Your pipeline returns something like: {"brief": <crew_result_or_text>}
    brief_output = pipeline_result["brief"]

    # 1) Get the narration text (with markers)
    brief_text_raw = extract_text_from_brief_output(brief_output)

    # 2) Clean the text for evaluation (remove PAUSE/EMPHASIS markers)
    brief_text_clean = clean_text_for_evaluation(brief_text_raw)

    # 3) Evaluate the CLEAN text
    metrics = evaluator.evaluate_description(brief_text_clean)

    # 4) Handle audio file: copy the shared output to a unique file per test
    # We assume the TTS step in your pipeline always writes to this path:
    base_audio_path = Path("outputs") / "description_brief.mp3"
    unique_audio_path = None

    if base_audio_path.exists():
        slug = slugify(case)
        outputs_dir = base_audio_path.parent
        outputs_dir.mkdir(exist_ok=True)

        unique_audio_path = outputs_dir / f"{i:02d}_{slug}_brief.mp3"
        shutil.copy(base_audio_path, unique_audio_path)
        print(f"Audio saved to: {unique_audio_path}")
    else:
        print("Warning: Base audio file outputs/description_brief.mp3 not found. "
              "Skipping audio copy for this test case.")
        unique_audio_path = None

    # 5) Store both raw + clean + metrics (+ audio path if available)
    results.append(
        {
            "test_case_index": i,
            "input": case,
            "brief_text_raw": brief_text_raw,
            "brief_text_clean": brief_text_clean,
            "metrics": metrics,
            "audio_file": str(unique_audio_path) if unique_audio_path else None,
        }
    )

# Save all results
results_dir = Path("results")
results_dir.mkdir(exist_ok=True)
out_path = results_dir / "test_results.json"

with out_path.open("w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print(f"\nBatch tests complete. Results saved to: {out_path}")
