import json
from pathlib import Path
import re

def clean_text(text: str) -> str:
    """Remove pause and emphasis markers (kept just in case we ever feed raw text)."""
    if not text:
        return ""
    text = text.replace("[PAUSE]", "")
    text = re.sub(r"\[EMPHASIS:\s*(\w+)\]", r"\1", text)
    text = re.sub(r"\[EMPHASIS:\s*([^\]]+)\]", r"\1", text)
    return " ".join(text.split())


# Load your results
with open("results/test_results.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print("=" * 80)
print("EVALUATION SUMMARY - Image-to-Audio Descriptions")
print("=" * 80)

print("\n| Test # | Input | Vocab Size | Reading Ease | Grade Level |")
print("|--------|-------|------------|--------------|-------------|")

for item in data:
    idx = item["test_case_index"]
    input_short = (
        item["input"][:40] + "..." if len(item["input"]) > 40 else item["input"]
    )
    vocab = item["metrics"]["diversity"]["vocabulary_size"]
    ease = item["metrics"]["readability"]["flesch_reading_ease"]
    grade = item["metrics"]["readability"]["flesch_kincaid_grade"]

    print(f"| {idx} | {input_short} | {vocab} | {ease:.1f} | {grade:.1f} |")

# Calculate averages
avg_vocab = sum(
    item["metrics"]["diversity"]["vocabulary_size"] for item in data
) / len(data)
avg_ease = sum(
    item["metrics"]["readability"]["flesch_reading_ease"] for item in data
) / len(data)
avg_grade = sum(
    item["metrics"]["readability"]["flesch_kincaid_grade"] for item in data
) / len(data)

print("|--------|-------|------------|--------------|-------------|")
print(f"| AVG | - | {avg_vocab:.0f} | {avg_ease:.1f} | {avg_grade:.1f} |")

print("\n" + "=" * 80)
print("INTERPRETATION")
print("=" * 80)

print(
    f"""
Vocabulary Size: {avg_vocab:.0f} unique words
- Indicates rich, diverse descriptions

Reading Ease: {avg_ease:.1f} (0-100 scale)
- 60-70: Standard/conversational
- 50-60: Fairly difficult
- 30-50: Difficult
- Your score: {"Easy to understand" if avg_ease > 60 else "Standard difficulty"}

Grade Level: {avg_grade:.1f}
- Requires ~{avg_grade:.0f}th grade reading level
- Target: 8-10 for general accessibility
- Your descriptions: {"Accessible" if avg_grade < 10 else "May be too complex"}
"""
)

# Save clean results
clean_results = []
for item in data:
    # Prefer the already-clean text from run_batch_tests.py
    text = item.get("brief_text_clean") or item.get("brief_text_raw") or ""
    text = clean_text(text)  # in case raw slipped through

    clean_results.append(
        {
            "test_case": item["test_case_index"],
            "input": item["input"],
            "generated_description": text,
            "vocabulary_size": item["metrics"]["diversity"]["vocabulary_size"],
            "reading_ease": round(
                item["metrics"]["readability"]["flesch_reading_ease"], 2
            ),
            "grade_level": round(
                item["metrics"]["readability"]["flesch_kincaid_grade"], 2
            ),
        }
    )

# Save clean version
out_path = Path("results") / "clean_summary.json"
with out_path.open("w", encoding="utf-8") as f:
    json.dump(clean_results, f, indent=2)

print(f"\nClean summary saved to: {out_path}")
