# Multimodal Accessibility Translator

**Making content accessible across visual, hearing, and cognitive modalities**

This project implements a multi-agent accessibility system that transforms content across three modalities—**Image → Audio**, **Text → Sign Language**, and **Complex Text → Visual Diagrams**. The system follows accessibility best practices and delivers consistent, structured, high-quality outputs for people with different disabilities.

---

## Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [System Architecture](#-system-architecture)
- [Installation](#-installation)
- [Running the System](#-running-the-system)
- [Pipelines & Usage Examples](#-pipelines--usage-examples)
- [Evaluation Pipeline](#-evaluation-pipeline)
- [Web Application](#-web-application)
- [Project Structure](#-project-structure)
- [Evaluation Results](#-evaluation-results)
- [Limitations & Future Work](#-limitations--future-work)
- [License](#-license)

---

## Overview

The **Multimodal Accessibility Translator** is a Python-based system powered by **CrewAI**, **OpenAI GPT-4o**, and **DALL-E 3**. It automates the conversion of content into accessible formats:

### Image → Audio
Generates **brief**, **standard**, and **detailed** image descriptions and automatically produces audio narration with proper pacing and emphasis markers.

### Text → Sign Language (ASL)
Converts English sentences into ASL format, including:
- ASL gloss notation (sign sequence)
- Individual sign descriptions
- Facial expressions requirements
- Spatial/directional cues
- Non-manual markers

### Complex Text → Visual Diagrams
Transforms technical or complex text into:
- Concept breakdowns
- Relationship mapping
- Structured flowchart specifications
- DALL-E generated visual diagrams

**All three pipelines are fully functional** (validated using `demo.py`).

---

## Features

### Core Functionalities
- Three complete accessibility pipelines
- Multi-detail image descriptions (brief/standard/detailed)
- ASL interpretation with grammar transformations
- Visual summarization and diagram generation
- TTS audio generation with proper pacing
- Consistent JSON output structures
- Automated evaluation and batch testing

### Technical Features
- **CrewAI** multi-agent orchestration
- **GPT-4o** for vision and text understanding
- **DALL-E 3** for diagram generation
- **Flask** web interface
- Readability, diversity, and semantic scoring
- Evaluation summaries with metrics

---

## System Architecture

### Multi-Agent Workflow

```
              Content Accessibility Analyzer
                           │
    ┌──────────────────────┼────────────────────────┐
    │                      │                        │
Image Description     Sign Language          Visual Simplifier
    Agent                 Agent                   Agent
    │                      │                        │
    └───────────┬──────────┴───────────┬───────────┘
                │                      │
           Audio Producer        Diagram Generator
                │                      │
                └────────→ WCAG / QA Checker
```

Each pipeline independently triggers the required subset of agents for optimal performance.

---

## Installation

### 1. Clone Project
```bash
git clone https://github.com/yourusername/multimodal-accessibility-translator.git
cd multimodal-accessibility-translator
```

### 2. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate      # Windows → venv\Scripts\activate
```

### 3. Install Requirements
```bash
pip install -r requirements.txt
```

### 4. Download NLTK Data
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet'); nltk.download('punkt_tab')"
```

### 5. Set API Key
Create a `.env` file:
```bash
OPENAI_API_KEY=your_openai_api_key_here
```

---

## Running the System

### Run the Demo (validates all 3 modalities)
```bash
python demo.py
```

### Run Batch Tests
```bash
python run_batch_tests.py
```

### Generate Summary Report
```bash
python create_summary.py
```

### Run Web Application
```bash
python web_interface.py
```

---

## Pipelines & Usage Examples

### 1) Image → Audio Pipeline

```python
from accessibility_main import AccessibilityTranslator

translator = AccessibilityTranslator()

result = translator.image_to_audio_pipeline(
    "A golden retriever wearing sunglasses and a bandana.",
    detail_levels=["brief", "standard", "detailed"]
)

print(result["standard"])
```

**Output includes:**
- Brief / standard / detailed descriptions
- Audio file path (`.mp3`)
- Cleaned description (evaluation-ready)
- Pacing markers `[PAUSE]` and emphasis markers `[EMPHASIS: word]`

### 2️) Text → ASL Pipeline

```python
result = translator.text_to_sign_language_pipeline("Where is the library?")
print(result)
```

**Output includes:**
- **ASL Gloss** (LIBRARY WHERE)
- Description of each sign
- Facial expressions
- Non-manual markers
- Movement paths

### 3️) Complex Text → Visual Diagram Pipeline

```python
diagram = translator.text_to_visual_pipeline(
    "Photosynthesis is the process by which plants convert light energy into chemical energy."
)
```

**Output includes:**
- Concept extraction
- Relationship mapping
- Flowchart specification
- Labels and simplified text
- Color/shape recommendations
- DALL-E generated diagram image URL

---

## Evaluation Pipeline

This system includes automated evaluation tools:

### Batch Tests
```bash
python run_batch_tests.py
```

**Outputs saved to:**
- `results/test_results.json` - Full test data
- `results/clean_summary.json` - Cleaned metrics

### Summary Generation
```bash
python create_summary.py
```

**Displays:**
- Vocabulary size
- Lexical diversity
- Flesch-Kincaid grade level
- Reading ease scores
- Comparison across test cases

**Sample Output:**
```
| Test # | Input                          | Vocab Size | Reading Ease | Grade Level |
|--------|--------------------------------|------------|--------------|-------------|
| 1      | Golden retriever in park       | 65         | 62.34        | 8.2         |
| 2      | Classroom with students        | 72         | 66.83        | 7.5         |
```

---

## Web Application

The web app provides **three interactive tools**:

### 1. Image → Audio
- Upload an image
- Select detail level (brief/standard/detailed)
- Receive text description + downloadable audio

### 2. Text → ASL
- Enter English text
- Get ASL gloss + detailed signing instructions
- Includes facial expressions and spatial cues

### 3. Complex Text → Visual
- Enter complex concepts
- Receive DALL-E generated diagram
- Get structured explanation and labels

### 4. View Evaluation Results
Visit **/results** to see: ( you can find the hyper link below the title)
- Test case summaries
- Vocabulary and readability metrics
- Comparison tables

---

## Project Structure

```
multimodal-accessibility-translator/
├── accessibility_main.py        # Multi-agent pipelines (core system)
├── web_interface.py             # Flask web UI
├── evaluation_script.py         # Evaluation metrics (BLEU, METEOR, readability)
├── run_batch_tests.py           # Batch evaluation runner
├── create_summary.py            # Aggregated summary builder
├── demo.py                      # Quick demonstration script
├── requirements.txt             # Python dependencies
├── .env                         # API keys (not in git)
├── .env.example                 # Template for API keys
├── templates/
│   ├── index.html              # Main web interface
│   └── results.html            # Evaluation results page
├── outputs/                    # Generated audio files (.mp3)
├── results/                    # JSON evaluation results
│   ├── test_results.json
│   └── clean_summary.json
├── uploads/                    # User uploaded images
└── README.md                   # This file
```

---

## Evaluation Results

### Test Suite Performance (5 Test Cases)

| Metric | Average Value | Interpretation |
|--------|--------------|----------------|
| **Vocabulary Size** | 361 words | Rich, diverse descriptions |
| **Reading Ease** | 33.8/100 | Standard difficulty level |
| **Grade Level** | 13.4 | College-level reading |
| **Lexical Diversity** | 0.22 | Good vocabulary variety |

### Sample Test Case

**Input:** "A golden retriever playing with a ball in a sunny park"

**Brief Output:**
> "A joyful golden retriever energetically plays with a bright red ball in a sunny park, surrounded by lush green grass and scattered trees."

**Metrics:**
- Vocabulary: 65 unique words
- Reading Ease: 62.3 (Standard)
- Grade Level: 8.2

**Audio:** `outputs/description_brief.mp3` ✓

---

## Limitations & Future Work

### Current Implementation

#### Image-to-Audio 
- **Status:** Fully implemented
- **Output:** Multi-level descriptions + TTS audio
- **Compliance:** WCAG 2.1 Level AA

#### Text-to-Sign Language 
- **Status:** Text-based descriptions (not animated avatar)
- **Output:** ASL gloss, sign descriptions, facial expressions
- **Future:** 3D animated sign language avatar (requires specialized frameworks like JASigning or SignSpeech3D)
- **Rationale:** Current implementation demonstrates proper ASL grammar transformation and provides all information needed for human interpreters or future animation systems

#### Complex-Text-to-Visual 
- **Status:** Fully implemented
- **Output:** DALL-E generated diagrams + structured specifications
- **Compliance:** Follows accessibility guidelines for visual content

### Future Enhancements

-  Real-time ASL avatar animation
-  Multi-language support (Spanish, Mandarin, etc.)
-  Audio → text for deafblind accessibility
-  Benchmarking on COCO/VizWiz datasets
-  User profiles and preference learning
-  Mobile app version
-  Screen reader integration


## Dependencies

See `requirements.txt` for full list. Key dependencies:

```
openai>=1.0.0
crewai>=0.1.0
langchain-openai>=0.0.2
flask>=2.3.0
nltk>=3.8.0
textstat>=0.7.3
python-dotenv>=1.0.0
```

## Acknowledgments

- **OpenAI** for GPT-4o, DALL-E 3, and TTS APIs
- **CrewAI** for multi-agent orchestration framework
- **W3C** for Web Accessibility Initiative (WAI) guidelines
- **Accessibility communities** for guidance and feedback

---