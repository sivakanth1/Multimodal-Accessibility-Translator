# evaluation_script.py
"""
Evaluation Scripts for Multimodal Accessibility Translator
Includes metrics for image descriptions, sign language, and visual diagrams
"""

import json
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from textstat import flesch_kincaid_grade, flesch_reading_ease
import numpy as np
from typing import List, Dict
import openai
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('wordnet', quiet=True)
except:
    pass


class ImageDescriptionEvaluator:
    """Evaluate image description quality"""
    
    def __init__(self):
        self.smoothing = SmoothingFunction()
    
    def calculate_bleu(self, reference: str, candidate: str) -> float:
        """
        Calculate BLEU score between reference and candidate descriptions
        
        Args:
            reference: Human-written reference description
            candidate: AI-generated description
            
        Returns:
            BLEU score (0-1)
        """
        reference_tokens = nltk.word_tokenize(reference.lower())
        candidate_tokens = nltk.word_tokenize(candidate.lower())
        
        score = sentence_bleu(
            [reference_tokens], 
            candidate_tokens,
            smoothing_function=self.smoothing.method1
        )
        return score
    
    def calculate_meteor(self, reference: str, candidate: str) -> float:
        """Calculate METEOR score"""
        reference_tokens = nltk.word_tokenize(reference.lower())
        candidate_tokens = nltk.word_tokenize(candidate.lower())
        
        score = meteor_score([reference_tokens], candidate_tokens)
        return score
    
    def diversity_metrics(self, description: str) -> Dict:
        """
        Calculate diversity metrics for description
        
        Returns:
            - vocabulary_size: Number of unique words
            - lexical_diversity: Type-token ratio
            - avg_word_length: Average word length
        """
        tokens = nltk.word_tokenize(description.lower())
        unique_tokens = set(tokens)
        
        return {
            'vocabulary_size': len(unique_tokens),
            'lexical_diversity': len(unique_tokens) / len(tokens) if tokens else 0,
            'avg_word_length': np.mean([len(word) for word in tokens]) if tokens else 0,
            'total_words': len(tokens)
        }
    
    def readability_metrics(self, description: str) -> Dict:
        """Calculate readability metrics"""
        return {
            'flesch_kincaid_grade': flesch_kincaid_grade(description),
            'flesch_reading_ease': flesch_reading_ease(description)
        }
    
    def evaluate_description(self, 
                           generated: str, 
                           reference: str = None) -> Dict:
        """
        Comprehensive evaluation of a description
        
        Args:
            generated: AI-generated description
            reference: Optional human reference for comparison
            
        Returns:
            Dictionary with all metrics
        """
        results = {
            'generated_description': generated,
            'diversity': self.diversity_metrics(generated),
            'readability': self.readability_metrics(generated)
        }
        
        if reference:
            results['bleu_score'] = self.calculate_bleu(reference, generated)
            results['meteor_score'] = self.calculate_meteor(reference, generated)
            results['reference_description'] = reference
        
        return results


class SignLanguageEvaluator:
    """Evaluate sign language translation quality"""
    
    def __init__(self):
        self.client = openai.OpenAI()
    
    def evaluate_asl_grammar(self, original_english: str, asl_output: str) -> Dict:
        """
        Use LLM to evaluate ASL grammar correctness
        
        Args:
            original_english: Original English text
            asl_output: Generated ASL translation
            
        Returns:
            Evaluation metrics
        """
        evaluation_prompt = f"""You are an ASL expert. Evaluate this ASL translation:

Original English: {original_english}

ASL Output:
{asl_output}

Evaluate on a scale of 1-10:
1. Grammar correctness (proper ASL word order, no articles)
2. Completeness (all meaning preserved)
3. Appropriate use of non-manual markers
4. Clarity of sign descriptions

Provide scores and brief explanations in JSON format:
{{
    "grammar_score": X,
    "grammar_explanation": "...",
    "completeness_score": X,
    "completeness_explanation": "...",
    "non_manual_markers_score": X,
    "non_manual_explanation": "...",
    "clarity_score": X,
    "clarity_explanation": "...",
    "overall_score": X,
    "overall_feedback": "..."
}}"""
        
        response = self.client.chat.completions.create(
           # model="gpt-4o-mini",
            model = "gpt-4o",
            messages=[{"role": "user", "content": evaluation_prompt}],
            temperature=0.3
        )
        
        try:
            evaluation = json.loads(response.choices[0].message.content)
            return evaluation
        except:
            return {"error": "Could not parse evaluation"}
    
    def check_asl_features(self, asl_output: str) -> Dict:
        """
        Check for presence of key ASL features
        
        Returns:
            Dictionary of feature presence
        """
        features = {
            'has_gloss': 'GLOSS' in asl_output.upper() or asl_output.isupper(),
            'mentions_facial_expressions': any(word in asl_output.lower() 
                for word in ['facial', 'expression', 'eyebrows', 'face']),
            'mentions_spatial': any(word in asl_output.lower() 
                for word in ['spatial', 'location', 'space', 'direction']),
            'has_sign_descriptions': 'sign' in asl_output.lower(),
            'word_count': len(asl_output.split())
        }
        return features


class VisualDiagramEvaluator:
    """Evaluate visual diagram and simplification quality"""
    
    def readability_improvement(self, 
                               original_text: str, 
                               simplified_text: str) -> Dict:
        """
        Measure readability improvement from original to simplified
        
        Returns:
            Comparison of readability metrics
        """
        original_fk = flesch_kincaid_grade(original_text)
        simplified_fk = flesch_kincaid_grade(simplified_text)
        
        original_fre = flesch_reading_ease(original_text)
        simplified_fre = flesch_reading_ease(simplified_text)
        
        return {
            'original_flesch_kincaid': original_fk,
            'simplified_flesch_kincaid': simplified_fk,
            'grade_level_improvement': original_fk - simplified_fk,
            'original_reading_ease': original_fre,
            'simplified_reading_ease': simplified_fre,
            'ease_improvement': simplified_fre - original_fre,
            'is_simpler': simplified_fk < original_fk
        }
    
    def concept_coverage(self, 
                        original_text: str, 
                        diagram_description: str) -> Dict:
        """
        Check if key concepts from original are covered in diagram
        
        Uses LLM to analyze concept coverage
        """
        client = openai.OpenAI()
        
        prompt = f"""Extract key concepts from this text and check if they're covered in the diagram description.

Original text:
{original_text}

Diagram description:
{diagram_description}

Provide analysis in JSON:
{{
    "key_concepts": ["concept1", "concept2", ...],
    "covered_concepts": ["concept1", ...],
    "missing_concepts": ["concept2", ...],
    "coverage_percentage": X,
    "analysis": "..."
}}"""
        
        response = client.chat.completions.create(
            #model="gpt-4o-mini",
            model = "gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        
        try:
            analysis = json.loads(response.choices[0].message.content)
            return analysis
        except:
            return {"error": "Could not parse analysis"}


class ComprehensiveEvaluator:
    """Run complete evaluation suite"""
    
    def __init__(self):
        self.image_eval = ImageDescriptionEvaluator()
        self.sign_eval = SignLanguageEvaluator()
        self.visual_eval = VisualDiagramEvaluator()
    
    def evaluate_all(self, results: Dict) -> Dict:
        """
        Evaluate all outputs from the accessibility translator
        
        Args:
            results: Dictionary containing outputs from all modalities
            
        Returns:
            Complete evaluation report
        """
        report = {
            'timestamp': nltk.corpus.stopwords.words('english')[0],  # Dummy timestamp
            'evaluations': {}
        }
        
        # Evaluate image descriptions
        if 'image_to_audio' in results:
            report['evaluations']['image_descriptions'] = {}
            for level, desc in results['image_to_audio'].items():
                eval_result = self.image_eval.evaluate_description(str(desc))
                report['evaluations']['image_descriptions'][level] = eval_result
        
        # Evaluate sign language
        if 'text_to_sign' in results:
            original = results.get('original_text', '')
            asl_output = str(results['text_to_sign'])
            
            report['evaluations']['sign_language'] = {
                'grammar_evaluation': self.sign_eval.evaluate_asl_grammar(
                    original, asl_output
                ),
                'feature_check': self.sign_eval.check_asl_features(asl_output)
            }
        
        # Evaluate visual diagrams
        if 'text_to_visual' in results:
            original = results.get('original_text', '')
            diagram = str(results['text_to_visual'])
            
            report['evaluations']['visual_diagram'] = {
                'concept_coverage': self.visual_eval.concept_coverage(
                    original, diagram
                )
            }
        
        return report
    
    def save_report(self, report: Dict, filepath: str):
        """Save evaluation report to file"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)
        print(f"Evaluation report saved to {filepath}")


# ============================================================================
# DATASET EVALUATION FUNCTIONS
# ============================================================================

def evaluate_on_coco_sample(translator, coco_data: List[Dict]) -> Dict:
    """
    Evaluate image descriptions on COCO dataset samples
    
    Args:
        translator: AccessibilityTranslator instance
        coco_data: List of COCO image data with captions
        
    Returns:
        Evaluation results
    """
    evaluator = ImageDescriptionEvaluator()
    results = []
    
    for item in coco_data[:10]:  # Evaluate on first 10 samples
        # Get reference caption
        reference = item['captions'][0]  # Use first human caption as reference
        
        # Generate description (simulated - in real use, pass actual image)
        # generated = translator.image_to_audio_pipeline(item['image_description'])
        
        # For now, evaluate with dummy data
        evaluation = evaluator.evaluate_description(
            generated=reference,  # Would be generated description
            reference=reference
        )
        
        results.append({
            'image_id': item.get('id', 'unknown'),
            'evaluation': evaluation
        })
    
    return {
        'dataset': 'COCO',
        'samples_evaluated': len(results),
        'results': results,
        'average_bleu': np.mean([r['evaluation'].get('bleu_score', 0) 
                                 for r in results if 'bleu_score' in r['evaluation']])
    }


def evaluate_sign_language_accuracy(translator, wlasl_samples: List[Dict]) -> Dict:
    """
    Evaluate sign language translations on WLASL samples
    
    Args:
        translator: AccessibilityTranslator instance
        wlasl_samples: List of WLASL word-video pairs
        
    Returns:
        Evaluation results
    """
    evaluator = SignLanguageEvaluator()
    results = []
    
    for sample in wlasl_samples[:5]:  # Evaluate on first 5 samples
        word = sample['word']
        
        # Generate ASL translation
        # asl_output = translator.text_to_sign_language_pipeline(word)
        
        # Evaluate features
        features = evaluator.check_asl_features(word)  # Would be asl_output
        
        results.append({
            'word': word,
            'features': features
        })
    
    return {
        'dataset': 'WLASL',
        'samples_evaluated': len(results),
        'results': results
    }


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

def run_evaluation_example():
    """Example of how to run evaluations"""
    
    print("="*80)
    print("MULTIMODAL ACCESSIBILITY TRANSLATOR - EVALUATION SUITE")
    print("="*80)
    
    # Initialize evaluators
    evaluator = ComprehensiveEvaluator()
    
    # Example results (would come from actual system)
    sample_results = {
        'image_to_audio': {
            'brief': "A golden retriever playing in a park.",
            'standard': "A golden retriever with light-colored fur is running through a grassy park on a sunny day. The dog appears happy with its tongue out.",
            'detailed': "A golden retriever with light-colored fur is running through a grassy park on a sunny day. The dog's tongue is out, appearing happy. In the background, there are several oak trees and a clear blue sky with scattered white clouds."
        },
        'original_text': "Hello, my name is Sarah.",
        'text_to_sign': """ASL GLOSS: HELLO MY NAME S-A-R-A-H
        
Sign descriptions:
- HELLO: Wave hand near face
- MY: Pat chest with flat hand
- NAME: Tap H-hands together twice
- S-A-R-A-H: Fingerspell each letter

Facial expressions: Friendly, slight smile. Make eye contact.
Spatial info: None required for this sentence."""
    }
    
    # Run evaluation
    print("\nRunning comprehensive evaluation...")
    report = evaluator.evaluate_all(sample_results)
    
    # Print report
    print("\n" + "="*80)
    print("EVALUATION REPORT")
    print("="*80)
    print(json.dumps(report, indent=2))
    
    # Save report
    evaluator.save_report(report, 'evaluation_results/sample_report.json')
    
    # Image description specific evaluation
    print("\n" + "="*80)
    print("IMAGE DESCRIPTION DETAILED METRICS")
    print("="*80)
    
    img_eval = ImageDescriptionEvaluator()
    detailed_desc = sample_results['image_to_audio']['detailed']
    
    diversity = img_eval.diversity_metrics(detailed_desc)
    readability = img_eval.readability_metrics(detailed_desc)
    
    print(f"\nDiversity Metrics:")
    print(f"  Vocabulary Size: {diversity['vocabulary_size']}")
    print(f"  Lexical Diversity: {diversity['lexical_diversity']:.3f}")
    print(f"  Average Word Length: {diversity['avg_word_length']:.2f}")
    
    print(f"\nReadability Metrics:")
    print(f"  Flesch-Kincaid Grade: {readability['flesch_kincaid_grade']:.2f}")
    print(f"  Reading Ease: {readability['flesch_reading_ease']:.2f}")
    
    print("\n" + "="*80)
    print("Evaluation complete!")
    print("="*80)


if __name__ == "__main__":
    print("""
    ╔══════════════════════════════════════════════════════════════════╗
    ║   MULTIMODAL ACCESSIBILITY TRANSLATOR - EVALUATION SYSTEM        ║
    ╚══════════════════════════════════════════════════════════════════╝
    
    This module provides comprehensive evaluation metrics for:
    
    1. Image Descriptions:
       - BLEU and METEOR scores
       - Diversity metrics (vocabulary, lexical diversity)
       - Readability scores (Flesch-Kincaid, Reading Ease)
    
    2. Sign Language Translations:
       - ASL grammar correctness
       - Feature presence (facial expressions, spatial info)
       - Completeness evaluation
    
    3. Visual Diagrams:
       - Readability improvement
       - Concept coverage analysis
       - Simplification effectiveness
    
    Usage:
        evaluator = ComprehensiveEvaluator()
        report = evaluator.evaluate_all(results)
        evaluator.save_report(report, 'path/to/report.json')
    """)
    
    # Uncomment to run example
    # run_evaluation_example()