# accessibility_main.py
"""
A multi-agent system for converting content across accessibility modalities
"""

import os
from urllib import response
from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI
from typing import List, Dict, Optional
import json
from datetime import datetime
from dotenv import load_dotenv
from pathlib import Path
import openai


# Loading environment variables from .env file
load_dotenv()

# Initializing OpenAI model
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7
)

# ============================================================================
# AGENTS DEFINITION
# ============================================================================

class AccessibilityAgents:
    """Factory class for creating specialized accessibility agents"""
    
    @staticmethod
    def content_analyzer():
        """Analyzes input content and determines accessibility needs"""
        return Agent(
            role='Content Accessibility Analyzer',
            goal='Analyze input content and determine the best accessibility transformations needed',
            backstory="""You are an expert in accessibility standards (WCAG, WAI) 
            with deep knowledge of how different disabilities affect content consumption. 
            You analyze content to understand what accessibility transformations would be 
            most beneficial.""",
            verbose=True,
            llm=llm,
            allow_delegation=False
        )
    
    @staticmethod
    def visual_describer():
        """Creates detailed image descriptions for visually impaired users"""
        return Agent(
            role='Visual Content Describer',
            goal='Create clear, detailed, and contextually appropriate descriptions of visual content',
            backstory="""You are an expert in creating image descriptions following 
            W3C WAI guidelines. You understand how to provide brief, standard, and detailed 
            descriptions based on context. You focus on what's important and avoid unnecessary 
            details while ensuring visually impaired users get complete information.""",
            verbose=True,
            llm=llm,
            allow_delegation=False
        )
    
    @staticmethod
    def audio_producer():
        """Converts text descriptions to audio with proper narration"""
        return Agent(
            role='Audio Content Producer',
            goal='Convert text descriptions into natural-sounding audio narration scripts',
            backstory="""You are an audio production expert who understands pacing, 
            emphasis, and natural speech patterns. You prepare text for text-to-speech 
            conversion, adding appropriate pauses, emphasis markers, and ensuring 
            the narration will sound natural and easy to follow.""",
            verbose=True,
            llm=llm,
            allow_delegation=False
        )
    
    @staticmethod
    def sign_language_translator():
        """Translates text to ASL-compatible format"""
        return Agent(
            role='Sign Language Translation Specialist',
            goal='Convert English text into ASL (American Sign Language) grammar and structure',
            backstory="""You are an ASL expert who understands the grammatical 
            differences between English and ASL. You know that ASL has different word 
            order, no articles, uses facial expressions for grammar, and relies on 
            spatial relationships. You convert English text into proper ASL structure 
            and provide detailed sign sequence descriptions.""",
            verbose=True,
            llm=llm,
            allow_delegation=False
        )
    
    @staticmethod
    def visual_simplifier():
        """Creates visual representations of complex concepts"""
        return Agent(
            role='Visual Concept Simplifier',
            goal='Transform complex text into simplified visual concepts and diagram structures',
            backstory="""You are an expert in visual communication and instructional 
            design. You break down complex concepts into simple visual metaphors, 
            flowcharts, and diagrams. You understand how to use visual hierarchy, 
            color, and layout to make information more accessible for people with 
            cognitive disabilities or learning differences.""",
            verbose=True,
            llm=llm,
            allow_delegation=False
        )
    
    @staticmethod
    def quality_checker():
        """Validates accessibility compliance"""
        return Agent(
            role='Accessibility Quality Assurance Specialist',
            goal='Validate that all outputs meet accessibility standards and best practices',
            backstory="""You are an accessibility compliance expert familiar with 
            WCAG 2.1 Level AA standards, WAI guidelines, and accessibility best practices. 
            You review outputs to ensure they meet these standards and provide actionable 
            feedback for improvements.""",
            verbose=True,
            llm=llm,
            allow_delegation=False
        )


# ============================================================================
# TASKS DEFINITION
# ============================================================================

class AccessibilityTasks:
    """Factory class for creating accessibility tasks"""
    
    @staticmethod
    def analyze_content(agent: Agent, content: str, content_type: str) -> Task:
        """Task to analyze content and determine accessibility needs"""
        return Task(
            description=f"""Analyze the following {content_type} content and determine:
            1. What accessibility transformations would be most beneficial
            2. The complexity level of the content
            3. Key information that must be preserved in transformations
            4. Recommended detail levels for descriptions
            
            Content to analyze:
            {content}
            
            Provide a structured analysis with recommendations.""",
            agent=agent,
            expected_output="A detailed analysis of content accessibility needs with specific recommendations"
        )
    
    @staticmethod
    def create_image_description(agent: Agent, image_analysis: str, detail_level: str) -> Task:
        """Task to create image descriptions at specified detail level"""
        return Task(
            description=f"""Based on this image analysis:
            {image_analysis}
            
            Create a {detail_level} description following W3C WAI guidelines.
            
            Guidelines for {detail_level} description:
            - Brief (1-2 sentences): Essential information only
            - Standard (3-5 sentences): Main subjects, actions, and setting
            - Detailed (6+ sentences): Comprehensive description including colors, emotions, 
              background details, and contextual information
            
            Provide the description in a clear, natural language that would be helpful 
            for someone who cannot see the image.""",
            agent=agent,
            expected_output=f"A {detail_level} image description following accessibility guidelines"
        )
    
    @staticmethod
    def prepare_audio_narration(agent: Agent, description: str) -> Task:
        """Task to prepare text for audio narration"""
        return Task(
            description=f"""Prepare this description for text-to-speech conversion:
            {description}
            
            Your task:
            1. Adjust pacing by adding [PAUSE] markers where natural pauses should occur
            2. Add emphasis markers [EMPHASIS: word] for important terms
            3. Ensure the text flows naturally when spoken
            4. Break up long sentences if needed for better listening comprehension
            5. Add pronunciation guides [PRONOUNCE: word as "fuh-net-ik"] if needed
            
            Provide the enhanced narration script.""",
            agent=agent,
            expected_output="An audio-optimized narration script with pacing and emphasis markers"
        )
    
    @staticmethod
    def translate_to_asl(agent: Agent, text: str) -> Task:
        """Task to translate text to ASL format"""
        return Task(
            description=f"""Translate this English text into ASL (American Sign Language) format:
            {text}
            
            Requirements:
            1. Convert to ASL grammar (remove articles, adjust word order)
            2. Identify which signs to use (provide descriptions)
            3. Note required facial expressions for grammar (questions, negations, etc.)
            4. Indicate spatial references if needed
            5. Suggest appropriate non-manual markers
            
            Provide:
            - ASL gloss (the sign sequence in ASL order)
            - Description of each sign
            - Facial expression notes
            - Any spatial or directional information""",
            agent=agent,
            expected_output="ASL translation with gloss, sign descriptions, and performance notes"
        )
    
    @staticmethod
    def create_visual_diagram(agent: Agent, complex_text: str) -> Task:
        """Task to create visual diagram structure from complex text"""
        return Task(
            description=f"""Transform this complex text into a visual diagram structure:
            {complex_text}
            
            Your task:
            1. Extract the key concepts
            2. Identify relationships between concepts
            3. Determine the best visual format (flowchart, mind map, hierarchy, etc.)
            4. Create a detailed description of the visual structure
            5. Provide simplified labels and text for the diagram
            6. Suggest colors, shapes, and layout
            
            Provide a detailed specification that could be used to generate the actual visual.""",
            agent=agent,
            expected_output="A detailed visual diagram specification with structure, labels, and design notes"
        )
    
    @staticmethod
    def validate_accessibility(agent: Agent, outputs: Dict) -> Task:
        """Task to validate accessibility compliance"""
        return Task(
            description=f"""Review these accessibility outputs for compliance and quality:
            {json.dumps(outputs, indent=2)}
            
            Check against:
            1. WCAG 2.1 Level AA standards
            2. WAI guidelines for respective content types
            3. Clarity and completeness
            4. Appropriate detail level
            5. Natural language usage
            
            Provide:
            - Compliance assessment
            - Quality score (1-10) for each output
            - Specific improvement suggestions
            - Overall accessibility rating""",
            agent=agent,
            expected_output="A comprehensive accessibility compliance report with scores and recommendations"
        )


# ============================================================================
# MAIN SYSTEM ORCHESTRATION
# ============================================================================

class AccessibilityTranslator:
    """Main system for orchestrating accessibility translations"""
    
    def __init__(self):
        self.agents = AccessibilityAgents()
        self.tasks = AccessibilityTasks()
        self.results = {}
    
    def image_to_audio_pipeline(self, image_description: str, detail_levels: List[str] = None):
        """
        Complete pipeline for converting image descriptions to audio-ready content
        
        Args:
            image_description: Description or analysis of the image
            detail_levels: List of detail levels to generate (brief, standard, detailed)
        """
        if detail_levels is None:
            detail_levels = ['brief', 'standard', 'detailed']
        
        print("\n" + "="*80)
        print("IMAGE TO AUDIO DESCRIPTION PIPELINE")
        print("="*80 + "\n")
        
        # Create agents
        analyzer = self.agents.content_analyzer()
        describer = self.agents.visual_describer()
        audio_producer = self.agents.audio_producer()
        qa = self.agents.quality_checker()
        
        results = {}
        
        for level in detail_levels:
            print(f"\n--- Processing {level.upper()} description ---\n")
            
            # Create tasks
            analyze_task = self.tasks.analyze_content(
                analyzer, 
                image_description, 
                "image"
            )
            
            describe_task = self.tasks.create_image_description(
                describer,
                image_description,
                level
            )
            
            audio_task = self.tasks.prepare_audio_narration(
                audio_producer,
                f"{{description from previous task for {level} level}}"
            )
            
            # Creat crew
            crew = Crew(
                agents=[analyzer, describer, audio_producer],
                tasks=[analyze_task, describe_task, audio_task],
                process=Process.sequential,
                verbose=True
            )
            
            # Execute
            result = crew.kickoff()
            if hasattr(result, "raw"):
                narration_script = result.raw
            else:
                narration_script = str(result)

            # Cleaning the text for TTS (remove markers)
            clean_text = (
                narration_script
                .replace('[PAUSE]', ' ')
                .replace('[EMPHASIS:', '')
                .replace('[PRONOUNCE:', '')
                .replace(']', '')
            )

            # Generating audio with OpenAI TTS
            client = openai.OpenAI()
            audio_response = client.audio.speech.create(
                model="tts-1",      # keep this as Claude suggested
                voice="alloy",
                input=clean_text
            )

            # Saving audio file
            output_dir = Path("outputs")
            output_dir.mkdir(exist_ok=True)
            audio_path = output_dir / f"description_{level}.mp3"
            with client.audio.speech.with_streaming_response.create(
                model="tts-1",
                voice="alloy",
                input=clean_text,
            ) as response:
                response.stream_to_file(str(audio_path))
            print(f"Audio saved to: {audio_path}")
            
            results[level] = {
                "crew_result": result,
                "audio_path": str(audio_path)
            }
            
            print(f"\n{level.upper()} Description Generated:")
            print("-" * 60)
            print(result)
            print("\n")
        
        self.results['image_to_audio'] = results
        return results
    
    def text_to_sign_language_pipeline(self, text: str):
        """
        Pipeline for converting text to sign language instructions
        
        Args:
            text: Text to convert to sign language
        """
        print("\n" + "="*80)
        print("TEXT TO SIGN LANGUAGE PIPELINE")
        print("="*80 + "\n")
        
        # Creating agents
        analyzer = self.agents.content_analyzer()
        translator = self.agents.sign_language_translator()
        qa = self.agents.quality_checker()
        
        # Creating tasks
        analyze_task = self.tasks.analyze_content(analyzer, text, "text for sign language")
        translate_task = self.tasks.translate_to_asl(translator, text)
        
        # Creating crew
        crew = Crew(
            agents=[analyzer, translator],
            tasks=[analyze_task, translate_task],
            process=Process.sequential,
            verbose=True
        )
        
        result = crew.kickoff()
        
        print("\nSign Language Translation Generated:")
        print("-" * 60)
        print(result)
        print("\n")
        
        self.results['text_to_sign'] = result
        return result
    
    def text_to_visual_pipeline(self, complex_text: str):
        """
        Pipeline for converting complex text to visual diagrams
        
        Args:
            complex_text: Complex text to visualize
        """
        print("\n" + "="*80)
        print("COMPLEX TEXT TO VISUAL PIPELINE")
        print("="*80 + "\n")
        
        # Create agents
        analyzer = self.agents.content_analyzer()
        simplifier = self.agents.visual_simplifier()
        qa = self.agents.quality_checker()
        
        # Create tasks
        analyze_task = self.tasks.analyze_content(analyzer, complex_text, "complex text")
        visualize_task = self.tasks.create_visual_diagram(simplifier, complex_text)
        
        # Create crew
        crew = Crew(
            agents=[analyzer, simplifier],
            tasks=[analyze_task, visualize_task],
            process=Process.sequential,
            verbose=True
        )
        
        # Execute
        result = crew.kickoff()
        
        print("\nVisual Diagram Specification Generated:")
        print("-" * 60)
        print(result)
        print("\n")
        
        self.results['text_to_visual'] = result
        return result
    
    def get_quality_report(self):
        """Generate quality assessment for all outputs"""
        if not self.results:
            return "No results to evaluate yet."
        
        qa = self.agents.quality_checker()
        validate_task = self.tasks.validate_accessibility(qa, self.results)
        
        crew = Crew(
            agents=[qa],
            tasks=[validate_task],
            process=Process.sequential,
            verbose=True
        )
        
        report = crew.kickoff()
        return report


if __name__ == "__main__":
    print("""
    ╔══════════════════════════════════════════════════════════════════╗
    ║        MULTIMODAL ACCESSIBILITY TRANSLATOR SYSTEM                ║
    ║                                                                  ║
    ║  A multi-agent system for making content accessible across       ║
    ║  different modalities (visual, hearing, cognitive)               ║
    ╚══════════════════════════════════════════════════════════════════╝
    
    To use this system:
    
    1. Set your OpenAI API key:
       export OPENAI_API_KEY='your-key-here'
    
    2. Install dependencies:
       pip install crewai langchain-openai openai
    
    3. Use the pipelines:
       - image_to_audio_pipeline(): Convert images to audio descriptions
       - text_to_sign_language_pipeline(): Convert text to ASL
       - text_to_visual_pipeline(): Convert complex text to visuals
    """)
    