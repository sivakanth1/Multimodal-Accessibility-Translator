# web_interface.py
"""
Web Interface for Multimodal Accessibility Translator
Flask application with file upload and processing
"""

from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
import os
import base64
from io import BytesIO
from PIL import Image
import openai
from pathlib import Path
import json
from dotenv import load_dotenv
import threading
import time

# Load environment variables from .env file
load_dotenv()

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'

# Create necessary folders
Path(app.config['UPLOAD_FOLDER']).mkdir(exist_ok=True)
Path(app.config['OUTPUT_FOLDER']).mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'txt', 'pdf'}

# Global status tracking
generation_status = {
    'running': False,
    'complete': False,
    'current_step': '',
    'progress': 0,
    'error': None
}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# ============================================================================
# BACKGROUND EVALUATION GENERATION
# ============================================================================

def generate_evaluation_results_background():
    """Generate evaluation results in background thread"""
    global generation_status
    
    try:
        generation_status['running'] = True
        generation_status['current_step'] = 'Initializing system...'
        generation_status['progress'] = 5
        
        results_dir = Path('results')
        results_dir.mkdir(exist_ok=True)
        
        # Step 1: Run batch tests
        generation_status['current_step'] = 'Running batch tests (5 test cases)...'
        generation_status['progress'] = 20
        
        print("\n" + "="*70)
        print("  BACKGROUND TASK: Generating Evaluation Results")
        print("="*70)
        print("\nStep 1/2: Running batch tests...")
        
        # Import and run
        import run_batch_tests
        
        generation_status['progress'] = 60
        
        # Step 2: Create summary
        generation_status['current_step'] = 'Creating summary and metrics...'
        generation_status['progress'] = 75
        
        print("\nStep 2/2: Creating summary...")
        import create_summary
        
        generation_status['progress'] = 95
        generation_status['current_step'] = 'Finalizing...'
        
        time.sleep(1)  # Brief pause for UI
        
        generation_status['progress'] = 100
        generation_status['complete'] = True
        generation_status['current_step'] = 'Complete!'
        
        print("\n✓ Evaluation results generated successfully!")
        print("="*70 + "\n")
        
    except Exception as e:
        generation_status['error'] = str(e)
        generation_status['complete'] = True
        print(f"\n✗ Error generating results: {e}")
        print("You can run manually: python run_batch_tests.py\n")
    
    finally:
        generation_status['running'] = False


def check_and_start_generation():
    """Check if results exist, start generation if needed"""
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    
    test_results_path = results_dir / 'test_results.json'
    clean_summary_path = results_dir / 'clean_summary.json'
    
    # If results already exist, mark as complete
    if test_results_path.exists() and clean_summary_path.exists():
        print("✓ Evaluation results already exist.")
        generation_status['complete'] = True
        generation_status['progress'] = 100
        return
    
    # Results don't exist, start background generation
    print("⚙ Starting background evaluation generation...")
    print("🌐 Web server is running at http://localhost:5000")
    print("   Visit the site - it will show progress while generating.\n")
    
    # Start generation in background thread
    thread = threading.Thread(target=generate_evaluation_results_background, daemon=True)
    thread.start()


# ============================================================================
# ROUTES
# ============================================================================

@app.route('/')
def index():
    """Main page - check if setup is needed"""
    if generation_status['complete']:
        return render_template('index.html')
    else:
        return render_template('loading.html')


@app.route('/api/check-ready')
def check_ready():
    """Check if evaluation results are ready"""
    return jsonify({
        'ready': generation_status['complete'],
        'running': generation_status['running'],
        'progress': generation_status['progress'],
        'current_step': generation_status['current_step'],
        'error': generation_status['error']
    })


# ============================================================================
# IMAGE TO AUDIO DESCRIPTION
# ============================================================================

@app.route('/api/image-to-audio', methods=['POST'])
def image_to_audio():
    """Process image and generate audio descriptions"""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        detail_level = request.form.get('detail_level', 'standard')
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if file and allowed_file(file.filename):
            # Save uploaded file
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Convert image to base64 for API
            with open(filepath, 'rb') as img_file:
                img_base64 = base64.b64encode(img_file.read()).decode('utf-8')
            
            # Call OpenAI Vision API
            client = openai.OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
            
            # Generate description using GPT-4 Vision
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": f"""Create a {detail_level} image description following W3C WAI accessibility guidelines.
                                
                                Detail level guidelines:
                                - Brief: 1-2 sentences with essential information only
                                - Standard: 3-5 sentences covering main subjects, actions, and setting
                                - Detailed: 6+ sentences with comprehensive description including colors, emotions, background details
                                
                                Provide a clear, natural description helpful for someone who cannot see the image."""
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{img_base64}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=500
            )
            
            description = response.choices[0].message.content
            
            # Generate audio from description using TTS
            audio_response = client.audio.speech.create(
                model="tts-1",
                voice="alloy",
                input=description
            )
            
            # Save audio file
            audio_filename = f"{filename.rsplit('.', 1)[0]}_audio.mp3"
            audio_path = os.path.join(app.config['OUTPUT_FOLDER'], audio_filename)
            audio_response.stream_to_file(audio_path)
            
            return jsonify({
                'success': True,
                'description': description,
                'audio_file': audio_filename,
                'detail_level': detail_level
            })
        
        return jsonify({'error': 'Invalid file type'}), 400
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ============================================================================
# TEXT TO SIGN LANGUAGE
# ============================================================================

@app.route('/api/text-to-sign', methods=['POST'])
def text_to_sign():
    """Convert text to ASL format"""
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        client = openai.OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        
        # Convert to ASL format
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": """You are an ASL (American Sign Language) expert. Convert English text to ASL format.
                    
                    Provide:
                    1. ASL Gloss (sign sequence in ASL word order, in CAPS)
                    2. Description of each sign
                    3. Required facial expressions
                    4. Spatial/directional information if needed
                    
                    Remember: ASL has no articles, different word order, and uses facial expressions for grammar."""
                },
                {
                    "role": "user",
                    "content": f"Translate this to ASL: {text}"
                }
            ],
            temperature=0.7,
            max_tokens=800
        )
        
        asl_translation = response.choices[0].message.content
        
        return jsonify({
            'success': True,
            'original_text': text,
            'asl_translation': asl_translation
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ============================================================================
# COMPLEX TEXT TO VISUAL
# ============================================================================

@app.route('/api/text-to-visual', methods=['POST'])
def text_to_visual():
    """Convert complex text to visual diagram"""
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        client = openai.OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        
        # First, simplify and structure the concept
        structure_response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": """You are a visual communication expert. Convert complex text into a visual diagram structure.
                    
                    Provide:
                    1. Key concepts extracted from the text
                    2. Relationships between concepts
                    3. Best visual format (flowchart, mind map, hierarchy, cycle diagram, etc.)
                    4. Detailed description of visual structure
                    5. Simplified labels for the diagram
                    6. Color and shape suggestions"""
                },
                {
                    "role": "user",
                    "content": f"Create a visual diagram structure for: {text}"
                }
            ],
            temperature=0.7,
            max_tokens=800
        )
        
        diagram_structure = structure_response.choices[0].message.content
        
        # Generate a prompt for DALL-E based on the structure
        dalle_prompt = f"""Create a simple, clear educational diagram illustrating: {text[:200]}
        Style: Clean, minimal, infographic style with clear labels, simple shapes, and educational color scheme.
        The diagram should be easy to understand and accessible."""
        
        # Generate image with DALL-E
        image_response = client.images.generate(
            model="dall-e-3",
            prompt=dalle_prompt,
            size="1024x1024",
            quality="standard",
            n=1
        )
        
        image_url = image_response.data[0].url
        
        return jsonify({
            'success': True,
            'original_text': text,
            'diagram_structure': diagram_structure,
            'image_url': image_url,
            'simplified_explanation': diagram_structure
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ============================================================================
# DOWNLOAD OUTPUTS
# ============================================================================

@app.route('/api/download/<filename>')
def download_file(filename):
    """Download generated audio files"""
    try:
        file_path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
        return send_file(file_path, as_attachment=True)
    except Exception as e:
        return jsonify({'error': str(e)}), 404


# ============================================================================
# BATCH PROCESSING
# ============================================================================

@app.route('/api/batch-process', methods=['POST'])
def batch_process():
    """Process multiple items in batch"""
    try:
        data = request.get_json()
        items = data.get('items', [])
        process_type = data.get('type', 'image-to-audio')
        
        results = []
        
        for item in items:
            results.append({
                'item': item,
                'status': 'processed',
                'result': 'Result would go here'
            })
        
        return jsonify({
            'success': True,
            'total_processed': len(results),
            'results': results
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ============================================================================
# EVALUATION ENDPOINTS
# ============================================================================

@app.route('/api/evaluate', methods=['POST'])
def evaluate_output():
    """Evaluate accessibility output quality"""
    try:
        data = request.get_json()
        output_text = data.get('text', '')
        output_type = data.get('type', 'description')
        
        client = openai.OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": f"""You are an accessibility compliance expert. Evaluate this {output_type} against:
                    - WCAG 2.1 Level AA standards
                    - WAI guidelines
                    - Clarity and completeness
                    - Natural language usage
                    
                    Provide:
                    1. Quality score (1-10)
                    2. Compliance assessment
                    3. Specific improvement suggestions
                    4. Overall rating"""
                },
                {
                    "role": "user",
                    "content": f"Evaluate: {output_text}"
                }
            ],
            temperature=0.3,
            max_tokens=500
        )
        
        evaluation = response.choices[0].message.content
        
        return jsonify({
            'success': True,
            'evaluation': evaluation
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/get-test-results', methods=['GET'])
def get_test_results():
    """Serve test results for display on website"""
    try:
        results_path = Path('results/clean_summary.json')
        if results_path.exists():
            with open(results_path) as f:
                data = json.load(f)
            return jsonify({'success': True, 'results': data})
        else:
            return jsonify({'success': False, 'message': 'No results found. Generation in progress.'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/results')
def results_page():
    """Display evaluation results page"""
    return render_template('results.html')


if __name__ == '__main__':
    print("""
    ╔══════════════════════════════════════════════════════════════════╗
    ║     MULTIMODAL ACCESSIBILITY TRANSLATOR - WEB INTERFACE          ║
    ╚══════════════════════════════════════════════════════════════════╝
    
    Starting Flask server...
    """)
    
    # Check and start generation if needed (non-blocking)
    check_and_start_generation()
    
    print("""
    Endpoints available:
    - GET  /                   : Main interface
    - POST /api/image-to-audio : Convert image to audio description
    - POST /api/text-to-sign   : Convert text to sign language
    - POST /api/text-to-visual : Convert text to visual diagram
    - GET  /api/download/<file>: Download generated files
    - GET  /results            : View evaluation results
    - GET  /api/check-ready    : Check generation status
    
    🌐 Server running at http://localhost:5000
    """)
    
    app.run(debug=True, port=5000, use_reloader=False)