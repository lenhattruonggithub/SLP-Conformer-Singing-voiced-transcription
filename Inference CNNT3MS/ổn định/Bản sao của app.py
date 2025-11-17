"""
Flask Web Application for Singing Voice Transcription
Chuyển giọng hát thành nốt nhạc và hiển thị sheet nhạc
"""
from flask import Flask, render_template, request, jsonify, send_file, send_from_directory
import os
import uuid
import json
from werkzeug.utils import secure_filename
import torch

# Import functions from web_SVT
try:
    from web_SVT import (
        transcribe_audio_file,
        transcribe_youtube,
        midi_to_sheet_music,
        INSTRUMENT_PROGRAMS
    )
except ImportError as e:
    print(f"❌ Error importing web_SVT: {e}")
    print("Please ensure web_SVT.py is in the same directory as app.py")
    raise

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'output'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size
app.config['SECRET_KEY'] = os.urandom(24)

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# Allowed audio extensions
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'm4a', 'flac', 'ogg', 'wma'}

# Default model path (user can change this)
DEFAULT_MODEL_PATH = 'CNNT3MS64_checkpoint_latest.pth'
# if not os.path.exists(DEFAULT_MODEL_PATH):
#     DEFAULT_MODEL_PATH = '../I chứa tạm/HT3MS_checkpoint_latest.pth'

# Device detection
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')


@app.route('/api/transcribe', methods=['POST'])
def transcribe():
    """API endpoint for transcription"""
    try:
        # Check if request is valid (form data or files)
        if not request.form and not request.files:
            return jsonify({'error': 'Invalid request format'}), 400
        
        # Get form data (can be empty if only files)
        data = request.form if request.form else {}
        
        # Get parameters
        source_type = data.get('source_type', 'file')  # 'file' or 'youtube'
        instrument = data.get('instrument', 'trumpet')
        model_path = data.get('model_path', DEFAULT_MODEL_PATH)
        
        # Validate model path
        if not os.path.exists(model_path):
            return jsonify({
                'error': 'Model not found',
                'message': f'Model file not found: {model_path}',
                'model_path': model_path
            }), 404
        
        try:
            batch_size = int(data.get('batch_size', 8))
        except (ValueError, TypeError):
            batch_size = 8
        
        # Generate unique session ID
        session_id = str(uuid.uuid4())
        output_dir = os.path.join(app.config['OUTPUT_FOLDER'], session_id)
        os.makedirs(output_dir, exist_ok=True)
        
        if source_type == 'file':
            # Handle file upload
            if 'audio_file' not in request.files:
                return jsonify({'error': 'No audio file provided'}), 400
            
            file = request.files['audio_file']
            if file.filename == '':
                return jsonify({'error': 'No file selected'}), 400
            
            if not allowed_file(file.filename):
                return jsonify({'error': 'Invalid file type. Allowed: ' + ', '.join(ALLOWED_EXTENSIONS)}), 400
            
            # Save uploaded file
            filename = secure_filename(file.filename)
            audio_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{session_id}_{filename}")
            file.save(audio_path)
            
            # Transcribe
            result = transcribe_audio_file(
                audio_path=audio_path,
                model_path=model_path,
                output_dir=output_dir,
                device=DEVICE,
                batch_size=batch_size,
                instrument=instrument
            )
            
            # Handle both old and new return format
            if len(result) == 4:
                notes, txt_path, midi_path, title = result
            else:
                notes, txt_path, midi_path = result
                title = os.path.splitext(os.path.basename(audio_path))[0]
            
        elif source_type == 'youtube':
            # Handle YouTube URL
            youtube_url = data.get('youtube_url', '')
            if not youtube_url:
                return jsonify({'error': 'No YouTube URL provided'}), 400
            
            # Transcribe
            result = transcribe_youtube(
                youtube_url=youtube_url,
                model_path=model_path,
                output_dir=output_dir,
                device=DEVICE,
                batch_size=batch_size,
                create_video=False,  # Don't create video for web
                instrument=instrument
            )
            
            # Handle return format (notes, txt_path, midi_path, video_path, title)
            if len(result) == 5:
                notes, txt_path, midi_path, _, title = result
            elif len(result) == 4:
                notes, txt_path, midi_path, _ = result
                title = None
            else:
                notes, txt_path, midi_path = result
                title = None
        else:
            return jsonify({'error': 'Invalid source type'}), 400
        
        # Convert MIDI to sheet music (MusicXML) with title
        musicxml_path = None
        try:
            musicxml_path = os.path.join(output_dir, 'sheet_music.musicxml')
            midi_to_sheet_music(midi_path, musicxml_path, format='musicxml', title=title)
        except Exception as e:
            print(f"⚠️ Warning: Could not convert to sheet music: {e}")
            import traceback
            traceback.print_exc()
            musicxml_path = None
        
        # Prepare response
        response = {
            'session_id': session_id,
            'total_notes': len(notes),
            'title': title if title else None,
            'notes': [
                {
                    'onset': float(note[0]),
                    'offset': float(note[1]),
                    'pitch': int(note[2]),
                    'note_value': int(note[3])
                }
                for note in notes[:100]  # Limit to first 100 notes for preview
            ],
            'files': {
                'midi': f'/api/download/{session_id}/transcription.mid',
                'txt': f'/api/download/{session_id}/transcription.txt',
                'musicxml': f'/api/download/{session_id}/sheet_music.musicxml' if musicxml_path else None
            }
        }
        
        response_obj = jsonify(response)
        response_obj.headers.add('Access-Control-Allow-Origin', '*')
        return response_obj
    
    except FileNotFoundError as e:
        import traceback
        traceback.print_exc()
        error_response = jsonify({
            'error': 'File not found',
            'message': str(e),
            'type': 'FileNotFoundError'
        })
        error_response.headers.add('Access-Control-Allow-Origin', '*')
        return error_response, 404
    except ValueError as e:
        import traceback
        traceback.print_exc()
        error_response = jsonify({
            'error': 'Invalid value',
            'message': str(e),
            'type': 'ValueError'
        })
        error_response.headers.add('Access-Control-Allow-Origin', '*')
        return error_response, 400
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        traceback.print_exc()
        print(f"❌ Error in transcribe endpoint: {error_trace}")
        error_response = jsonify({
            'error': 'Transcription failed',
            'message': str(e),
            'type': type(e).__name__,
            'traceback': error_trace if app.debug else None
        })
        error_response.headers.add('Access-Control-Allow-Origin', '*')
        return error_response, 500


@app.route('/api/download/<session_id>/<filename>')
def download_file(session_id, filename):
    """Download generated files"""
    try:
        file_dir = os.path.join(app.config['OUTPUT_FOLDER'], session_id)
        return send_from_directory(file_dir, filename, as_attachment=True)
    except Exception as e:
        return jsonify({'error': str(e)}), 404


@app.route('/api/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'ok',
        'device': DEVICE,
        'model_available': os.path.exists(DEFAULT_MODEL_PATH),
        'model_path': DEFAULT_MODEL_PATH
    })


# Error handlers to ensure JSON responses
@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors with JSON response"""
    return jsonify({'error': 'Not found', 'message': str(error)}), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors with JSON response"""
    import traceback
    traceback.print_exc()
    return jsonify({'error': 'Internal server error', 'message': str(error)}), 500


@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large errors with JSON response"""
    return jsonify({'error': 'File too large', 'message': 'Maximum file size is 500MB'}), 413


if __name__ == '__main__':
    print("=" * 70)
    print("🎵 Singing Voice Transcription Web Application")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Model path: {DEFAULT_MODEL_PATH}")
    print(f"Model available: {os.path.exists(DEFAULT_MODEL_PATH)}")
    print("=" * 70)
    print("Starting Flask server...")
    print("Open http://localhost:5000 in your browser")
    print("=" * 70)
    
    app.run(debug=True, host='0.0.0.0', port=5000)

