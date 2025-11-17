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


# ===== MUSICXML TO PDF =====
def musicxml_to_pdf(musicxml_path, output_pdf_path):
    """
    Convert MusicXML to PDF using MuseScore or LilyPond
    
    Args:
        musicxml_path: Path to MusicXML file
        output_pdf_path: Path to output PDF file
    
    Returns:
        output_pdf_path: Path to generated PDF file (or None if failed)
    """
    import subprocess
    
    print(f"\n📄 Converting MusicXML to PDF...")
    
    # Method 1: Try MuseScore (best quality)
    musescore_paths = [
        'musescore',  # Linux/Mac (if in PATH)
        'MuseScore',  # Windows (if in PATH)
        'mscore',     # Alternative name
        'MuseScore.exe',  # Windows executable
        'C:\\Program Files\\MuseScore 4\\bin\\MuseScore.exe',
        'C:\\Program Files\\MuseScore 3\\bin\\MuseScore.exe',
        'C:\\Program Files (x86)\\MuseScore 4\\bin\\MuseScore.exe',
        'C:\\Program Files (x86)\\MuseScore 3\\bin\\MuseScore.exe',
        os.path.expanduser('~\\AppData\\Local\\Programs\\MuseScore\\MuseScore.exe'),
    ]
    
    musescore_exe = None
    for path in musescore_paths:
        try:
            if os.path.exists(path) or path in ['musescore', 'MuseScore', 'mscore']:
                result = subprocess.run([path, '--version'], capture_output=True, text=True, timeout=5)
                if result.returncode == 0:
                    musescore_exe = path
                    print(f"   Found MuseScore at: {path}")
                    break
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
        except Exception:
            continue
    
    if musescore_exe:
        try:
            print("   Using MuseScore to convert to PDF...")
            # MuseScore command: musescore input.musicxml -o output.pdf
            # Note: MuseScore 4 uses different syntax, try both
            # Try different command formats for MuseScore
            # MuseScore 3: musescore input.musicxml -o output.pdf
            # MuseScore 4: musescore input.musicxml --export-to output.pdf
            # Also try without extension (MuseScore adds .pdf automatically)
            pdf_base = output_pdf_path.replace('.pdf', '')
            commands = [
                # MuseScore 4 format
                [musescore_exe, musicxml_path, '--export-to', pdf_base],
                [musescore_exe, '--export-to', pdf_base, musicxml_path],
                # MuseScore 3 format
                [musescore_exe, musicxml_path, '-o', pdf_base],
                [musescore_exe, '-o', pdf_base, musicxml_path],
                # Try with full path
                [musescore_exe, os.path.abspath(musicxml_path), '--export-to', os.path.abspath(pdf_base)],
            ]
            
            result = None
            for cmd in commands:
                try:
                    print(f"   Trying command: {' '.join(cmd)}")
                    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120, 
                                          cwd=os.path.dirname(output_pdf_path))
                    
                    # Check multiple possible PDF locations
                    possible_pdfs = [
                        output_pdf_path,
                        pdf_base + '.pdf',
                        os.path.join(os.path.dirname(output_pdf_path), os.path.basename(pdf_base) + '.pdf'),
                        os.path.join(os.path.dirname(musicxml_path), os.path.basename(pdf_base) + '.pdf'),
                    ]
                    
                    for pdf_file in possible_pdfs:
                        if os.path.exists(pdf_file):
                            if pdf_file != output_pdf_path:
                                import shutil
                                shutil.move(pdf_file, output_pdf_path)
                            print(f"✅ Saved PDF using MuseScore: {output_pdf_path}")
                            return output_pdf_path
                    
                    # If command succeeded but PDF not found, continue to next command
                    if result.returncode == 0:
                        print(f"   Command succeeded but PDF not found in expected locations")
                        continue
                        
                except subprocess.TimeoutExpired:
                    print(f"   Command timed out, trying next...")
                    continue
                except Exception as e:
                    print(f"   Command failed: {e}")
                    continue
                    
            # If PDF not created, check last result
            if result:
                print(f"⚠️ MuseScore command completed but PDF not found")
                if result.stderr:
                    error_msg = result.stderr[:500]
                    print(f"   Error: {error_msg}")
                if result.stdout:
                    output_msg = result.stdout[:500]
                    print(f"   Output: {output_msg}")
        except Exception as e:
            print(f"⚠️ MuseScore conversion failed: {e}")
            import traceback
            traceback.print_exc()
    
    # Method 2: Try LilyPond
    try:
        result = subprocess.run(['lilypond', '--version'], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            print("   Using LilyPond to convert to PDF...")
            # First convert MusicXML to LilyPond format
            try:
                from music21 import converter
                score = converter.parse(musicxml_path)
                ly_path = output_pdf_path.replace('.pdf', '.ly')
                score.write('lilypond', fp=ly_path)
                # Then convert LilyPond to PDF
                result = subprocess.run(
                    ['lilypond', '--pdf', '-o', output_pdf_path.replace('.pdf', ''), ly_path],
                    capture_output=True,
                    text=True,
                    timeout=60
                )
                if result.returncode == 0 and os.path.exists(output_pdf_path):
                    print(f"✅ Saved PDF using LilyPond: {output_pdf_path}")
                    # Clean up .ly file
                    try:
                        os.remove(ly_path)
                    except:
                        pass
                    return output_pdf_path
            except Exception as e:
                print(f"⚠️ LilyPond conversion failed: {e}")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    except Exception as e:
        print(f"⚠️ LilyPond error: {e}")
    
    # Method 3: Create informational PDF using reportlab (fallback)
    # This creates a simple PDF with metadata and instructions
    try:
        from music21 import converter
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
        from reportlab.lib.units import mm
        
        print("   Creating informational PDF with reportlab...")
        score = converter.parse(musicxml_path)
        
        c = canvas.Canvas(output_pdf_path, pagesize=A4)
        width, height = A4
        
        # Add title
        y_pos = height - 50
        if score.metadata and score.metadata.title:
            c.setFont("Helvetica-Bold", 18)
            title_text = score.metadata.title
            # Wrap long titles
            if len(title_text) > 60:
                title_text = title_text[:57] + "..."
            c.drawString(50, y_pos, title_text)
            y_pos -= 30
        
        # Add composer
        if score.metadata and score.metadata.composer:
            c.setFont("Helvetica", 12)
            c.drawString(50, y_pos, f"Composer: {score.metadata.composer}")
            y_pos -= 25
        
        # Add information
        c.setFont("Helvetica", 10)
        y_pos -= 30
        c.drawString(50, y_pos, "=" * 70)
        y_pos -= 20
        c.drawString(50, y_pos, "Sheet Music Information")
        y_pos -= 20
        c.drawString(50, y_pos, "=" * 70)
        y_pos -= 30
        
        # Add score information
        if score.parts:
            c.drawString(50, y_pos, f"Number of parts: {len(score.parts)}")
            y_pos -= 20
            try:
                measures = score.parts[0].getElementsByClass('Measure')
                c.drawString(50, y_pos, f"Number of measures: {len(measures)}")
                y_pos -= 20
            except:
                pass
        
        # Add instructions
        y_pos -= 30
        c.setFont("Helvetica-Bold", 12)
        c.drawString(50, y_pos, "To view the sheet music:")
        y_pos -= 25
        c.setFont("Helvetica", 10)
        c.drawString(50, y_pos, "1. Download and install MuseScore (free):")
        y_pos -= 20
        c.drawString(70, y_pos, "   https://musescore.org/")
        y_pos -= 25
        c.drawString(50, y_pos, "2. Open the MusicXML file with MuseScore")
        y_pos -= 20
        c.drawString(70, y_pos, "   (File > Open > Select .musicxml file)")
        y_pos -= 25
        c.drawString(50, y_pos, "3. Export to PDF from MuseScore")
        y_pos -= 20
        c.drawString(70, y_pos, "   (File > Export > PDF)")
        
        # Add note
        y_pos -= 40
        c.setFont("Helvetica-Oblique", 9)
        c.drawString(50, y_pos, "Note: This PDF contains metadata only.")
        y_pos -= 15
        c.drawString(50, y_pos, "The actual sheet music is in the MusicXML file.")
        y_pos -= 15
        c.drawString(50, y_pos, "Use MuseScore or similar software to view/edit it.")
        
        c.save()
        
        if os.path.exists(output_pdf_path):
            print(f"✅ Created informational PDF: {output_pdf_path}")
            print("   ⚠️ This PDF contains metadata only.")
            print("   For actual sheet music, open the MusicXML file with MuseScore.")
            return output_pdf_path
            
    except ImportError as e:
        print(f"⚠️ reportlab not installed: {e}")
        print("   Install with: pip install reportlab")
    except Exception as e:
        print(f"⚠️ PDF creation failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("⚠️ Could not convert to PDF.")
    print("   Please install MuseScore and open the MusicXML file manually.")
    print("   Download MuseScore from: https://musescore.org/")
    return None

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

# Device detection - Force GPU if available
print("\n" + "=" * 70)
print("🔍 Checking GPU/CUDA availability...")
print("=" * 70)

# Check PyTorch CUDA build
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available in PyTorch: {torch.cuda.is_available()}")

if hasattr(torch.version, 'cuda') and torch.version.cuda:
    print(f"PyTorch built with CUDA: Yes (CUDA {torch.version.cuda})")
else:
    print("PyTorch built with CUDA: No (CPU-only version)")

# Check if CUDA devices are available
if torch.cuda.is_available():
    DEVICE = 'cuda'
    num_gpus = torch.cuda.device_count()
    print(f"Number of CUDA devices: {num_gpus}")
    
    # Set default device to GPU
    torch.cuda.set_device(0)
    # Enable CUDA optimizations
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True  # Optimize for consistent input sizes
    torch.backends.cudnn.deterministic = False  # Allow non-deterministic algorithms for speed
    
    print(f"✅ GPU detected: {torch.cuda.get_device_name(0)}")
    print(f"   CUDA Version: {torch.version.cuda}")
    print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print(f"   GPU Compute Capability: {torch.cuda.get_device_properties(0).major}.{torch.cuda.get_device_properties(0).minor}")
    print(f"   CUDA Optimizations: Enabled (cudnn.benchmark=True)")
    
    # Clear GPU cache
    torch.cuda.empty_cache()
    print(f"   GPU cache cleared")
    print("=" * 70 + "\n")
else:
    DEVICE = 'cpu'
    print("⚠️ GPU not available, using CPU (processing will be slower)")
    print("\n💡 To enable GPU acceleration:")
    print("   1. Check if you have an NVIDIA GPU")
    print("   2. Install CUDA Toolkit from: https://developer.nvidia.com/cuda-downloads")
    print("   3. Install PyTorch with CUDA support:")
    print("      pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    print("      (Replace cu118 with your CUDA version if different)")
    print("   4. Verify installation: python -c 'import torch; print(torch.cuda.is_available())'")
    print("=" * 70 + "\n")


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
            
            video_path = None
            
        elif source_type == 'youtube':
            # Handle YouTube URL
            youtube_url = data.get('youtube_url', '')
            if not youtube_url:
                return jsonify({'error': 'No YouTube URL provided'}), 400
            
            # Check if user wants to create video
            create_video = data.get('create_video', 'false').lower() == 'true'
            
            # Transcribe
            result = transcribe_youtube(
                youtube_url=youtube_url,
                model_path=model_path,
                output_dir=output_dir,
                device=DEVICE,
                batch_size=batch_size,
                create_video=create_video,  # Create video if requested
                instrument=instrument
            )
            
            # Handle return format (notes, txt_path, midi_path, video_path, title)
            video_path = None
            if len(result) == 5:
                notes, txt_path, midi_path, video_path, title = result
                # Check if video_path actually exists
                if video_path and not os.path.exists(video_path):
                    # Try to find video file in output directory
                    video_filename = f'output_with_{instrument}.mp4'
                    potential_video_path = os.path.join(output_dir, video_filename)
                    if os.path.exists(potential_video_path):
                        video_path = potential_video_path
                    else:
                        video_path = None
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
        pdf_path = None
        try:
            musicxml_path = os.path.join(output_dir, 'sheet_music.musicxml')
            midi_to_sheet_music(midi_path, musicxml_path, format='musicxml', title=title)
            
            # Convert to PDF if MusicXML was created successfully
            try:
                pdf_path = musicxml_to_pdf(musicxml_path, os.path.join(output_dir, 'sheet_music.pdf'))
            except Exception as e:
                print(f"⚠️ Warning: Could not convert to PDF: {e}")
                pdf_path = None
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
            'files': {
                'midi': f'/api/download/{session_id}/transcription.mid',
                'txt': f'/api/download/{session_id}/transcription.txt',
                'musicxml': f'/api/download/{session_id}/sheet_music.musicxml' if musicxml_path else None,
                'pdf': f'/api/download/{session_id}/sheet_music.pdf' if pdf_path and os.path.exists(pdf_path) else None,
                'video': (f'/api/download/{session_id}/{os.path.basename(video_path)}' 
                         if video_path and os.path.exists(video_path) 
                         else None)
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
    if DEVICE == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        print(f"CUDA Optimizations: Enabled")
        # Verify GPU is working
        try:
            test_tensor = torch.randn(1, 1).cuda()
            print(f"✅ GPU test successful - CUDA is working correctly")
            del test_tensor
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"⚠️ GPU test failed: {e}")
    else:
        print("⚠️ Running on CPU - GPU acceleration not available")
    print(f"Model path: {DEFAULT_MODEL_PATH}")
    print(f"Model available: {os.path.exists(DEFAULT_MODEL_PATH)}")
    print("=" * 70)
    print("Starting Flask server...")
    print("Open http://localhost:5000 in your browser")
    print("=" * 70)
    
    app.run(debug=False, use_reloader=False, port=5000)
    # app.run(debug=True, host='0.0.0.0', port=5000)

