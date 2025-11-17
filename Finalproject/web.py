111# Set environment variables BEFORE any imports to prevent torchcodec issues
import os
# Disable torchcodec requirement to avoid ImportError when torchcodec is not available
# This is needed for torchaudio 2.9.0+ which requires torchcodec for some functions
os.environ.setdefault('TORCHAUDIO_USE_SOX', '0')  # Use soundfile backend instead of sox
os.environ.setdefault('TORCHAUDIO_USE_SOUNDFILE', '1')  # Prefer soundfile backend

from flask import Flask, render_template, request, jsonify, send_file, Response, redirect, url_for, session, flash
import tempfile
import subprocess
import numpy as np
from werkzeug.utils import secure_filename
import requests
import json
import random
import re
from pydub import AudioSegment
import io
import base64
import wave
import threading
import time
from scipy.signal import butter, sosfiltfilt
# Removed MongoDB - using JSON file storage instead

# Import librosa and soundfile (these may import torchaudio, but we've set env vars above)
try:
    import librosa
except Exception as e:
    print(f"⚠️ Warning: librosa import failed: {e}")
    librosa = None

try:
    import soundfile as sf
except Exception as e:
    print(f"⚠️ Warning: soundfile import failed: {e}")
    sf = None

app = Flask(__name__, 
           template_folder='music_app/templates',
           static_folder='music_app/static')
app.secret_key = "melody_scanner_secret_key_2024"
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'

# === JSON FILE STORAGE ===
DATA_FOLDER = 'data'
USERS_FILE = os.path.join(DATA_FOLDER, 'users.json')
FILES_FILE = os.path.join(DATA_FOLDER, 'saved_files.json')
NOTIFICATIONS_FILE = os.path.join(DATA_FOLDER, 'notifications.json')
UPDATES_FILE = os.path.join(DATA_FOLDER, 'updates.json')
OTP_FILE = os.path.join(DATA_FOLDER, 'otp_codes.json')
FEEDBACK_FILE = os.path.join(DATA_FOLDER, 'feedback.json')
ADMIN_EMAILS = ['admin@melodyscanner.com', 'admin@example.com']

# Create data folder if it doesn't exist
os.makedirs(DATA_FOLDER, exist_ok=True)

# Helper functions for JSON file operations
def load_json_file(filepath, default=None):
    """Load data from JSON file"""
    if default is None:
        default = {}
    try:
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            return default
    except Exception as e:
        print(f"⚠️ Error loading {filepath}: {e}")
        return default

def save_json_file(filepath, data):
    """Save data to JSON file"""
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return True
    except Exception as e:
        print(f"⚠️ Error saving {filepath}: {e}")
        return False

def get_users():
    """Get all users from JSON file"""
    return load_json_file(USERS_FILE, {})

def save_user(email, user_data):
    """Save or update user"""
    users = get_users()
    existing = users.get(email)
    if existing and 'created_at' in existing and 'created_at' not in user_data:
        user_data['created_at'] = existing['created_at']
    user_data.setdefault('created_at', time.time())
    users[email] = user_data
    return save_json_file(USERS_FILE, users)

def get_user(email):
    """Get user by email"""
    users = get_users()
    return users.get(email)

def get_saved_files():
    """Get all saved files from JSON file"""
    return load_json_file(FILES_FILE, {})

def save_file_record(email, feature, filename):
    """Save file record"""
    files = get_saved_files()
    if email not in files:
        files[email] = []
    files[email].append({
        "feature": feature,
        "filename": filename,
        "timestamp": time.time()
    })
    return save_json_file(FILES_FILE, files)

def get_user_files(email):
    """Get files for a specific user"""
    files = get_saved_files()
    return files.get(email, [])

def delete_file_record(email, feature, filename):
    """Delete file record"""
    files = get_saved_files()
    if email in files:
        files[email] = [
            f for f in files[email]
            if not (f.get("feature") == feature and f.get("filename") == filename)
        ]
        return save_json_file(FILES_FILE, files)
    return False

def get_notifications():
    """Get all notifications from JSON file"""
    return load_json_file(NOTIFICATIONS_FILE, [])

def add_notification_to_json(email, message, category="info"):
    """Add notification to JSON file"""
    notifications = get_notifications()
    notification_id = str(int(time.time() * 1000))  # Simple ID generation
    notifications.append({
        "id": notification_id,
        "email": email,
        "message": message,
        "category": category,
        "read": False,
        "timestamp": time.time()
    })
    return save_json_file(NOTIFICATIONS_FILE, notifications)

def get_user_notifications(email):
    """Get notifications for a specific user"""
    notifications = get_notifications()
    return [n for n in notifications if n.get("email") == email]

def get_updates():
    """Get all updates from JSON file"""
    return load_json_file(UPDATES_FILE, [])

def get_feedback_entries():
    """Return all feedback entries"""
    return load_json_file(FEEDBACK_FILE, [])

def save_feedback_entries(entries):
    """Persist feedback entries"""
    return save_json_file(FEEDBACK_FILE, entries)

def add_feedback_entry(user_name, email, message):
    entries = get_feedback_entries()
    feedback_id = str(int(time.time() * 1000))
    entries.append({
        "id": feedback_id,
        "user": user_name or "Anonymous",
        "email": email or "",
        "message": message,
        "timestamp": time.time(),
        "status": "pending",
        "responses": []
    })
    save_feedback_entries(entries)
    return feedback_id

def add_update_entry(title, content, email=None):
    updates = get_updates()
    update_id = str(int(time.time() * 1000))
    updates.append({
        "id": update_id,
        "title": title,
        "content": content,
        "timestamp": time.time(),
        "email": email,
        "read_by": []
    })
    save_json_file(UPDATES_FILE, updates)
    return update_id

def mark_updates_as_read(email, ids=None):
    if not email:
        return False
    updates = get_updates()
    changed = False
    for update in updates:
        target_email = update.get('email')
        if target_email and target_email != email:
            continue
        read_by = update.get('read_by', []) or []
        if not isinstance(read_by, list):
            read_by = list(read_by)
        if ids and isinstance(ids, list):
            if update.get('id') in ids and email not in read_by:
                read_by.append(email)
                update['read_by'] = read_by
                changed = True
        else:
            if email not in read_by:
                read_by.append(email)
                update['read_by'] = read_by
                changed = True
    if changed:
        save_json_file(UPDATES_FILE, updates)
    return changed

# Tạo thư mục upload và output nếu chưa có
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'wav', 'mp3', 'flac', 'm4a', 'ogg', 'webm', 'aac'}

# Serve favicon to avoid 404 in browsers
@app.route('/favicon.ico')
def favicon():
    try:
        icon_path = os.path.join(app.static_folder, 'favicon.ico')
        if os.path.exists(icon_path):
            return send_file(icon_path)
    except Exception:
        pass
    return ('', 204)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def infer_extension(mimetype: str) -> str:
    mapping = {
        'audio/wav': 'wav',
        'audio/x-wav': 'wav',
        'audio/mpeg': 'mp3',
        'audio/mp3': 'mp3',
        'audio/ogg': 'ogg',
        'application/ogg': 'ogg',
        'audio/webm': 'webm',
        'audio/flac': 'flac',
        'audio/x-flac': 'flac',
        'audio/aac': 'aac',
        'audio/mp4': 'm4a',
        'audio/x-m4a': 'm4a',
    }
    return mapping.get((mimetype or '').lower(), 'wav')

def ensure_saved_file(file_storage, default_prefix='upload'):
    """Save uploaded FileStorage to a path with a valid extension.
    Returns (filepath, ext, format_hint)
    """
    orig_name = secure_filename(file_storage.filename or '')
    if orig_name and allowed_file(orig_name):
        ext = orig_name.rsplit('.', 1)[1].lower()
    else:
        ext = infer_extension(getattr(file_storage, 'mimetype', 'audio/wav'))
        if not orig_name:
            orig_name = f"{default_prefix}_{int(time.time())}.{ext}"
        else:
            # replace/append extension
            base = orig_name.rsplit('.', 1)[0] if '.' in orig_name else orig_name
            orig_name = f"{base}.{ext}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], orig_name)
    file_storage.save(filepath)
    return filepath, ext, ext  # pydub/ffmpeg can use ext as format hint

def add_notification(email, message, category="info"):
    """Add notification to JSON file"""
    if not email:
        return
    add_notification_to_json(email, message, category)

def serve_audio_file_download(file_path, filename):
    """
    Helper function to serve audio file for download.
    Centralizes the logic to ensure consistent behavior across all download routes.
    Returns Flask response object with binary file data.
    """
    # Determine mimetype based on file extension
    ext = filename.rsplit('.', 1)[-1].lower() if '.' in filename else 'mp3'
    mimetypes = {
        'mp3': 'audio/mpeg',
        'wav': 'audio/wav',
        'm4a': 'audio/mp4',
        'ogg': 'audio/ogg',
        'webm': 'audio/webm',
        'flac': 'audio/flac',
        'aac': 'audio/aac',
        'opus': 'audio/opus'
    }
    mimetype = mimetypes.get(ext, 'application/octet-stream')
    
    # Check for HTML content (most important check)
    is_html = False
    try:
        with open(file_path, 'rb') as f:
            first_bytes = f.read(64)
            if first_bytes.startswith(b'<') or b'<!DOCTYPE' in first_bytes or b'<html' in first_bytes.lower() or b'<HTML' in first_bytes:
                is_html = True
                print(f"❌ File appears to be HTML, not audio: {file_path}")
    except Exception as e:
        print(f"Warning: Could not check file content: {e}")
    
    if is_html:
        return jsonify({
            'error': 'File appears to be HTML, not audio. Please regenerate the file.',
            'html_detected': True
        }), 400
    
    # Try to validate audio format, but don't block if validation fails
    try:
        is_valid, detected_format = validate_audio_file(file_path)
        if is_valid and detected_format:
            print(f"✅ Valid audio file detected: {detected_format}")
        else:
            print(f"⚠️ Audio validation uncertain for: {file_path}, but allowing download")
    except Exception as e:
        print(f"⚠️ Audio validation error (allowing download): {e}")
        # Continue - don't block download if validation fails
    
    # Serve binary file directly
    response = send_file(
        file_path,
        as_attachment=True,
        mimetype=mimetype,
        download_name=filename,
        conditional=True
    )
    
    response.headers['Content-Type'] = mimetype
    response.headers['Content-Disposition'] = f'attachment; filename="{filename}"'
    response.headers['X-Content-Type-Options'] = 'nosniff'
    
    return response

def validate_audio_file(file_path, expected_format=None):
    """
    Validate that a file is a valid audio file by checking its header.
    Returns (is_valid, format_detected) tuple.
    """
    try:
        if not os.path.exists(file_path) or not os.path.isfile(file_path):
            return False, None
        
        with open(file_path, 'rb') as f:
            header = f.read(16)
        
        if len(header) < 4:
            return False, None
        
        # Check for various audio file formats
        if header.startswith(b'RIFF') and b'WAVE' in header[:12]:
            return True, 'wav'
        elif header.startswith(b'ID3') or (header[0] == 0xFF and (header[1] & 0xE0) == 0xE0):
            return True, 'mp3'
        elif header[4:8] == b'ftyp' or header[:4] == b'ftyp':
            # MP4/M4A container
            if b'mp4' in header.lower() or b'm4a' in header.lower() or b'isom' in header.lower():
                return True, 'm4a'
        elif header.startswith(b'OggS'):
            return True, 'ogg'
        elif header.startswith(b'fLaC'):
            return True, 'flac'
        elif header.startswith(b'WEBM') or header.startswith(b'\x1a\x45\xdf\xa3'):
            return True, 'webm'
        
        # If expected format is provided, be more lenient
        if expected_format:
            # Basic check: file is not HTML/text
            if header[0] == 0x3C:  # '<' character - likely HTML
                return False, None
            # File has some binary content
            return True, expected_format
        
        return False, None
    except Exception as e:
        print(f"Error validating audio file: {e}")
        return False, None

def traditional_noise_filter(y, sr=16000, highpass_cutoff=100, lowpass_cutoff=7500, gate_threshold=-50, gate_release=0.1):
    """
    Traditional noise filter using highpass, lowpass, and noise gate.
    
    Args:
        y: Audio signal (numpy array)
        sr: Sample rate (default: 16000)
        highpass_cutoff: Highpass filter cutoff frequency in Hz (default: 100)
        lowpass_cutoff: Lowpass filter cutoff frequency in Hz (default: 7500)
        gate_threshold: Noise gate threshold in dB (default: -50)
        gate_release: Noise gate release time in seconds (default: 0.1)
    
    Returns:
        Filtered audio signal (numpy array)
    """
    try:
        # Ensure y is a numpy array
        if not isinstance(y, np.ndarray):
            y = np.array(y, dtype=np.float32)
        
        # Handle empty or invalid audio
        if y.size == 0:
            print("⚠️ Warning: Empty audio signal in filter")
            return y
        
        # Ensure sample rate is valid
        if sr <= 0 or sr > 192000:
            print(f"⚠️ Warning: Invalid sample rate {sr}, using 44100")
            sr = 44100
        
        nyquist = sr / 2
        
        # Validate and adjust cutoff frequencies to be within valid range
        if highpass_cutoff <= 0:
            highpass_cutoff = max(1, nyquist * 0.001)
        elif highpass_cutoff >= nyquist:
            highpass_cutoff = nyquist * 0.99
        
        if lowpass_cutoff <= 0:
            lowpass_cutoff = nyquist * 0.99
        elif lowpass_cutoff >= nyquist:
            lowpass_cutoff = nyquist * 0.99
        
        # Ensure lowpass is higher than highpass
        if lowpass_cutoff <= highpass_cutoff:
            lowpass_cutoff = min(nyquist * 0.99, highpass_cutoff * 1.5)
        
        # Normalize cutoff frequencies (0 to 1 range for butter filter)
        highpass_norm = highpass_cutoff / nyquist
        lowpass_norm = lowpass_cutoff / nyquist
        
        # Ensure normalized frequencies are in valid range [0, 1]
        highpass_norm = max(0.001, min(0.999, highpass_norm))
        lowpass_norm = max(0.001, min(0.999, lowpass_norm))
        
        # Apply highpass filter
        try:
            if highpass_norm > 0.001:  # Only apply if significant
                sos_high = butter(5, highpass_norm, btype='high', output='sos')
                y = sosfiltfilt(sos_high, y)
        except Exception as e:
            print(f"⚠️ Warning: Highpass filter failed: {e}")
        
        # Apply lowpass filter
        try:
            if lowpass_norm < 0.999:  # Only apply if significant
                sos_low = butter(5, lowpass_norm, btype='low', output='sos')
                y = sosfiltfilt(sos_low, y)
        except Exception as e:
            print(f"⚠️ Warning: Lowpass filter failed: {e}")
        
        # Apply noise gate
        try:
            abs_y = np.abs(y)
            # Avoid division by zero and ensure positive values
            abs_y = np.maximum(abs_y, np.finfo(np.float32).eps)
            db = librosa.amplitude_to_db(abs_y, ref=np.max(abs_y))
            gate_mask = db > gate_threshold
            
            # Only apply gate if we have enough samples
            if len(gate_mask) > 0 and release_samples > 0:
                release_samples = max(1, min(int(gate_release * sr), len(gate_mask) // 2))
                if release_samples < len(gate_mask):
                    kernel = np.ones(release_samples) / release_samples
                    gate_mask = np.convolve(gate_mask.astype(float), kernel, mode='same') > 0.5
                y = y * gate_mask.astype(y.dtype)
        except Exception as e:
            print(f"⚠️ Warning: Noise gate failed: {e}")
        
        return y
    except Exception as e:
        print(f"❌ Error in traditional_noise_filter: {e}")
        import traceback
        traceback.print_exc()
        # Return original signal if filtering fails completely
        return y

def export_audio_safely(audio_segment, output_path, format_type='mp3'):
    """
    Export audio segment to file with proper codec settings to ensure playback compatibility.
    This function ensures files are properly encoded, finalized, and have correct headers.
    
    Uses ffmpeg directly via subprocess for better control over encoding parameters.
    """
    import tempfile
    import shutil
    
    try:
        # Normalize audio levels to prevent clipping (soft normalize, not hard limit)
        try:
            audio_segment = audio_segment.normalize()
        except:
            pass  # If normalize fails, continue without it
        
        # Ensure stereo and standard sample rate (44.1kHz for maximum compatibility)
        if audio_segment.channels == 1:
            audio_segment = audio_segment.set_channels(2)
        
        # Standardize sample rate to 44100 Hz (CD quality, maximum compatibility)
        target_sr = 44100
        if audio_segment.frame_rate != target_sr:
            audio_segment = audio_segment.set_frame_rate(target_sr)
        
        # Export to temporary WAV first (uncompressed, ensures clean source)
        temp_wav = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
        temp_wav_path = temp_wav.name
        temp_wav.close()
        
        try:
            # Export to WAV first (PCM, lossless intermediate format)
            audio_segment.export(
                temp_wav_path,
                format='wav',
                codec='pcm_s16le',
                parameters=[
                    '-ac', '2',  # Stereo
                    '-ar', '44100'  # Sample rate
                ]
            )
            
            # Verify WAV was created
            if not os.path.exists(temp_wav_path) or os.path.getsize(temp_wav_path) == 0:
                raise Exception("Failed to create temporary WAV file")
            
            # Now convert WAV to target format using ffmpeg directly
            format_lower = format_type.lower()
            
            if format_lower == 'mp3':
                # MP3 with libmp3lame - maximum compatibility settings
                # Use VBR quality 2 (equivalent to ~192kbps average) for good quality/size balance
                cmd = [
                    'ffmpeg', '-y',  # Overwrite output
                    '-i', temp_wav_path,  # Input WAV
                    '-acodec', 'libmp3lame',  # MP3 codec
                    '-ar', '44100',  # Sample rate
                    '-ac', '2',  # Stereo
                    '-q:a', '2',  # VBR quality (0-9, 2 is high quality ~192kbps)
                    '-b:a', '192k',  # Fallback bitrate
                    '-write_xing', '1',  # Write Xing header for seeking
                    '-id3v2_version', '3',  # ID3v2.3 tags (best compatibility)
                    '-f', 'mp3',  # Force MP3 container
                    output_path
                ]
            elif format_lower == 'wav':
                # WAV/PCM - just copy (already in WAV format)
                # But ensure proper RIFF header by re-encoding
                cmd = [
                    'ffmpeg', '-y',
                    '-i', temp_wav_path,
                    '-acodec', 'pcm_s16le',  # 16-bit PCM
                    '-ar', '44100',
                    '-ac', '2',
                    '-f', 'wav',  # WAV container
                    output_path
                ]
            elif format_lower in ['m4a', 'aac']:
                # M4A/AAC - Apple-friendly format
                cmd = [
                    'ffmpeg', '-y',
                    '-i', temp_wav_path,
                    '-acodec', 'aac',  # AAC codec
                    '-ar', '44100',
                    '-ac', '2',
                    '-b:a', '192k',  # Bitrate
                    '-profile:a', 'aac_low',  # AAC-LC profile (best compatibility)
                    '-movflags', '+faststart',  # Optimize for streaming
                    '-f', 'ipod',  # M4A container (iPod format)
                    output_path
                ]
            elif format_lower == 'ogg':
                # OGG Vorbis
                cmd = [
                    'ffmpeg', '-y',
                    '-i', temp_wav_path,
                    '-acodec', 'libvorbis',  # Vorbis codec
                    '-ar', '44100',
                    '-ac', '2',
                    '-q:a', '5',  # Quality (0-10, 5 is good)
                    '-f', 'ogg',
                    output_path
                ]
            elif format_lower == 'flac':
                # FLAC - lossless
                cmd = [
                    'ffmpeg', '-y',
                    '-i', temp_wav_path,
                    '-acodec', 'flac',  # FLAC codec
                    '-ar', '44100',
                    '-ac', '2',
                    '-compression_level', '5',  # Compression level (0-8)
                    '-f', 'flac',
                    output_path
                ]
            else:
                # Fallback: try pydub export
                audio_segment.export(output_path, format=format_type)
                # Verify output
                if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
                    raise Exception(f"Unsupported format: {format_type}")
                return True
            
            # Run ffmpeg command
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=300  # 5 minute timeout
            )
            
            if result.returncode != 0:
                error_msg = result.stderr.decode('utf-8', errors='ignore')
                raise Exception(f"FFmpeg encoding failed: {error_msg}")
            
            # Verify output file was created and has content
            if not os.path.exists(output_path):
                raise Exception(f"Output file was not created: {output_path}")
            
            file_size = os.path.getsize(output_path)
            if file_size == 0:
                raise Exception(f"Output file is empty: {output_path}")
            
            # Validate file header using helper function
            is_valid, detected_format = validate_audio_file(output_path, format_lower)
            if not is_valid:
                raise Exception(f"Generated file failed validation - may be corrupted or incorrect format")
            
            # Log validation result
            if detected_format and detected_format != format_lower:
                print(f"Warning: Expected {format_lower}, but detected {detected_format}")
            
            print(f"✅ Successfully exported {format_type.upper()} file: {output_path} ({file_size} bytes)")
            return True
            
        finally:
            # Clean up temporary WAV file
            try:
                if os.path.exists(temp_wav_path):
                    os.remove(temp_wav_path)
            except:
                pass
                
    except subprocess.TimeoutExpired:
        raise Exception("Encoding timeout - file may be too large")
    except FileNotFoundError:
        raise Exception("FFmpeg not found. Please install FFmpeg and ensure it's in PATH.")
    except Exception as e:
        import traceback
        traceback.print_exc()
        # Clean up output file if it exists but is invalid
        try:
            if os.path.exists(output_path):
                os.remove(output_path)
        except:
            pass
        raise Exception(f"Failed to export audio: {str(e)}")

# Fake database (demo)
users = {}          # {email: {"name":..., "password":..., "dob":..., "address":...}}
saved_files = {}    # {email: [file1, file2, ...]}

@app.route('/')
def landing():
    return render_template('landing.html', background_image=BACKGROUND_IMAGE)

@app.route('/dashboard')
def dashboard():
    return render_template('index.html', user=session.get('user'))

# Authentication routes
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')

        # Get return URL from session or request
        return_url = session.pop('return_url', None) or request.args.get('next') or url_for('dashboard')

        # Check user from JSON file
        user = get_user(email)
        if user and user.get('password') == password:
            session['user'] = user.get('name')
            session['email'] = email
            flash("🎉 Login successful!", "success")
            add_notification(email, "Login successful", "success")
            return redirect(return_url)
        else:
            flash("⚠️ Wrong email or password!", "error")
    
    # Pass return URL to template
    return_url = request.args.get('next') or session.get('return_url') or url_for('dashboard')
    return render_template('login.html', return_url=return_url)

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        password = request.form.get('password')
        dob = request.form.get('dob')
        address = request.form.get('address')

        # Validate email format
        email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        if not re.match(email_pattern, email):
            flash("⚠️ Invalid email format! Please enter a valid email address.", "error")
            return render_template('register.html')

        # Check if email already exists
        existing_user = get_user(email)
        if existing_user:
            flash("⚠️ Email already registered! Please use a different email or login.", "error")
        else:
            # Save user to JSON file
            user_data = {
                "name": name,
                "email": email,
                "password": password,
                "dob": dob,
                "address": address,
                "created_at": time.time()
            }
            if save_user(email, user_data):
                flash("✅ Registration successful! Please login.", "success")
                add_notification(email, "Account registration successful", "success")
                return redirect(url_for('login'))
            else:
                flash("⚠️ Registration failed! Please try again.", "error")
    return render_template('register.html')

def generate_otp():
    """Generate a 6-digit OTP"""
    return str(random.randint(100000, 999999))

def save_otp(email, otp):
    """Save OTP to JSON file with expiration (10 minutes)"""
    otps = load_json_file(OTP_FILE, {})
    otps[email] = {
        'otp': otp,
        'expires_at': time.time() + 600  # 10 minutes
    }
    return save_json_file(OTP_FILE, otps)

def verify_otp(email, otp):
    """Verify OTP and check expiration"""
    otps = load_json_file(OTP_FILE, {})
    if email not in otps:
        return False
    otp_data = otps[email]
    if time.time() > otp_data['expires_at']:
        # OTP expired, remove it
        del otps[email]
        save_json_file(OTP_FILE, otps)
        return False
    if otp_data['otp'] == otp:
        # OTP verified, remove it
        del otps[email]
        save_json_file(OTP_FILE, otps)
        return True
    return False

def send_otp_email(email, otp):
    """Send OTP to user's email (demo version - prints to console)"""
    # In production, use SMTP to send email
    # For demo, we'll print it and show in flash message
    print(f"📧 OTP for {email}: {otp}")
    print(f"⚠️ In production, this OTP would be sent to {email} via email")
    return True

@app.route('/forgot-password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        email = request.form.get('email')
        
        if not email:
            flash("⚠️ Please enter your email address!", "error")
            return render_template('forgot_password.html')
        
        # Validate email format
        email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        if not re.match(email_pattern, email):
            flash("⚠️ Invalid email format! Please enter a valid email address.", "error")
            return render_template('forgot_password.html')
        
        # Check if user exists
        user = get_user(email)
        if user:
            # Generate and save OTP
            otp = generate_otp()
            save_otp(email, otp)
            send_otp_email(email, otp)
            
            # Store email in session for reset password page
            session['reset_email'] = email
            flash(f"✅ OTP has been sent to {email}! Please check your email. (For demo: OTP is {otp})", "success")
            return redirect(url_for('reset_password'))
        else:
            flash("⚠️ Email not found! Please check your email or register a new account.", "error")
        
        return render_template('forgot_password.html')
    
    return render_template('forgot_password.html')

@app.route('/reset-password', methods=['GET', 'POST'])
def reset_password():
    if 'reset_email' not in session:
        flash("⚠️ Please request password reset first!", "error")
        return redirect(url_for('forgot_password'))
    
    email = session.get('reset_email')
    
    if request.method == 'POST':
        otp = request.form.get('otp')
        new_password = request.form.get('new_password')
        confirm_password = request.form.get('confirm_password')
        
        if not otp or not new_password or not confirm_password:
            flash("⚠️ Please fill in all fields!", "error")
            return render_template('reset_password.html', email=email)
        
        if new_password != confirm_password:
            flash("⚠️ Passwords do not match!", "error")
            return render_template('reset_password.html', email=email)
        
        # Verify OTP
        if not verify_otp(email, otp):
            flash("⚠️ Invalid or expired OTP! Please request a new one.", "error")
            session.pop('reset_email', None)
            return redirect(url_for('forgot_password'))
        
        # Update password
        user = get_user(email)
        if user:
            user['password'] = new_password
            if save_user(email, user):
                session.pop('reset_email', None)
                flash("✅ Password reset successful! Please login with your new password.", "success")
                add_notification(email, "Password reset successful", "success")
                return redirect(url_for('login'))
            else:
                flash("⚠️ Failed to update password! Please try again.", "error")
        else:
            flash("⚠️ User not found!", "error")
            session.pop('reset_email', None)
            return redirect(url_for('forgot_password'))
    
    return render_template('reset_password.html', email=email)

@app.route('/logout')
def logout():
    session.clear()
    flash("👋 Logged out!", "info")
    return redirect(url_for('landing'))

# Model loading for vocal-to-notes (placeholder - replace with actual model loading)
def load_vocal_model():
    """Load the trained model for vocal to notes conversion"""
    try:
        print("Model loaded successfully (placeholder)")
        return None
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

# Load model at startup
vocal_model = load_vocal_model()

# Background image configuration
BACKGROUND_IMAGE = None

@app.route('/upload-bg', methods=['POST'])
def upload_background():
    """Upload custom background image for landing page"""
    global BACKGROUND_IMAGE
    if 'background' in request.files:
        file = request.files['background']
        if file and file.filename:
            filename = secure_filename(file.filename)
            bg_path = os.path.join('music_app/static', 'backgrounds', filename)
            os.makedirs(os.path.dirname(bg_path), exist_ok=True)
            file.save(bg_path)
            BACKGROUND_IMAGE = f"static/backgrounds/{filename}"
            flash("Background image uploaded successfully!", "success")
    return redirect(url_for('landing'))

@app.route('/melody')
def melody():
    # Redirect to app on port 5000
    return redirect('http://127.0.0.1:5000')

@app.route('/separate')
def separate():
    return render_template('separate.html', user=session.get('user'))

@app.route('/pitch')
def pitch():
    return render_template('pitch.html', user=session.get('user'))

@app.route('/cut')
def cut():
    return render_template('cut.html', user=session.get('user'))

@app.route('/about')
def about():
    return render_template('about.html', user=session.get('user'))

@app.route('/api/send-feedback', methods=['POST'])
def send_feedback():
    """Send feedback email to team"""
    try:
        data = request.get_json()
        feedback_text = data.get('feedback', '').strip()
        user = data.get('user', '').strip() or session.get('user') or 'Anonymous'
        user_email = data.get('email', '').strip() or session.get('email', '')
        
        if not feedback_text:
            return jsonify({"success": False, "error": "Feedback cannot be empty"}), 400
        
        feedback_id = add_feedback_entry(user, user_email, feedback_text)
        
        # Notify admin users about new feedback
        message = f"New feedback from {user}"
        for admin_email in ADMIN_EMAILS:
            add_notification_to_json(admin_email, message, "info")
            # Also add to Updates so admin sees it in the envelope
            snippet = (feedback_text[:120] + '...') if len(feedback_text) > 120 else feedback_text
            add_update_entry("New Feedback", f"{user}: {snippet}", email=admin_email)
        
        print("=" * 50)
        print("FEEDBACK RECEIVED:")
        print(f"ID: {feedback_id}")
        print(f"User: {user}")
        print(f"Email: {user_email or 'Not provided'}")
        print(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(feedback_text)
        print("=" * 50)
        
        return jsonify({"success": True, "message": "Feedback sent successfully"})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/admin/feedback', methods=['GET'])
def api_admin_feedback():
    """Admin: list feedback entries; filter by email if provided"""
    if 'email' not in session or not is_admin(session.get('email')):
        return jsonify({"success": False, "error": "Unauthorized"}), 401

    email_filter = request.args.get('email', '').strip().lower()
    entries = get_feedback_entries()
    # sort latest first
    entries.sort(key=lambda x: x.get('timestamp', 0), reverse=True)
    result = []
    for e in entries:
        if email_filter and (e.get('email', '').lower() != email_filter):
            continue
        result.append({
            'id': e.get('id'),
            'user': e.get('user'),
            'email': e.get('email'),
            'message': e.get('message'),
            'timestamp': e.get('timestamp'),
            'responses': e.get('responses', [])
        })
    return jsonify({"success": True, "items": result})

"""
API endpoints required by the existing UI pages:
- /api/separate-tracks: separate audio into vocals, bass, drums, other using Demucs
- /api/change-tone: pitch shift by N semitones using librosa + pydub
- /api/audio-editor: simple cut/trim/fade using pydub
All outputs are saved into app.config['OUTPUT_FOLDER'] and downloadable via /download/<filename>
"""

# === Notifications & Updates APIs (fix 404 from frontend) ===
@app.route('/api/notifications', methods=['GET'])
def api_notifications():
    email = session.get('email')
    items: list[dict] = []
    unread = 0
    if not email:
        return jsonify({"items": items, "unread": unread})
    
    # Get notifications from JSON file
    notifications = get_user_notifications(email)
    # Sort by timestamp descending
    notifications.sort(key=lambda x: x.get('timestamp', 0), reverse=True)
    
    for n in notifications:
        items.append({
            "id": n.get("id", ""),
            "message": n.get("message", ""),
            "category": n.get("category", "info"),
            "read": bool(n.get("read", False)),
            "timestamp": float(n.get("timestamp", time.time()))
        })
    unread = sum(1 for it in items if not it["read"])
    
    return jsonify({"items": items, "unread": unread})


@app.route('/api/notifications/read', methods=['POST'])
def api_notifications_read():
    email = session.get('email')
    if not email:
        return jsonify({"success": False, "error": "Not authenticated"}), 401

    try:
        data = request.get_json(silent=True) or {}
        ids = data.get('ids')
        notifications = get_notifications()
        
        # Update notifications to read
        for n in notifications:
            if n.get("email") == email:
                if ids and isinstance(ids, list):
                    if n.get("id") in ids:
                        n["read"] = True
                else:
                    n["read"] = True
        
        save_json_file(NOTIFICATIONS_FILE, notifications)
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/updates/read', methods=['POST'])
def api_updates_read():
    email = session.get('email')
    if not email:
        return jsonify({"success": False, "error": "Not authenticated"}), 401

    try:
        data = request.get_json(silent=True) or {}
        ids = data.get('ids')
        
        # Mark specified updates as read, or all if no IDs provided
        mark_updates_as_read(email, ids)
        
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/updates', methods=['GET'])
def api_updates():
    email = session.get('email')
    items = []
    unread = 0
    updates = get_updates()
    updates.sort(key=lambda x: x.get('timestamp', 0), reverse=True)
    updates = updates[:50]

    for u in updates:
        target_email = u.get('email')
        if target_email and (email is None or target_email != email):
            continue

        read_by = u.get('read_by', []) or []
        if not isinstance(read_by, list):
            read_by = list(read_by)
        is_read = True
        if email:
            is_read = email in read_by

        if not email and target_email:
            # Skip entries meant for specific users if not logged in
            continue

        if email and not is_read:
            unread += 1

        items.append({
            "id": str(u.get("id", "")),
            "title": u.get("title", "Update"),
            "content": u.get("content", ""),
            "timestamp": float(u.get("timestamp", time.time())),
            "read": is_read
        })

    return jsonify({"items": items, "unread": unread})

@app.route('/api/vocal-to-notes', methods=['POST'])
def api_vocal_to_notes():
    # Placeholder implementation to satisfy UI; replace with real model
    if 'audio' not in request.files:
        return jsonify({'success': False, 'error': 'No audio file provided'}), 400
    # Simulated notes output
    notes = []
    for i in range(10):
        notes.append({
            'time': i * 0.5,
            'note': 'A4',
            'frequency': 440.0,
            'confidence': 0.9
        })
    return jsonify({'success': True, 'notes': notes})

@app.route('/api/real-time-tone', methods=['POST'])
def api_real_time_tone():
    # Minimal placeholder: accept data and return success
    data = request.get_json(silent=True) or {}
    if 'audio_data' not in data:
        return jsonify({'success': False, 'error': 'No audio data'}), 400
    # Optionally decode base64 here if needed
    return jsonify({'success': True})

@app.route('/api/real-time-edit', methods=['POST'])
def api_real_time_edit():
    # Minimal placeholder: accept data and return dummy duration
    data = request.get_json(silent=True) or {}
    if 'audio_data' not in data:
        return jsonify({'success': False, 'error': 'No audio data'}), 400
    return jsonify({'success': True, 'duration': 1.0})

@app.route('/api/separate-tracks', methods=['POST'])
def separate_tracks():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400

    file = request.files['audio']
    if not file:
        return jsonify({'error': 'No file selected'}), 400

    # Save even when filename has no extension; infer from mimetype
    filepath, ext, fmt = ensure_saved_file(file, default_prefix='separate')

    try:
        # Run Demucs CLI to separate tracks
        output_root = os.path.join(app.config['OUTPUT_FOLDER'], 'separated')
        os.makedirs(output_root, exist_ok=True)

        # Check if CUDA is available (optional, will use CPU if not)
        try:
            import torch
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        except ImportError:
            device = 'cpu'
        
        # Build command with optimization options for faster processing
        # --shifts 1: fewer shifts for faster processing (default is 1, but explicit)
        # --overlap 0.25: less overlap for speed (default 0.25)
        cmd = [
            'python', '-m', 'demucs.separate',
            '--out', output_root,
            '--device', device,
            '--name', 'htdemucs',  # Use htdemucs model
            '--shifts', '1',  # Reduce shifts for speed
            '--overlap', '0.25',  # Standard overlap
            filepath
        ]
        
        print(f"🔧 Running Demucs command: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        
        # Log Demucs output for debugging
        if result.stdout:
            print(f"📋 Demucs stdout: {result.stdout[:500]}")
        if result.stderr:
            print(f"📋 Demucs stderr: {result.stderr[:500]}")
        
        if result.returncode != 0:
            # Ensure cleanup then report error
            try: os.remove(filepath)
            except: pass
            error_msg = result.stderr or result.stdout or 'Unknown error'
            # Get last few lines of error for better context
            error_lines = error_msg.split('\n')
            if len(error_lines) > 10:
                error_msg = '\n'.join(error_lines[-10:])
            # Truncate error message if too long
            if len(error_msg) > 1000:
                error_msg = error_msg[:1000] + "... (truncated)"
            print(f"❌ Demucs error (return code {result.returncode}): {error_msg}")
            return jsonify({'error': f'Demucs failed: {error_msg}'}), 500

        # Demucs creates structure: output_root/htdemucs/<base_name>/<stem>.mp3 or .wav
        # Expected stems: vocals, bass, drums, other
        produced = {}
        base_name = os.path.splitext(os.path.basename(filepath))[0]
        expected_stems = ['vocals', 'bass', 'drums', 'other']
        
        # Look for files in output_root/htdemucs/<base_name>/
        demucs_output_dir = os.path.join(output_root, 'htdemucs', base_name)
        
        if os.path.exists(demucs_output_dir):
            # Normal structure: output_root/htdemucs/<base_name>/<stem>.mp3 or .wav
            for stem in expected_stems:
                # Try both .mp3 and .wav extensions
                for ext_try in ['.mp3', '.wav']:
                    stem_file = os.path.join(demucs_output_dir, f'{stem}{ext_try}')
                    if os.path.exists(stem_file):
                        # Always use .mp3 extension for output to reduce file size
                        safe_out = f"separated_{base_name}_{stem}.mp3"
                        dst = os.path.join(app.config['OUTPUT_FOLDER'], safe_out)
                        try:
                            # Try to apply noise filter first
                            apply_filter = True
                            try:
                                # Load audio file
                                y, sr = librosa.load(stem_file, sr=None, mono=False)
                                
                                # Validate audio data
                                if y.size == 0:
                                    raise ValueError("Empty audio file")
                                
                                # Ensure valid sample rate
                                if sr <= 0 or sr > 192000:
                                    print(f"⚠️ Invalid sample rate {sr}, using 44100")
                                    sr = 44100
                                
                                # Apply noise filter to each channel if stereo
                                # Use appropriate filter parameters based on track type
                                if stem == 'vocals':
                                    # Vocals: higher highpass, moderate lowpass
                                    highpass_cutoff = 80
                                    lowpass_cutoff = min(12000, sr * 0.4)  # Limit to 40% of Nyquist
                                    gate_threshold = -45
                                elif stem == 'bass':
                                    # Bass: lower highpass, lower lowpass
                                    highpass_cutoff = 40
                                    lowpass_cutoff = min(5000, sr * 0.2)
                                    gate_threshold = -40
                                elif stem == 'drums':
                                    # Drums: moderate highpass, higher lowpass
                                    highpass_cutoff = 60
                                    lowpass_cutoff = min(15000, sr * 0.5)
                                    gate_threshold = -50
                                else:  # other
                                    # Other: standard settings
                                    highpass_cutoff = 100
                                    lowpass_cutoff = min(7500, sr * 0.3)
                                    gate_threshold = -50
                                
                                if y.ndim == 2:  # Stereo
                                    filtered_channels = []
                                    for channel in range(y.shape[0]):
                                        filtered_channel = traditional_noise_filter(
                                            y[channel], 
                                            sr=sr,
                                            highpass_cutoff=highpass_cutoff,
                                            lowpass_cutoff=lowpass_cutoff,
                                            gate_threshold=gate_threshold
                                        )
                                        filtered_channels.append(filtered_channel)
                                    y_filtered = np.array(filtered_channels)
                                else:  # Mono
                                    y_filtered = traditional_noise_filter(
                                        y, 
                                        sr=sr,
                                        highpass_cutoff=highpass_cutoff,
                                        lowpass_cutoff=lowpass_cutoff,
                                        gate_threshold=gate_threshold
                                    )
                                
                                # Save filtered audio to temporary WAV file
                                temp_wav = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
                                temp_wav_path = temp_wav.name
                                temp_wav.close()
                                
                                # Write filtered audio to temporary WAV using soundfile (avoids torchaudio)
                                try:
                                    if y_filtered.ndim == 2:
                                        # Stereo: transpose to (n_samples, n_channels) for soundfile
                                        sf.write(temp_wav_path, y_filtered.T, sr, format='WAV', subtype='PCM_16')
                                    else:
                                        # Mono
                                        sf.write(temp_wav_path, y_filtered, sr, format='WAV', subtype='PCM_16')
                                except Exception as sf_error:
                                    # Fallback: use wave module if soundfile fails (avoids torchaudio dependency)
                                    print(f"⚠️ soundfile.write failed: {sf_error}, trying wave module")
                                    import wave
                                    # Convert to int16 and ensure correct shape
                                    if y_filtered.ndim == 2:
                                        # Stereo: transpose to (n_samples, n_channels)
                                        y_int16 = (np.clip(y_filtered.T, -1, 1) * 32767).astype(np.int16)
                                        n_channels = 2
                                    else:
                                        # Mono
                                        y_int16 = (np.clip(y_filtered, -1, 1) * 32767).astype(np.int16)
                                        n_channels = 1
                                    with wave.open(temp_wav_path, 'wb') as wav_file:
                                        wav_file.setnchannels(n_channels)
                                        wav_file.setsampwidth(2)  # 16-bit
                                        wav_file.setframerate(int(sr))
                                        wav_file.writeframes(y_int16.tobytes())
                                
                                # Convert to target format using AudioSegment
                                # Always use MP3 to reduce file size (WAV is uncompressed and very large)
                                output_format = 'mp3'  # Force MP3 for smaller file size
                                audio_segment = AudioSegment.from_wav(temp_wav_path)
                                
                                # Update filename to use .mp3 extension
                                safe_out = f"separated_{base_name}_{stem}.mp3"
                                dst = os.path.join(app.config['OUTPUT_FOLDER'], safe_out)
                                
                                # Export using safe export function
                                export_audio_safely(audio_segment, dst, output_format)
                                
                                # Clean up temporary file
                                try:
                                    os.remove(temp_wav_path)
                                except:
                                    pass
                                
                                print(f"✅ Successfully filtered and exported {stem} track")
                                
                            except Exception as filter_error:
                                print(f"⚠️ Noise filter failed for {stem}: {filter_error}")
                                import traceback
                                traceback.print_exc()
                                apply_filter = False
                                # Fall through to copy original file
                            
                            # If filtering failed, copy original file
                            if not apply_filter:
                                print(f"📋 Copying original {stem} file without filtering")
                                with open(stem_file, 'rb') as r, open(dst, 'wb') as w:
                                    w.write(r.read())
                            
                            produced[stem] = {
                                'filename': safe_out,
                                'preview_url': url_for('preview_file', filename=safe_out),
                                'download_url': url_for('download_file', filename=safe_out)
                            }
                            break
                        except Exception as e:
                            print(f"❌ Error processing {stem} track: {e}")
                            import traceback
                            traceback.print_exc()
                            # Final fallback: try to copy original file
                            try:
                                with open(stem_file, 'rb') as r, open(dst, 'wb') as w:
                                    w.write(r.read())
                                produced[stem] = {
                                    'filename': safe_out,
                                    'preview_url': url_for('preview_file', filename=safe_out),
                                    'download_url': url_for('download_file', filename=safe_out)
                                }
                                break
                            except Exception as e2:
                                print(f"❌ Error copying {stem} track: {e2}")
                                continue
        else:
            # Fallback: walk through all subdirectories to find files
            for root, dirs, files in os.walk(output_root):
                for f in files:
                    if f.lower().endswith(('.mp3', '.wav')):
                        # Extract stem name from filename (format: <base>_<stem>.<ext> or <stem>.<ext>)
                        name_parts = os.path.splitext(f)[0].split('_')
                        if len(name_parts) > 1:
                            stem = name_parts[-1].lower()
                        else:
                            # Try to match by expected stems
                            stem = os.path.splitext(f)[0].lower()
                        
                        if stem in expected_stems and stem not in produced:
                            src = os.path.join(root, f)
                            # Copy to flat OUTPUT_FOLDER for downloading
                            safe_out = f"separated_{base_name}_{stem}{os.path.splitext(f)[1]}"
                            dst = os.path.join(app.config['OUTPUT_FOLDER'], safe_out)
                            try:
                                if os.path.abspath(src) != os.path.abspath(dst):
                                    # Try to apply noise filter first
                                    apply_filter = True
                                    try:
                                        # Load audio file
                                        y, sr = librosa.load(src, sr=None, mono=False)
                                        
                                        # Validate audio data
                                        if y.size == 0:
                                            raise ValueError("Empty audio file")
                                        
                                        # Ensure valid sample rate
                                        if sr <= 0 or sr > 192000:
                                            print(f"⚠️ Invalid sample rate {sr}, using 44100")
                                            sr = 44100
                                        
                                        # Apply noise filter to each channel if stereo
                                        # Use appropriate filter parameters based on track type
                                        if stem == 'vocals':
                                            # Vocals: higher highpass, moderate lowpass
                                            highpass_cutoff = 80
                                            lowpass_cutoff = min(12000, sr * 0.4)
                                            gate_threshold = -45
                                        elif stem == 'bass':
                                            # Bass: lower highpass, lower lowpass
                                            highpass_cutoff = 40
                                            lowpass_cutoff = min(5000, sr * 0.2)
                                            gate_threshold = -40
                                        elif stem == 'drums':
                                            # Drums: moderate highpass, higher lowpass
                                            highpass_cutoff = 60
                                            lowpass_cutoff = min(15000, sr * 0.5)
                                            gate_threshold = -50
                                        else:  # other
                                            # Other: standard settings
                                            highpass_cutoff = 100
                                            lowpass_cutoff = min(7500, sr * 0.3)
                                            gate_threshold = -50
                                        
                                        if y.ndim == 2:  # Stereo
                                            filtered_channels = []
                                            for channel in range(y.shape[0]):
                                                filtered_channel = traditional_noise_filter(
                                                    y[channel], 
                                                    sr=sr,
                                                    highpass_cutoff=highpass_cutoff,
                                                    lowpass_cutoff=lowpass_cutoff,
                                                    gate_threshold=gate_threshold
                                                )
                                                filtered_channels.append(filtered_channel)
                                            y_filtered = np.array(filtered_channels)
                                        else:  # Mono
                                            y_filtered = traditional_noise_filter(
                                                y, 
                                                sr=sr,
                                                highpass_cutoff=highpass_cutoff,
                                                lowpass_cutoff=lowpass_cutoff,
                                                gate_threshold=gate_threshold
                                            )
                                        
                                        # Save filtered audio to temporary WAV file
                                        temp_wav = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
                                        temp_wav_path = temp_wav.name
                                        temp_wav.close()
                                        
                                        # Write filtered audio to temporary WAV using soundfile (avoids torchaudio)
                                        try:
                                            if y_filtered.ndim == 2:
                                                # Stereo: transpose to (n_samples, n_channels) for soundfile
                                                sf.write(temp_wav_path, y_filtered.T, sr, format='WAV', subtype='PCM_16')
                                            else:
                                                # Mono
                                                sf.write(temp_wav_path, y_filtered, sr, format='WAV', subtype='PCM_16')
                                        except Exception as sf_error:
                                            # Fallback: use numpy and wave module if soundfile fails
                                            print(f"⚠️ soundfile.write failed: {sf_error}, trying wave module")
                                            import wave
                                            # Convert to int16
                                            if y_filtered.ndim == 2:
                                                y_int16 = (np.clip(y_filtered.T, -1, 1) * 32767).astype(np.int16)
                                                n_channels = 2
                                            else:
                                                y_int16 = (np.clip(y_filtered, -1, 1) * 32767).astype(np.int16)
                                                n_channels = 1
                                            with wave.open(temp_wav_path, 'wb') as wav_file:
                                                wav_file.setnchannels(n_channels)
                                                wav_file.setsampwidth(2)  # 16-bit
                                                wav_file.setframerate(int(sr))
                                                wav_file.writeframes(y_int16.tobytes())
                                        
                                        # Convert to target format using AudioSegment
                                        # Always use MP3 to reduce file size (WAV is uncompressed and very large)
                                        output_format = 'mp3'  # Force MP3 for smaller file size
                                        audio_segment = AudioSegment.from_wav(temp_wav_path)
                                        
                                        # Update filename to use .mp3 extension
                                        safe_out = f"separated_{base_name}_{stem}.mp3"
                                        dst = os.path.join(app.config['OUTPUT_FOLDER'], safe_out)
                                        
                                        # Export using safe export function
                                        export_audio_safely(audio_segment, dst, output_format)
                                        
                                        # Clean up temporary file
                                        try:
                                            os.remove(temp_wav_path)
                                        except:
                                            pass
                                        
                                        print(f"✅ Successfully filtered and exported {stem} track")
                                        
                                    except Exception as filter_error:
                                        print(f"⚠️ Noise filter failed for {stem}: {filter_error}")
                                        import traceback
                                        traceback.print_exc()
                                        apply_filter = False
                                        # Fall through to copy original file
                                    
                                    # If filtering failed, copy original file
                                    if not apply_filter:
                                        print(f"📋 Copying original {stem} file without filtering")
                                        with open(src, 'rb') as r, open(dst, 'wb') as w:
                                            w.write(r.read())
                                else:
                                    # Same file, just copy
                                    with open(src, 'rb') as r, open(dst, 'wb') as w:
                                        w.write(r.read())
                                
                                produced[stem] = {
                                    'filename': safe_out,
                                    'preview_url': url_for('preview_file', filename=safe_out),
                                    'download_url': url_for('download_file', filename=safe_out)
                                }
                            except Exception as e:
                                print(f"❌ Error processing {stem} track: {e}")
                                import traceback
                                traceback.print_exc()
                                # Final fallback: try to copy original file
                                try:
                                    if os.path.abspath(src) != os.path.abspath(dst):
                                        with open(src, 'rb') as r, open(dst, 'wb') as w:
                                            w.write(r.read())
                                    produced[stem] = {
                                        'filename': safe_out,
                                        'preview_url': url_for('preview_file', filename=safe_out),
                                        'download_url': url_for('download_file', filename=safe_out)
                                    }
                                except Exception as e2:
                                    print(f"❌ Error copying {stem} track: {e2}")
                                    continue

        try: os.remove(filepath)
        except: pass

        if not produced:
            return jsonify({'error': 'No output files found from Demucs. Please check Demucs installation.'}), 500

        # notification
        add_notification(session.get('email'), f"Audio separation completed: {len(produced)} tracks with noise filtering applied", "success")
        return jsonify({
            'success': True,
            'tracks': produced,
            'message': f'Successfully separated {len(produced)} audio tracks with noise filtering applied'
        })
    except subprocess.TimeoutExpired:
        try: os.remove(filepath)
        except: pass
        return jsonify({'error': 'Processing timeout. Audio file may be too long.'}), 500
    except Exception as e:
        try: os.remove(filepath)
        except: pass
        import traceback
        return jsonify({'error': f'Unexpected error: {str(e)}'}), 500

    return jsonify({'error': 'Invalid file type'}), 400


@app.route('/api/change-tone', methods=['POST'])
def change_tone():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400

    import soundfile as sf

    data = request.form
    semitones = int(data.get('semitones', 0)) if data.get('semitones') else 0
    speed_factor = max(float(data.get('speed', 100)) / 100.0, 0.1)

    file = request.files['audio']
    filepath, ext, fmt = ensure_saved_file(file, default_prefix='tone')

    try:
        y, sr = librosa.load(filepath, sr=None)

        if semitones != 0:
            y = librosa.effects.pitch_shift(y, sr=sr, n_steps=semitones)

        if speed_factor != 1.0:
            y = librosa.effects.time_stretch(y, rate=speed_factor)

        output_fmt = (request.form.get('format') or 'mp3').lower()
        if output_fmt not in {'mp3', 'm4a', 'wav'}:
            output_fmt = 'mp3'

        base_name = os.path.splitext(os.path.basename(filepath))[0]
        output_filename = f"tone_shifted_{semitones}_speed_{int(speed_factor*100)}_{base_name}.{output_fmt}"
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)

        # Viết ra file WAV tạm chuẩn (using soundfile, with fallback to wave module)
        temp_wav = os.path.join(tempfile.gettempdir(), f"{base_name}_temp.wav")
        try:
            sf.write(temp_wav, y, sr, format='WAV', subtype='PCM_16')
        except Exception as sf_error:
            # Fallback: use wave module if soundfile fails (avoids torchaudio dependency)
            print(f"⚠️ soundfile.write failed: {sf_error}, trying wave module")
            import wave
            # Ensure mono for wave module (librosa loads as mono by default)
            if y.ndim > 1:
                y = y[0] if y.shape[0] == 1 else np.mean(y, axis=0)
            y_int16 = (np.clip(y, -1, 1) * 32767).astype(np.int16)
            with wave.open(temp_wav, 'wb') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)  # 16-bit
                wav_file.setframerate(int(sr))
                wav_file.writeframes(y_int16.tobytes())

        # Dùng ffmpeg xuất an toàn
        ok = export_audio_safely(AudioSegment.from_wav(temp_wav), output_path, output_fmt)

        # Xoá file tạm
        try: os.remove(temp_wav)
        except: pass
        try: os.remove(filepath)
        except: pass

        if not ok or not os.path.exists(output_path) or os.path.getsize(output_path) < 1024:
            return jsonify({'error': 'Tone change failed - output file invalid'}), 500

        print(f"✅ Change-tone success: {output_path} ({os.path.getsize(output_path)} bytes)")

        add_notification(session.get('email'),
                         f"Tone change successful ({semitones}, speed: {speed_factor:.2f}x)", "success")

        return jsonify({
            'success': True,
            'filename': output_filename,
            'preview_url': url_for('preview_file', filename=output_filename),
            'download_url': url_for('download_file', filename=output_filename)
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Error changing tone: {str(e)}'}), 500



# @app.route('/api/change-tone', methods=['POST'])
# def change_tone():
#     if 'audio' not in request.files:
#         return jsonify({'error': 'No audio file provided'}), 400

#     data = request.form
#     try:
#         semitones = int(data.get('semitones', 0))
#     except Exception:
#         semitones = 0
#     try:
#         speed_factor = float(data.get('speed', 100)) / 100.0  # Convert % to multiplier
#         if speed_factor <= 0:
#             speed_factor = 1.0
#     except Exception:
#         speed_factor = 1.0

#     file = request.files['audio']
#     if not file:
#         return jsonify({'error': 'No file selected'}), 400

#     filepath, ext, fmt = ensure_saved_file(file, default_prefix='tone')

#     try:
#         # ===== 1️⃣ LOAD ÂM THANH =====
#         y, sr = librosa.load(filepath, sr=None, mono=False)

#         # ===== 2️⃣ SHIFT TONE =====
#         if semitones != 0:
#             y_shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=semitones)
#         else:
#             y_shifted = y

#         # ===== 3️⃣ THAY ĐỔI TỐC ĐỘ (time stretch) =====
#         if speed_factor != 1.0:
#             y_final = librosa.effects.time_stretch(y_shifted, rate=speed_factor)
#         else:
#             y_final = y_shifted

#         # ===== 4️⃣ ĐẢM BẢO KÍCH THƯỚC ĐÚNG (mono/stereo) =====
#         if y_final.ndim == 1:
#             y_final = np.expand_dims(y_final, axis=0)  # (1, n)
#         num_channels = y_final.shape[0]

#         # ===== 5️⃣ RESAMPLE CHUẨN 44.1KHz =====
#         target_sr = 44100
#         if sr != target_sr:
#             y_resampled = librosa.resample(y_final, orig_sr=sr, target_sr=target_sr)
#         else:
#             y_resampled = y_final

#         # ===== 6️⃣ CHUẨN HÓA DỮ LIỆU =====
#         y_normalized = np.clip(y_resampled, -1.0, 1.0)
#         y_int16 = (y_normalized * 32767).astype(np.int16)

#         # ===== 7️⃣ TẠO AudioSegment CHUẨN =====
#         # Nếu stereo → interleave channel
#         if num_channels > 1:
#             interleaved = np.empty((y_int16.shape[1] * num_channels,), dtype=np.int16)
#             interleaved[0::2] = y_int16[0]
#             interleaved[1::2] = y_int16[1]
#             raw_bytes = interleaved.tobytes()
#         else:
#             raw_bytes = y_int16[0].tobytes()

#         audio_segment = AudioSegment(
#             raw_bytes,
#             frame_rate=target_sr,
#             sample_width=2,
#             channels=num_channels
#         )

#         # ===== 8️⃣ ĐẶT TÊN FILE =====
#         base_name = os.path.splitext(os.path.basename(filepath))[0]
#         output_fmt = (request.form.get('format') or 'mp3').lower()
#         if output_fmt not in {'mp3', 'm4a', 'wav'}:
#             output_fmt = 'mp3'

#         output_filename = f"tone_shifted_{semitones}_speed_{int(speed_factor*100)}_{base_name}.{output_fmt}"
#         output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)

#         # ===== 9️⃣ XUẤT FILE AN TOÀN =====
#         export_audio_safely(audio_segment, output_path, output_fmt)

#         # Dọn dẹp file gốc
#         try:
#             os.remove(filepath)
#         except Exception:
#             pass

#         # ===== 🔟 TRẢ KẾT QUẢ =====
#         add_notification(session.get('email'), f"Tone change successful ({semitones}, speed: {speed_factor:.2f}x)", "success")
#         return jsonify({
#             'success': True,
#             'filename': output_filename,
#             'preview_url': url_for('preview_file', filename=output_filename),
#             'download_url': url_for('download_file', filename=output_filename),
#             'semitones': semitones,
#             'speed': speed_factor,
#             'message': f'Tone changed by {semitones} semitones and speed {speed_factor:.2f}x successfully'
#         })

#     except Exception as e:
#         import traceback
#         traceback.print_exc()
#         try:
#             os.remove(filepath)
#         except Exception:
#             pass
#         return jsonify({'error': f'Error changing tone: {str(e)}'}), 500



@app.route('/api/audio-editor', methods=['POST'])
def audio_editor():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400

    data = request.form
    try:
        start_time = float(data.get('start_time', 0))
        end_time = float(data.get('end_time', 0))
    except Exception:
        start_time, end_time = 0.0, 0.0
    action = data.get('action', 'cut')

    file = request.files['audio']
    if not file:
        return jsonify({'error': 'No file selected'}), 400

    # Save even when filename has no extension; infer from mimetype
    filepath, ext, fmt = ensure_saved_file(file, default_prefix='edit')

    try:
        try:
            audio = AudioSegment.from_file(filepath, format=fmt)
        except Exception as e:
            return jsonify({'error': f'Could not decode audio (need FFmpeg?): {e}'}), 500

        # sanitize times
        if end_time < start_time:
            start_time, end_time = end_time, start_time
        duration_ms = len(audio)
        start_ms_req = max(0, int(start_time * 1000))
        end_ms_req = max(0, int(end_time * 1000))
        start_ms = min(start_ms_req, duration_ms)
        end_ms = min(max(end_ms_req, start_ms), duration_ms)

        if action == 'cut' and end_ms > start_ms:
            start_ms = int(start_time * 1000)
            end_ms = int(end_time * 1000)
            edited_audio = audio[start_ms:end_ms]
        elif action == 'trim':
            # Cut OUT the selected part and join the remaining parts
            if end_ms > start_ms:
                left = audio[:start_ms]
                right = audio[end_ms:]
                edited_audio = left + right
            else:
                edited_audio = audio
        elif action == 'fade_in':
            edited_audio = audio.fade_in(2000)
        elif action == 'fade_out':
            edited_audio = audio.fade_out(2000)
        else:
            edited_audio = audio

        # decide export format
        fmt_out = (request.form.get('format') or 'mp3').lower()
        if fmt_out not in {'mp3', 'm4a', 'wav'}:
            fmt_out = 'mp3'

        base_name = os.path.splitext(os.path.basename(filepath))[0]
        output_filename = f"edited_{action}_{base_name}.{fmt_out}"
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
        try:
            # Normalize and ensure proper format
            # Convert to stereo if mono
            if edited_audio.channels == 1:
                edited_audio = edited_audio.set_channels(2)
            
            # Set sample rate to standard if needed
            if edited_audio.frame_rate not in [44100, 48000]:
                edited_audio = edited_audio.set_frame_rate(44100)
            
            # Export using safe export function
            export_audio_safely(edited_audio, output_path, fmt_out)
        except Exception as e:
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'FFmpeg export failed: {e}. Please install FFmpeg and ensure it is in PATH.'}), 500

        try: os.remove(filepath)
        except: pass

        add_notification(session.get('email'), f"Audio processing successful ({action})", "success")
        return jsonify({
            'success': True,
            'filename': output_filename,
            'preview_url': url_for('preview_file', filename=output_filename),
            'download_url': url_for('download_file', filename=output_filename),
            'action': action,
            'start_time': start_time,
            'end_time': end_time,
            'message': f'Audio {action} completed successfully'
        })
    except Exception as e:
        try: os.remove(filepath)
        except: pass
        return jsonify({'error': f'Error editing audio: {str(e)}'}), 500

    # Should not reach here normally
    return jsonify({'error': 'Processing failed'}), 500


@app.route('/api/merge-audio', methods=['POST'])
def merge_audio():
    # Get all audio files from request
    audio_files = []
    index = 0
    while f'audio_{index}' in request.files:
        file = request.files[f'audio_{index}']
        if file and file.filename:
            audio_files.append(file)
        index += 1
    
    if len(audio_files) < 2:
        return jsonify({'error': 'Please select at least 2 files to merge'}), 400
    
    # Get output format
    output_fmt = (request.form.get('format') or 'mp3').lower()
    if output_fmt not in {'mp3', 'm4a', 'wav'}:
        output_fmt = 'mp3'
    
    filepaths = []
    try:
        # Save all files temporarily
        for file in audio_files:
            filepath, ext, fmt = ensure_saved_file(file, default_prefix='merge')
            filepaths.append((filepath, fmt))
        
        # Load all audio segments
        audio_segments = []
        for filepath, fmt in filepaths:
            try:
                segment = AudioSegment.from_file(filepath, format=fmt)
                audio_segments.append(segment)
            except Exception as e:
                # Clean up on error
                for fp, _ in filepaths:
                    try: os.remove(fp)
                    except: pass
                return jsonify({'error': f'Cannot read file {os.path.basename(filepath)}: {e}'}), 500
        
        # Concatenate all segments
        merged_audio = audio_segments[0]
        for segment in audio_segments[1:]:
            merged_audio = merged_audio + segment
        
        # Generate output filename
        base_name = f"merged_{len(audio_files)}files"
        output_filename = f"{base_name}.{output_fmt}"
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
        
        # Export merged audio
        try:
            # Normalize and ensure proper format
            # Convert to stereo if mono
            if merged_audio.channels == 1:
                merged_audio = merged_audio.set_channels(2)
            
            # Set sample rate to standard if needed
            if merged_audio.frame_rate not in [44100, 48000]:
                merged_audio = merged_audio.set_frame_rate(44100)
            
            # Export using safe export function
            export_audio_safely(merged_audio, output_path, output_fmt)
        except Exception as e:
            import traceback
            traceback.print_exc()
            # Clean up on error
            for fp, _ in filepaths:
                try: os.remove(fp)
                except: pass
            return jsonify({'error': f'FFmpeg export failed: {e}. Please install FFmpeg and ensure it is in PATH.'}), 500

        # Clean up temp files
        for fp, _ in filepaths:
            try: os.remove(fp)
            except: pass

        add_notification(session.get('email'), f"Audio merge successful ({len(audio_files)} files)", "success")
        return jsonify({
            'success': True,
            'filename': output_filename,
            'preview_url': url_for('preview_file', filename=output_filename),
            'download_url': url_for('download_file', filename=output_filename),
            'file_count': len(audio_files),
            'message': f'Successfully merged {len(audio_files)} files'
        })
    except Exception as e:
        # Clean up on error
        for fp, _ in filepaths:
            try: os.remove(fp)
            except: pass
        return jsonify({'error': f'Lỗi ghép nhạc: {str(e)}'}), 500


@app.route('/saved_files')
def saved_files_page():
    if 'email' not in session:
        flash("⚠️ Please login or register to view saved audio files!", "error")
        return redirect(url_for('login'))

    email = session['email']
    features = ["Track Separation", "Tone Changer", "Audio Editor", "Melody Recognition"]
    
    grouped = {feature: [] for feature in features}

    # === LẤY DỮ LIỆU FILE TỪ JSON ===
    json_files = get_user_files(email)
    saved_files[email] = json_files.copy()
    for f in json_files:
        feat = f.get("feature", "Khác")
        if feat not in grouped:
            grouped[feat] = []
        grouped[feat].append({
            "filename": f.get("filename", "unknown"),
            "feature": feat
        })

    return render_template('saved_files.html', grouped=grouped, user=session.get('user'))

@app.route('/saved_files/<feature_name>')
def saved_files_detail(feature_name):
    if 'email' not in session:
        flash("⚠️ Please login to view saved audio files!", "error")
        return redirect(url_for('login'))

    email = session['email']
    json_files = get_user_files(email)
    saved_files[email] = json_files.copy()
    feature_files = [f for f in json_files if f.get('feature') == feature_name]
    return render_template('saved_files_detail.html', feature_name=feature_name, files=feature_files)

@app.route('/save_file', methods=['POST'])
def save_file():
    is_ajax = request.headers.get('X-Requested-With') == 'XMLHttpRequest'
    if 'email' not in session:
        # Save current URL to return after login
        session['return_url'] = request.referrer or url_for('dashboard')
        session['pending_save'] = {
            'filename': request.form.get('filename', 'file_demo.wav'),
            'feature': request.form.get('feature', 'Khác')
        }
        flash("⚠️ Please login to save file!", "error")
        return redirect(url_for('login', next=request.referrer or url_for('dashboard')))

    filename = request.form.get('filename', 'file_demo.wav')
    feature = request.form.get('feature', 'Khác')
    email = session['email']
    
    # Check if there's a pending save after login
    pending = session.pop('pending_save', None)
    if pending:
        filename = pending.get('filename', filename)
        feature = pending.get('feature', feature)

    files_json = get_saved_files()
    user_files = files_json.get(email, [])
    if email not in saved_files:
        saved_files[email] = user_files.copy()

    # Check for duplicate before saving (JSON + cache)
    existing_file = next((f for f in user_files if f.get("feature") == feature and f.get("filename") == filename), None)
    if existing_file:
        message = f"File {filename} already exists in {feature}!"
        if is_ajax:
            return jsonify({"success": False, "error": message, "duplicate": True}), 400
        flash(f"⚠️ {message}", "warning")
        return redirect(request.referrer or url_for('saved_files_page'))

    saved_files[email].append({"feature": feature, "filename": filename})
    success_message = f"File {filename} saved to {feature}!"
    flash(f"💾 {success_message}", "success")
    add_notification(email, success_message, "success")

    # === LƯU FILE VÀO JSON ===
    save_file_record(email, feature, filename)
    # Sync cache after save
    saved_files[email] = get_user_files(email)

    # Return to the page where user came from (processing page) instead of saved_files_page
    # Check if there's a return_url in the request (from sessionStorage via hidden input or referrer)
    return_url = request.referrer or url_for('saved_files_page')
    
    if is_ajax:
        return jsonify({"success": True, "message": success_message})

    # If referrer is a processing page, redirect there with from_save parameter
    if return_url and return_url != url_for('saved_files_page') and not return_url.endswith('/saved_files'):
        return redirect(return_url)
    else:
        return redirect(url_for('saved_files_page') + '?from_save=1')

@app.route('/download_file/<filename>')
def download_user_file(filename):
    """
    Legacy route for compatibility - serves binary file directly (same as /download/).
    This ensures no HTML redirect happens, preventing HTML files from being saved as .mp3
    """
    # Use the same logic as download_file route to serve binary file
    # This prevents redirect which could cause HTML to be saved as audio file
    if 'email' not in session:
        return jsonify({
            'error': 'Authentication required',
            'login_required': True,
            'message': 'Please login to download files'
        }), 401
    
    # Secure filename to prevent path traversal
    filename = secure_filename(filename)
    
    file_path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
    
    # Verify file exists and is actually a file (not directory)
    if not os.path.exists(file_path) or not os.path.isfile(file_path):
        print(f"❌ File not found: {file_path}")
        return jsonify({'error': 'File not found'}), 404
    
    try:
        # Use helper function to serve file
        return serve_audio_file_download(file_path, filename)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Error serving file: {str(e)}'}), 500

@app.route('/delete_file/<feature>/<filename>', methods=['POST'])
def delete_file(feature, filename):
    if 'email' not in session:
        return redirect(url_for('login'))

    email = session['email']
    if email in saved_files:
        saved_files[email] = [
            f for f in saved_files[email]
            if not (f["feature"] == feature and f["filename"] == filename)
        ]
    flash(f"🗑️ File {filename} deleted from {feature}!", "info")
    add_notification(email, f"File {filename} deleted from {feature}", "info")

    # === XÓA TRONG JSON ===
    delete_file_record(email, feature, filename)
    saved_files[email] = get_user_files(email)

    return redirect(url_for('saved_files_detail', feature_name=feature))

@app.route('/preview/<filename>')
def preview_file(filename):
    """Preview file without authentication - for audio playback in browser"""
    file_path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
    if os.path.exists(file_path):
        # Determine mimetype based on file extension
        ext = filename.rsplit('.', 1)[-1].lower() if '.' in filename else 'mp3'
        mimetypes = {
            'mp3': 'audio/mpeg',
            'wav': 'audio/wav',
            'm4a': 'audio/mp4',
            'ogg': 'audio/ogg',
            'webm': 'audio/webm',
            'flac': 'audio/flac',
            'aac': 'audio/aac',
            'opus': 'audio/opus'
        }
        mimetype = mimetypes.get(ext, 'audio/mpeg')
        return send_file(file_path, mimetype=mimetype)
    return jsonify({'error': 'File not found'}), 404

@app.route('/download/<filename>')
def download_file(filename):
    """Download audio file - ensure binary file is returned, not HTML"""
    # Require authentication for downloads (same as save)
    if 'email' not in session:
        # Return JSON error instead of redirect to prevent browser from saving HTML as file
        # Frontend will handle redirect to login
        # return jsonify({
        #     'error': 'Authentication required',
        #     'login_required': True,
        #     'message': 'Please login to download files'
        # }), 401
                # Không trả HTML, chỉ trả JSON nhẹ cho frontend
        response = jsonify({'error': 'auth_required'})
        # Đảm bảo browser không tự động tải JSON này về .mp3
        response.headers['Content-Disposition'] = ''
        response.headers['Content-Type'] = 'application/json'
        return response, 401
    
    # Secure filename to prevent path traversal
    filename = secure_filename(filename)
    
    file_path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
    
    # Verify file exists and is actually a file (not directory)
    if not os.path.exists(file_path) or not os.path.isfile(file_path):
        print(f"❌ File not found: {file_path}")
        return jsonify({'error': 'File not found'}), 404
    
    try:
        # Use helper function to serve file (centralized logic)
        return serve_audio_file_download(file_path, filename)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"❌ Error serving file {filename}: {str(e)}")
        # Return JSON error, not HTML
        return jsonify({'error': f'Error serving file: {str(e)}'}), 500

# Admin functions
def is_admin(email):
    """Check if user is admin"""
    return email in ADMIN_EMAILS

@app.route('/admin')
def admin_dashboard():
    """Admin dashboard - user and file management"""
    if 'email' not in session:
        flash("⚠️ Please login!", "error")
        return redirect(url_for('login'))
    
    if not is_admin(session.get('email')):
        flash("⚠️ Access denied. Admin only!", "error")
        return redirect(url_for('dashboard'))
    
    # Get all users from JSON
    users = get_users()
    all_users = [{"email": email, "name": user.get("name", "")} for email, user in users.items()]
    
    # Get all files with timestamps from JSON
    files = get_saved_files()
    all_files = []
    for email, file_list in files.items():
        for f in file_list:
            all_files.append({
                "email": email,
                "filename": f.get("filename", "unknown"),
                "feature": f.get("feature", "Khác"),
                "timestamp": f.get("timestamp", time.time()),
                "_id": str(int(f.get("timestamp", time.time()) * 1000))  # Simple ID
            })
    
    # Calculate file ages (in minutes)
    current_time = time.time()
    for file in all_files:
        file_age = (current_time - file.get('timestamp', current_time)) / 60  # minutes
        file['age_minutes'] = int(file_age)
        file['will_delete_in'] = max(0, 30 - file['age_minutes'])
    
    feedback_entries = get_feedback_entries()
    feedback_entries.sort(key=lambda x: x.get('timestamp', 0), reverse=True)
    for entry in feedback_entries:
        entry['display_time'] = time.strftime('%Y-%m-%d %H:%M', time.localtime(entry.get('timestamp', time.time())))
        for response in entry.get('responses', []):
            response['display_time'] = time.strftime('%Y-%m-%d %H:%M', time.localtime(response.get('timestamp', time.time())))
    
    return render_template('admin.html', users=all_users, files=all_files, feedback=feedback_entries, user=session.get('user'))

@app.route('/admin/delete_user', methods=['POST'])
def admin_delete_user():
    """Delete user (admin only)"""
    if 'email' not in session or not is_admin(session.get('email')):
        return jsonify({'error': 'Unauthorized'}), 403
    
    user_email = request.form.get('email')
    if not user_email:
        return jsonify({'error': 'Email required'}), 400
    
    # Delete user from JSON
    users = get_users()
    if user_email in users:
        del users[user_email]
        save_json_file(USERS_FILE, users)
    
    # Delete user's files from JSON
    files = get_saved_files()
    if user_email in files:
        del files[user_email]
        save_json_file(FILES_FILE, files)
    
    # Delete from in-memory saved_files
    if user_email in saved_files:
        del saved_files[user_email]
    
    flash(f"User {user_email} deleted successfully", "success")
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/add_user', methods=['POST'])
def admin_add_user():
    """Add user (admin only)"""
    if 'email' not in session or not is_admin(session.get('email')):
        return jsonify({'error': 'Unauthorized'}), 403
    
    email = request.form.get('email')
    name = request.form.get('name')
    password = request.form.get('password')
    
    if not all([email, name, password]):
        flash("All fields required", "error")
        return redirect(url_for('admin_dashboard'))
    
    # Check if user exists
    existing_user = get_user(email)
    if existing_user:
        flash("User already exists", "error")
        return redirect(url_for('admin_dashboard'))
    
    # Add user to JSON
    user_data = {
        "email": email,
        "name": name,
        "password": password,
        "dob": "",
        "address": "",
        "created_at": time.time()
    }
    if not save_user(email, user_data):
        flash("Failed to add user to database", "error")
        return redirect(url_for('admin_dashboard'))
    
    flash(f"User {email} added successfully", "success")
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/delete_file', methods=['POST'])
def admin_delete_file():
    """Delete file (admin only)"""
    if 'email' not in session or not is_admin(session.get('email')):
        return jsonify({'error': 'Unauthorized'}), 403
    
    file_id = request.form.get('file_id')
    if not file_id:
        flash("File ID required", "error")
        return redirect(url_for('admin_dashboard'))
    
    files = get_saved_files()
    deleted = False
    for email, file_list in files.items():
        for f in list(file_list):
            if str(int(f.get('timestamp', 0) * 1000)) == file_id:
                file_list.remove(f)
                deleted = True
        files[email] = file_list
    
    if deleted:
        save_json_file(FILES_FILE, files)
        for email, file_list in files.items():
            saved_files[email] = file_list
        flash("File deleted successfully", "success")
    else:
        flash("File not found", "error")
    
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/feedback/respond', methods=['POST'])
def admin_feedback_respond():
    """Admin responds to user feedback"""
    if 'email' not in session or not is_admin(session.get('email')):
        flash("⚠️ Unauthorized", "error")
        return redirect(url_for('admin_dashboard'))

    feedback_id = request.form.get('feedback_id')
    response_text = (request.form.get('response') or '').strip()

    if not feedback_id or not response_text:
        flash("⚠️ Response cannot be empty", "error")
        return redirect(url_for('admin_dashboard') + '#feedback')

    entries = get_feedback_entries()
    entry_found = False

    for entry in entries:
        if entry.get('id') == feedback_id:
            entry_found = True
            responses = entry.get('responses', [])
            responses.append({
                'admin': session.get('email'),
                'message': response_text,
                'timestamp': time.time()
            })
            entry['responses'] = responses
            entry['status'] = 'answered'
            save_feedback_entries(entries)

            user_email = entry.get('email')
            if user_email:
                content = f"Admin response: {response_text}"
                add_update_entry("Feedback Response", content, email=user_email)
                add_notification_to_json(user_email, "You have a new feedback response", "info")
                flash("✅ Response sent to user", "success")
            else:
                flash("Response saved, but user email was not provided.", "warning")
            break

    if not entry_found:
        flash("⚠️ Feedback entry not found", "error")

    return redirect(url_for('admin_dashboard') + '#feedback')

# Auto-delete files older than 30 minutes
def cleanup_old_files():
    """Delete files older than 30 minutes"""
    current_time = time.time()
    thirty_minutes = 30 * 60  # 30 minutes in seconds
    
    # Find files older than 30 minutes from JSON
    try:
        files = get_saved_files()
        deleted_count = 0
        
        for email, file_list in list(files.items()):
            to_remove = []
            for f in file_list:
                timestamp = f.get("timestamp", current_time)
                if timestamp < current_time - thirty_minutes:
                    filename = f.get('filename')
                    
                    # Delete from OUTPUT_FOLDER
                    if filename:
                        file_path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
                        try:
                            if os.path.exists(file_path):
                                os.remove(file_path)
                        except:
                            pass
                    
                    to_remove.append(f)
                    deleted_count += 1
            
            # Remove old files from list
            for f in to_remove:
                file_list.remove(f)
        
        # Save updated files
        if deleted_count > 0:
            save_json_file(FILES_FILE, files)
        
        return deleted_count
    except Exception as e:
        print(f"⚠️ Cleanup failed: {e}")
        return 0

# Background thread to cleanup files
def background_cleanup():
    """Background thread to cleanup old files every 5 minutes"""
    while True:
        try:
            cleanup_old_files()
        except Exception as e:
            print(f"Cleanup error: {e}")
        time.sleep(300)  # Check every 5 minutes

# Start background cleanup thread
cleanup_thread = threading.Thread(target=background_cleanup, daemon=True)
cleanup_thread.start()

@app.context_processor
def inject_current_user_profile():
    email = session.get('email')
    profile = None
    if email:
        user = get_user(email) or {}
        created_at = user.get('created_at')
        created_display = ''
        if created_at:
            try:
                created_display = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(created_at))
            except Exception:
                created_display = str(created_at)
        profile = {
            'name': user.get('name') or session.get('user'),
            'email': email,
            'password': user.get('password', ''),
            'created_at': created_at,
            'created_at_display': created_display
        }
    return {'current_user_profile': profile}

if __name__ == '__main__':
    # Disable reloader on Windows to avoid WinError 10038 socket issue
    app.run(debug=True, host='0.0.0.0', port=5001, use_reloader=False)
