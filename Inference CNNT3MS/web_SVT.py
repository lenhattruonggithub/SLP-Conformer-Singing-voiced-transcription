"""
CNNT3MS Inference: YouTube URL → MIDI + TXT + Video (Fixed for Kaggle)
Overlapping Decoding với hop_size=2.56s, keep first 3.84s

HƯỚNG DẪN SỬ DỤNG TRÊN KAGGLE:
1. Cài đặt dependencies trong cell đầu tiên:
   !pip install -q demucs scipy soundfile pretty_midi yt-dlp
   !apt-get update -qq && apt-get install -y -qq fluidsynth ffmpeg

2. Upload model checkpoint (HT3MS_checkpoint_latest.pth) vào /kaggle/working/

3. Chạy inference:
   from inference import transcribe_youtube
   notes, txt_file, midi_file, video_file = transcribe_youtube(
       youtube_url="https://www.youtube.com/watch?v=...",
       model_path="/kaggle/working/HT3MS_checkpoint_latest.pth",
       output_dir='/kaggle/working/output',
       device='cuda',  # hoặc 'cpu'
       batch_size=8,
       create_video=True
   )

LƯU Ý:
- Kaggle có giới hạn thời gian chạy (9 giờ cho GPU, 12 giờ cho CPU)
- Video output có thể tốn nhiều storage
- Code sẽ tự động cài đặt dependencies nếu thiếu
"""
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import librosa
import math
from collections import defaultdict
import mido
from mido import MidiFile, MidiTrack, Message, MetaMessage
import subprocess
import os
import soundfile as sf
import shutil
import gc
from scipy.signal import butter, sosfiltfilt
from demucs.separate import main as demucs_separate

# ===== CONSTANTS =====
SR = 16000
N_FFT = 2048
HOP_LENGTH = 160
SEGMENT_LENGTH = 5.12
TIME_RES = 0.01
MAX_TIME_TOKENS = int(SEGMENT_LENGTH / TIME_RES) + 1
PITCH_TOKENS = 128
VALUE_TOKENS = 32
SPECIAL_TOKENS = 3

SOS_TOKEN = 0
PAD_TOKEN = 1
EOS_TOKEN = 2
TIME_START = SPECIAL_TOKENS
PITCH_START = TIME_START + MAX_TIME_TOKENS
VALUE_START = PITCH_START + PITCH_TOKENS
VOCAB_SIZE = VALUE_START + VALUE_TOKENS
SPEC_FREQ = N_FFT // 2 + 1

# Device detection - Force GPU if available
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    torch.cuda.set_device(0)  # Set default GPU device
else:
    DEVICE = torch.device("cpu")
# ===== HELPER FUNCTIONS =====
def is_time_token(tok: int) -> bool:
    return TIME_START <= tok < PITCH_START


def is_pitch_token(tok: int) -> bool:
    return PITCH_START <= tok < VALUE_START


def is_value_token(tok: int) -> bool:
    return VALUE_START <= tok < VOCAB_SIZE


# ===== POSITIONAL ENCODING =====
class PositionalEncoding(nn.Module):
    def __init__(self, d_model=512, max_len=5000, dropout=0.1):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ===== POSITIONAL ENCODING =====
class PositionalEncoding(nn.Module):
    def __init__(self, d_model=512, max_len=5000, dropout=0.1):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ✅ FIX 1: CNN ĐƠN GIẢN HÓA - Không pool time dimension quá nhiều
class SimpleCNNFeatureExtractor(nn.Module):
    """
    CNN đơn giản: Chỉ giảm frequency dimension, GIỮ NGUYÊN time dimension
    """
    def __init__(self, d_model=512, dropout=0.1):
        super().__init__()
        
        # Input: [B, 1, 1025, T]
        self.conv_layers = nn.Sequential(
            # Block 1: 1025 → 512 (freq only)
            nn.Conv2d(1, 64, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # ✅ Chỉ pool freq
            nn.Dropout2d(dropout * 0.5),
            
            # Block 2: 512 → 256
            nn.Conv2d(64, 128, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            nn.Dropout2d(dropout * 0.5),
            
            # Block 3: 256 → 128
            nn.Conv2d(128, 256, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            # nn.Dropout2d(dropout * 0.5),
            
            # Block 4: 128 → 64
            nn.Conv2d(256, 256, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            # Output: [B, 256, 64, T]  ✅ T không đổi!
        )
        
        # 256 channels * 64 freq bins = 16,384 → 512
        self.projection = nn.Sequential(
            nn.Linear(256 * 64, d_model),
            nn.LayerNorm(d_model),  # ✅ Thêm LayerNorm để stable
            nn.Dropout(dropout)
        )
        
        # ✅ Khởi tạo cẩn thận
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)  # ✅ Giảm gain
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
    def forward(self, x):
        """
        Args:
            x: [B, 1, F, T] or [B, F, T]
        Returns:
            [B, T, d_model]  ✅ Time dimension không đổi!
        """
        if x.dim() == 3:
            x = x.unsqueeze(1)  # [B, 1, F, T]
        
        # CNN
        x = self.conv_layers(x)  # [B, 256, 64, T]
        
        # Reshape: [B, 256, 64, T] → [B, T, 256*64]
        B, C, F, T = x.shape
        x = x.permute(0, 3, 1, 2)  # [B, T, 256, 64]
        x = x.reshape(B, T, C * F)  # [B, T, 16384]
        
        # Project
        x = self.projection(x)  # [B, T, 512]
        
        return x


# ✅ FIX 3: MODEL VỚI CNN MỚI
class CNNT3MSModel(nn.Module):
    def __init__(self, vocab_size=676, d_model=512, nhead=8,
                 encoder_layers=12, decoder_layers=8,
                 d_ff=2048, dropout=0.1, cnn_type='lightweight'):
        super().__init__()
        
        # ✅ CHỌN CNN TYPE
        
        if cnn_type == 'simple':
            self.src_embed = SimpleCNNFeatureExtractor(d_model, dropout)
        else:
            # Fallback to Linear (safest)
            self.src_embed = nn.Sequential(
                nn.Linear(1025, d_model),
                nn.LayerNorm(d_model),
                nn.Dropout(dropout)
            )
        
        self.tgt_embed = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, 5000, dropout)

        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, d_ff, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, encoder_layers)

        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, d_ff, dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, decoder_layers)

        self.fc_out = nn.Linear(d_model, vocab_size)

        # ✅ Khởi tạo output layer
        nn.init.xavier_uniform_(self.fc_out.weight, gain=0.5)
        nn.init.zeros_(self.fc_out.bias)
        
        # ✅ Khởi tạo embedding
        nn.init.normal_(self.tgt_embed.weight, mean=0.0, std=0.02)

    def generate_square_subsequent_mask(self, sz, device):
        mask = torch.triu(torch.ones(sz, sz, device=device), diagonal=1).bool()
        return mask

    def forward(self, src, tgt, src_key_padding_mask=None, tgt_key_padding_mask=None):
        """
        Args:
            src: [B, 1, F, T] hoặc [B, F, T]
            tgt: [B, L]
        """
        # ✅ CNN sẽ tự handle input format
        src = self.src_embed(src)  # [B, T, d_model]
        src = self.pos_encoder(src)
        
        # ✅ src_key_padding_mask KHÔNG CẦN adjust vì T không đổi!
        memory = self.encoder(src, src_key_padding_mask=src_key_padding_mask)

        tgt = self.pos_encoder(self.tgt_embed(tgt))
        tgt_mask = self.generate_square_subsequent_mask(tgt.size(1), tgt.device)

        out = self.decoder(
            tgt, memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask
        )
        return self.fc_out(out)




# ===== AUTOREGRESSIVE DECODING =====
def build_mask_for_next_token(prev_token: int, pre_prev_token: int, last_time_idx: int,
                              device) -> torch.Tensor:
    allow = torch.zeros(VOCAB_SIZE, dtype=torch.bool, device=device)

    if prev_token == SOS_TOKEN:
        allow[TIME_START:PITCH_START] = True
        allow[EOS_TOKEN] = True
    elif is_time_token(prev_token):
        if is_pitch_token(pre_prev_token):
            allow[VALUE_START:VOCAB_SIZE] = True
        else:
            allow[PITCH_START:VALUE_START] = True
    elif is_pitch_token(prev_token):
        allow[TIME_START + last_time_idx + 1: PITCH_START] = True
    elif is_value_token(prev_token):
        allow[TIME_START + last_time_idx: PITCH_START] = True
        allow[EOS_TOKEN] = True
    else:
        allow[PAD_TOKEN] = True
    return allow


def autoregressive_decode_batch(model, spec, spec_mask, max_len: int = 512):
    """Vectorized optimized decoding with early stop and masking."""
    device = spec.device
    B = spec.size(0)
    generated = torch.full((B, 1), SOS_TOKEN, dtype=torch.long, device=device)
    last_time_idx = torch.zeros(B, dtype=torch.long, device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)

    dtype = next(model.parameters()).dtype
    min_value = torch.finfo(dtype).min / 2
    max_value = torch.finfo(dtype).max / 2

    for step in range(max_len):
        if finished.all():
            break

        logits = model(spec, generated, src_key_padding_mask=spec_mask)
        step_logits = logits[:, -1, :].clone()

        step_logits[finished, :] = min_value
        step_logits[finished, PAD_TOKEN] = max_value

        for i in range(B):
            if finished[i]:
                continue

            prev_token = int(generated[i, -1].item())
            pre_prev_token = int(generated[i, -2].item()) if generated.size(1) > 1 else SOS_TOKEN
            allow = build_mask_for_next_token(prev_token, pre_prev_token, int(last_time_idx[i].item()), device)
            step_logits[i, ~allow] = min_value

        next_tok = step_logits.argmax(-1)
        finished = finished | (next_tok == EOS_TOKEN)
        generated = torch.cat([generated, next_tok.unsqueeze(1)], dim=1)

        time_mask = (next_tok >= TIME_START) & (next_tok < PITCH_START) & ~finished
        if time_mask.any():
            new_times = next_tok[time_mask] - TIME_START
            last_time_idx[time_mask] = torch.maximum(last_time_idx[time_mask], new_times)

    return generated


def decode_tokens_to_notes(tokens):
    notes = []
    tokens = tokens.cpu().numpy() if isinstance(tokens, torch.Tensor) else tokens
    i = 0
    while i < len(tokens):
        if tokens[i] in [EOS_TOKEN, PAD_TOKEN]:
            break
        if tokens[i] == SOS_TOKEN:
            i += 1
            continue
        if i + 3 < len(tokens):
            time_on, pitch, time_off, value = tokens[i:i + 4]
            if (is_time_token(time_on) and is_pitch_token(pitch) and
                    is_time_token(time_off) and is_value_token(value)):
                onset = (time_on - TIME_START) * TIME_RES
                offset = (time_off - TIME_START) * TIME_RES
                if offset > onset:
                    notes.append((onset, offset, pitch - PITCH_START, value - VALUE_START + 1))
            i += 4
        else:
            break
    return notes


# ===== DEMUCS + FILTER =====
def traditional_noise_filter(y, sr=16000, highpass_cutoff=100, lowpass_cutoff=7500, gate_threshold=-50, gate_release=0.1):
    """Filter noise from audio"""
    try:
        nyquist = sr / 2
        if highpass_cutoff <= 0 or highpass_cutoff >= nyquist:
            raise ValueError(f"highpass_cutoff ({highpass_cutoff}) must be 0 < cutoff < {nyquist}")
        if lowpass_cutoff <= 0 or lowpass_cutoff >= nyquist:
            raise ValueError(f"lowpass_cutoff ({lowpass_cutoff}) must be 0 < cutoff < {nyquist}")
        
        sos_high = butter(5, highpass_cutoff / nyquist, btype='high', output='sos')
        y = sosfiltfilt(sos_high, y)
        sos_low = butter(5, lowpass_cutoff / nyquist, btype='low', output='sos')
        y = sosfiltfilt(sos_low, y)
        abs_y = np.abs(y)
        db = librosa.amplitude_to_db(abs_y)
        gate_mask = db > gate_threshold
        release_samples = int(gate_release * sr)
        gate_mask = np.convolve(gate_mask.astype(float), np.ones(release_samples)/release_samples, mode='same') > 0.5
        y = y * gate_mask
        return y
    except Exception as e:
        print(f"❌ Error in traditional_noise_filter: {e}")
        return y


def process_audio_with_demucs(audio_path, output_path, sr=16000, use_filter=True, 
                                demucs_out_dir=None, save_no_vocal=False, no_vocal_output_path=None):
    """
    Process audio with Demucs to extract vocals and apply filter.
    Also saves no_vocal (accompaniment) if requested to avoid re-processing.

    Args:
        audio_path: Input audio file
        output_path: Output path for processed vocal audio
        sr: Sample rate
        use_filter: Whether to apply noise filter
        demucs_out_dir: Custom demucs output directory (if None, auto-generated)
        save_no_vocal: Whether to save no_vocal audio for later use
        no_vocal_output_path: Path to save no_vocal audio (if save_no_vocal=True)

    Returns:
        output_path: Path to processed vocal audio
        no_vocal_path: Path to no_vocal audio (if save_no_vocal=True), else None
    """
    print(f"\n🎤 Processing audio with Demucs...")

    # Use provided demucs_out_dir or create one
    if demucs_out_dir is None:
        demucs_out_dir = os.path.join(os.path.dirname(output_path), 'demucs_out')

    # Clear old Demucs output if exists
    if os.path.exists(demucs_out_dir):
        try:
            shutil.rmtree(demucs_out_dir)
        except Exception as e:
            print(f"⚠️ Warning: Could not clear demucs_out: {e}")

    temp_audio_name = os.path.basename(audio_path).replace('.wav', '')
    demucs_args = ['-n', 'htdemucs', '--two-stems=vocals', f'--out={demucs_out_dir}', audio_path]
    print(f"   Running Demucs: {' '.join(demucs_args)}")

    # ✅ FIX: use subprocess to call demucs safely
    try:
        import subprocess
        cmd = ["python", "-m", "demucs"] + demucs_args
        print("   🧠 Running Demucs via subprocess:")
        print("   >", " ".join(cmd))

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"❌ Demucs error:\n{result.stderr}")
            raise RuntimeError("Demucs failed to separate audio.")
    except Exception as e:
        print(f"❌ Error running Demucs: {e}")
        raise

    # Locate Demucs output directory
    demucs_output_dir = os.path.join(demucs_out_dir, 'htdemucs', temp_audio_name)
    if not os.path.exists(demucs_output_dir):
        # Try alternative path
        demucs_output_dir = os.path.join(demucs_out_dir, 'htdemucs', os.path.basename(audio_path).replace('.wav', ''))

    # Get vocal file
    vocal_path = os.path.join(demucs_output_dir, 'vocals.wav')
    if not os.path.exists(vocal_path):
        raise FileNotFoundError(f"Vocal file not found: {vocal_path}")

    print(f"✅ Found vocal: {vocal_path}")

    y_vocal, _ = librosa.load(vocal_path, sr=sr)
    print(f"   Loaded vocal, length: {len(y_vocal)/sr:.2f}s")

    if use_filter:
        y_processed = traditional_noise_filter(y_vocal, sr=sr)
        print(f"✅ Applied noise filter")
    else:
        y_processed = y_vocal
        print(f"✅ Skipped filter")

    sf.write(output_path, y_processed, sr)
    print(f"✅ Saved processed audio: {output_path}")

    # Get no_vocal file if requested
    no_vocal_path = None
    if save_no_vocal:
        possible_names = ['no_vocals.wav', 'accompaniment.wav', 'other.wav']
        for name in possible_names:
            test_path = os.path.join(demucs_output_dir, name)
            if os.path.exists(test_path):
                no_vocal_path = test_path
                break

        if no_vocal_path is None and os.path.exists(demucs_output_dir):
            files = os.listdir(demucs_output_dir)
            for file in files:
                if file.endswith('.wav') and 'vocal' not in file.lower():
                    no_vocal_path = os.path.join(demucs_output_dir, file)
                    break

        if no_vocal_path and os.path.exists(no_vocal_path):
            print(f"✅ Found no_vocal: {no_vocal_path}")
            if no_vocal_output_path:
                y_no_vocal, current_sr = librosa.load(no_vocal_path, sr=None, mono=True)
                target_sr = 44100  # Use 44100 for video (standard)
                if current_sr != target_sr:
                    y_no_vocal = librosa.resample(y_no_vocal, orig_sr=current_sr, target_sr=target_sr)
                sf.write(no_vocal_output_path, y_no_vocal, target_sr)
                print(f"✅ Saved no_vocal audio: {no_vocal_output_path}")
                no_vocal_path = no_vocal_output_path
            else:
                print(f"⚠️ No output path specified for no_vocal, using original path")
        else:
            print(f"⚠️ Could not find no_vocal file in {demucs_output_dir}")
            no_vocal_path = None

    # Clean up
    if not save_no_vocal:
        try:
            shutil.rmtree(demucs_out_dir)
            print(f"✅ Cleaned up Demucs output")
        except Exception as e:
            print(f"⚠️ Warning: Could not clean up demucs_out: {e}")
    else:
        print(f"✅ Keeping Demucs output for reuse")

    gc.collect()
    return output_path, no_vocal_path



# ===== YOUTUBE DOWNLOAD =====
def get_youtube_title(youtube_url, retries=2):
    """Get YouTube video title using yt-dlp with retry"""
    try:
        subprocess.run(['yt-dlp', '--version'], check=True, capture_output=True)
    except:
        print("Installing yt-dlp...")
        subprocess.run(['pip', 'install', '-q', 'yt-dlp'], check=True)
    
    # Build command with options to bypass bot detection
    # cmd = [
    #     'yt-dlp',
    #     '--get-title',
    #     '--no-warnings',
    #     '--extractor-args', 'youtube:player_client=android',
    #     '--user-agent', 'Mozilla/5.0 (Linux; Android 10; SM-G973F) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.120 Mobile Safari/537.36',
    #     youtube_url
    # ]
    cmd = [
        'python', '-m', 'yt_dlp',
        '--get-title',
        '--no-warnings',
        '--extractor-args', 'youtube:player_client=android',
        '--user-agent',
        'Mozilla/5.0 (Linux; Android 10; SM-G973F) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.120 Mobile Safari/537.36',
        '--cookies', 'www.youtube.com_cookies.txt',
        youtube_url
    ]

    # Try with cookies if available
    cookies_paths = [
        '/kaggle/working/cookies.txt',
        '/kaggle/input/cookies/cookies.txt',
        'cookies.txt'
    ]
    
    for cookies_path in cookies_paths:
        if os.path.exists(cookies_path):
            cmd.insert(-1, '--cookies')
            cmd.insert(-1, cookies_path)
            break
    
    for attempt in range(retries):
        if attempt > 0:
            import time
            time.sleep(2 ** attempt)
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            title = result.stdout.strip()
            if title:
                return title
        
        if attempt == retries - 1:
            print(f"⚠️ Could not get title: {result.stderr if result.stderr else 'Unknown error'}")
    
    return None


def sanitize_filename(name, max_length=100):
    """Sanitize string to be a valid filename/directory name"""
    import re
    # Remove or replace invalid characters
    name = re.sub(r'[<>:"/\\|?*]', '_', name)
    # Remove leading/trailing spaces and dots
    name = name.strip(' .')
    # Replace multiple spaces/underscores with single underscore
    name = re.sub(r'[_\s]+', '_', name)
    # Truncate if too long
    if len(name) > max_length:
        name = name[:max_length].rstrip('_')
    # Ensure not empty
    if not name:
        name = "untitled"
    return name


def download_youtube_audio(youtube_url, output_path='audio.wav', retries=3):
    """Download audio from YouTube using yt-dlp with retry and bot detection bypass"""
    print(f"🎵 Downloading audio from YouTube...")

    try:
        subprocess.run(['yt-dlp', '--version'], check=True, capture_output=True)
    except:
        print("Installing yt-dlp...")
        subprocess.run(['pip', 'install', '-q', 'yt-dlp'], check=True)

    # Build command with options to bypass bot detection
    cmd = [
        'python', '-m', 'yt_dlp',
        '-x',
        '--audio-format', 'wav',
        '--audio-quality', '0',
        '--extractor-args', 'youtube:player_client=android',  # Use Android client to bypass restrictions
        '--user-agent', 'Mozilla/5.0 (Linux; Android 10; SM-G973F) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.120 Mobile Safari/537.36',
        '--no-warnings',
        '-o', output_path.replace('.wav', '.%(ext)s'),
        youtube_url
    ]
    
    # Try with cookies if available (for Kaggle, user can upload cookies.txt)
    cookies_paths = [
        '/kaggle/working/cookies.txt',
        '/kaggle/input/cookies/cookies.txt',
        'cookies.txt'
    ]
    
    for cookies_path in cookies_paths:
        if os.path.exists(cookies_path):
            cmd.insert(-1, '--cookies')
            cmd.insert(-1, cookies_path)
            print(f"   Using cookies from: {cookies_path}")
            break

    # Retry logic
    for attempt in range(retries):
        if attempt > 0:
            wait_time = 2 ** attempt  # Exponential backoff: 2s, 4s, 8s
            print(f"   Retrying in {wait_time} seconds... (attempt {attempt + 1}/{retries})")
            import time
            time.sleep(wait_time)
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            # Check if file was actually created
            if os.path.exists(output_path):
                print(f"✅ Downloaded: {output_path}")
                return output_path
            else:
                # Try to find the file with different extension
                base_name = output_path.replace('.wav', '')
                for ext in ['.wav', '.m4a', '.mp3', '.opus']:
                    if os.path.exists(base_name + ext):
                        if base_name + ext != output_path:
                            os.rename(base_name + ext, output_path)
                        print(f"✅ Downloaded: {output_path}")
                        return output_path
        
        # If this is the last attempt, show the error
        if attempt == retries - 1:
            error_msg = result.stderr if result.stderr else result.stdout
            print(f"❌ Failed to download after {retries} attempts")
            print(f"   Error: {error_msg}")
            
            # Provide helpful suggestions
            if "429" in error_msg or "Too Many Requests" in error_msg:
                print("\n💡 Suggestions to fix HTTP 429 error:")
                print("   1. Wait a few minutes and try again")
                print("   2. Use cookies from your browser:")
                print("      - Install browser extension to export cookies")
                print("      - Save as cookies.txt in /kaggle/working/")
                print("   3. Try using a different YouTube URL or video")
            elif "bot" in error_msg.lower() or "cookies" in error_msg.lower():
                print("\n💡 YouTube is blocking requests. Try:")
                print("   1. Export cookies from your browser")
                print("   2. Upload cookies.txt to /kaggle/working/")
                print("   3. See: https://github.com/yt-dlp/yt-dlp/wiki/FAQ#how-do-i-pass-cookies-to-yt-dlp")
            
            raise RuntimeError(f"Failed to download after {retries} attempts: {error_msg}")

    return output_path


def download_youtube_video(youtube_url, output_path='video.mp4', retries=3):
    """Download video from YouTube using yt-dlp with retry and bot detection bypass"""
    print(f"🎬 Downloading video from YouTube...")

    try:
        subprocess.run(['yt-dlp', '--version'], check=True, capture_output=True)
    except:
        print("Installing yt-dlp...")
        subprocess.run(['pip', 'install', '-q', 'yt-dlp'], check=True)

    # Build command with options to bypass bot detection
    cmd = [
        'python', '-m', 'yt_dlp',
        '-f', 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
        '--extractor-args', 'youtube:player_client=android',  # Use Android client
        '--user-agent', 'Mozilla/5.0 (Linux; Android 10; SM-G973F) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.120 Mobile Safari/537.36',
        '--no-warnings',
        '-o', output_path.replace('.mp4', '.%(ext)s'),
        youtube_url
    ]
    
    # Try with cookies if available
    cookies_paths = [
        '/kaggle/working/cookies.txt',
        '/kaggle/input/cookies/cookies.txt',
        'cookies.txt'
    ]
    
    for cookies_path in cookies_paths:
        if os.path.exists(cookies_path):
            cmd.insert(-1, '--cookies')
            cmd.insert(-1, cookies_path)
            print(f"   Using cookies from: {cookies_path}")
            break

    # Retry logic
    for attempt in range(retries):
        if attempt > 0:
            wait_time = 2 ** attempt
            print(f"   Retrying in {wait_time} seconds... (attempt {attempt + 1}/{retries})")
            import time
            time.sleep(wait_time)
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            base_name = output_path.replace('.mp4', '')
            for ext in ['.mp4', '.webm', '.mkv']:
                if os.path.exists(base_name + ext):
                    if base_name + ext != output_path:
                        os.rename(base_name + ext, output_path)
                    print(f"✅ Downloaded video: {output_path}")
                    return output_path
        
        # If this is the last attempt, show the error
        if attempt == retries - 1:
            error_msg = result.stderr if result.stderr else result.stdout
            print(f"❌ Failed to download video after {retries} attempts")
            print(f"   Error: {error_msg}")
            raise RuntimeError(f"Failed to download video after {retries} attempts: {error_msg}")

    return output_path


# ===== OVERLAPPING DECODING =====
def create_overlapping_segments(audio_path, hop_size=2.56, segment_length=5.12, sr=16000):
    """Create overlapping audio segments"""
    print(f"📊 Loading audio: {audio_path}")
    audio, _ = librosa.load(audio_path, sr=sr, mono=True)
    duration = len(audio) / sr

    print(f"   Duration: {duration:.2f}s")
    print(f"   Creating overlapping segments (hop={hop_size}s, length={segment_length}s)...")

    segments = []
    keep_duration = segment_length - 1.28

    start_times = np.arange(0, duration - 1.0, hop_size)
    for start_t in start_times:
        end_t = min(start_t + segment_length, duration)
        if end_t - start_t < 2.0:
            continue

        start_sample = int(start_t * sr)
        end_sample = int(end_t * sr)
        audio_segment = audio[start_sample:end_sample]

        spec = np.abs(librosa.stft(audio_segment, n_fft=N_FFT, hop_length=HOP_LENGTH))
        spec = np.log1p(spec)
        spec = torch.tensor(spec).float().unsqueeze(0)

        segments.append({
            'spec': spec,
            'start_time': start_t,
            'end_time': end_t,
            'keep_until': start_t + keep_duration
        })

    print(f"   Created {len(segments)} segments")
    return segments


def merge_overlapping_notes(all_notes):
    """Merge overlapping predictions, removing duplicates"""
    if len(all_notes) == 0:
        return []

    sorted_notes = sorted(all_notes, key=lambda x: x[0])

    unique_notes = []
    for note in sorted_notes:
        is_duplicate = False
        for existing in unique_notes:
            if (abs(note[0] - existing[0]) < 0.01 and note[2] == existing[2]):
                is_duplicate = True
                break
        if not is_duplicate:
            unique_notes.append(note)

    return unique_notes


def inference_overlapping(model, segments, device='cuda', batch_size=8):
    """Run inference with overlapping decoding"""
    print(f"\n🚀 Running inference with overlapping decoding...")
    model.eval()

    all_notes = []

    with torch.no_grad():
        for i in range(0, len(segments), batch_size):
            batch_segments = segments[i:i + batch_size]

            specs = [s['spec'] for s in batch_segments]
            max_time = max(s.shape[2] for s in specs)

            padded_specs = []
            spec_masks = []
            for s in specs:
                pad_width = max_time - s.shape[2]
                padded = F.pad(s, (0, pad_width), mode='constant', value=0)
                padded_specs.append(padded)
                mask = torch.zeros(max_time, dtype=torch.bool)
                mask[s.shape[2]:] = True
                spec_masks.append(mask)

            specs_batch = torch.stack(padded_specs).to(device)
            masks_batch = torch.stack(spec_masks).to(device)

            gen = autoregressive_decode_batch(model, specs_batch, masks_batch, max_len=512)

            for j, segment in enumerate(batch_segments):
                pred_notes = decode_tokens_to_notes(gen[j])

                for onset, offset, pitch, value in pred_notes:
                    global_onset = onset + segment['start_time']
                    global_offset = offset + segment['start_time']

                    if global_onset < segment['keep_until']:
                        all_notes.append((global_onset, global_offset, pitch, value))

            if (i // batch_size + 1) % 5 == 0:
                print(f"   Processed {i + len(batch_segments)}/{len(segments)} segments")

    print(f"   Raw predictions: {len(all_notes)} notes")
    merged_notes = merge_overlapping_notes(all_notes)
    print(f"   After merging: {len(merged_notes)} notes")

    return merged_notes


# ===== MIDI TO AUDIO (TRUMPET) =====
def install_kaggle_dependencies():
    """Install dependencies for Kaggle environment"""
    import sys
    
    is_kaggle = os.path.exists('/kaggle/working')
    
    if is_kaggle:
        print("🔧 Detected Kaggle environment, installing dependencies...")
        
        try:
            subprocess.run(['fluidsynth', '--version'], check=True, capture_output=True)
            print("✅ fluidsynth already installed")
        except:
            print("   Installing fluidsynth...")
            subprocess.run(['apt-get', 'update', '-qq'], check=True, capture_output=True)
            subprocess.run(['apt-get', 'install', '-y', '-qq', 'fluidsynth'], check=True, capture_output=True)
            print("✅ fluidsynth installed")
        
        try:
            subprocess.run(['ffmpeg', '-version'], check=True, capture_output=True)
            print("✅ ffmpeg already available")
        except:
            print("   Installing ffmpeg...")
            subprocess.run(['apt-get', 'install', '-y', '-qq', 'ffmpeg'], check=True, capture_output=True)
            print("✅ ffmpeg installed")
        
        try:
            import pretty_midi
            print("✅ pretty_midi already installed")
        except ImportError:
            print("   Installing pretty_midi...")
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pretty_midi'], check=True)
            print("✅ pretty_midi installed")


# ===== MIDI INSTRUMENT PROGRAMS =====
INSTRUMENT_PROGRAMS = {
    'trumpet': 56,
    'trombone': 57,
    'french_horn': 60,
    'violin': 40,
    'cello': 42,
    'flute': 73,
    'oboe': 68,
    'clarinet': 71,
    'saxophone': 64,
    'piano': 0,
    'acoustic_guitar': 24,
    'electric_guitar': 29,
}

def download_soundfont_if_needed():
    """Download FluidR3_GM soundfont if not available"""
    soundfont_paths = [
        'D:\MYCODE2\Projects\soundfonts\FluidR3_GM.sf2',
        '/usr/share/sounds/sf2/FluidR3_GM.sf2',
        '/usr/share/sounds/sf2/default.sf2',
    ]
    
    for sf_path in soundfont_paths:
        if os.path.exists(sf_path):
            return sf_path
    
    # Try to download on Kaggle
    if os.path.exists('/kaggle/working'):
        print("   Downloading FluidR3_GM soundfont...")
        try:
            os.makedirs('/kaggle/working/soundfonts', exist_ok=True)
            # Try to download from common sources
            import urllib.request
            soundfont_url = "https://member.keymusician.com/Member/FluidR3_GM/FluidR3_GM.sf2"
            target_path = '/kaggle/working/soundfonts/FluidR3_GM.sf2'
            try:
                urllib.request.urlretrieve(soundfont_url, target_path)
                if os.path.exists(target_path):
                    print(f"   ✅ Downloaded soundfont to {target_path}")
                    return target_path
            except:
                pass
        except Exception as e:
            print(f"   ⚠️ Could not download soundfont: {e}")
    
    return None


def midi_to_instrument_audio(midi_path, output_audio_path, instrument='trumpet', sr=44100):
    """Convert MIDI to instrument audio using fluidsynth with soundfont"""
    print(f"\n🎵 Rendering MIDI to {instrument} audio...")
    
    try:
        install_kaggle_dependencies()
    except Exception as e:
        print(f"⚠️ Warning: Could not install all dependencies: {e}")
    
    program = INSTRUMENT_PROGRAMS.get(instrument.lower(), 56)  # Default to trumpet
    print(f"   Instrument: {instrument} (MIDI program: {program})")
    
    # Find or download soundfont
    soundfont = download_soundfont_if_needed()
    
    if soundfont:
        print(f"   Using soundfont: {soundfont}")
    else:
        print(f"   ⚠️ Warning: No soundfont found, audio quality may be poor")
    
    # Use fluidsynth directly for better quality
    print(f"   Using fluidsynth for {instrument} rendering...")
    try:
        result = subprocess.run(['fluidsynth', '--version'], capture_output=True, text=True)
    except FileNotFoundError:
        raise RuntimeError("fluidsynth is required for MIDI rendering. Install with: apt-get install fluidsynth")
    
    # Build fluidsynth command
    cmd = [
        'fluidsynth',
        '-F', output_audio_path,  # Output file
        '-r', str(sr),  # Sample rate
        '-g', '1.0',  # Gain
        '-n',  # No shell (non-interactive)
        '-q',  # Quiet mode
    ]
    
    if soundfont:
        cmd.extend(['-i', soundfont])  # Input soundfont
    else:
        # Try default system soundfont
        default_sf = '/usr/share/sounds/sf2/default.sf2'
        if os.path.exists(default_sf):
            cmd.extend(['-i', default_sf])
        else:
            print(f"   ⚠️ Warning: No soundfont available, using default synthesizer")
    
    cmd.append(midi_path)  # Input MIDI file
    
    print(f"   Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"   ❌ fluidsynth error: {result.stderr}")
        # Try with pretty_midi as fallback
        print(f"   Trying pretty_midi as fallback...")
        try:
            import pretty_midi
            pm = pretty_midi.PrettyMIDI(midi_path)
            
            # Set instrument program for all instruments
            for instrument_obj in pm.instruments:
                instrument_obj.program = program
            
            # Try to use fluidsynth if available
            if soundfont:
                try:
                    audio_data = pm.fluidsynth(fs=sr, sf2_path=soundfont)
                except:
                    audio_data = pm.synthesize(fs=sr)
            else:
                audio_data = pm.synthesize(fs=sr)
            
            # Apply gentle enhancement
            audio_data = apply_audio_enhancement(audio_data, sr=sr)
            sf.write(output_audio_path, audio_data, sr)
            print(f"✅ Rendered {instrument} audio using pretty_midi: {output_audio_path}")
            return output_audio_path
        except Exception as e:
            print(f"   ❌ pretty_midi also failed: {e}")
            raise RuntimeError(f"Could not render MIDI to audio: {result.stderr}")
    
    if not os.path.exists(output_audio_path):
        raise RuntimeError("fluidsynth did not create output file")
    
    # Apply audio enhancement
    audio, _ = librosa.load(output_audio_path, sr=sr)
    audio = apply_audio_enhancement(audio, sr=sr)
    sf.write(output_audio_path, audio, sr)
    
    print(f"✅ Rendered {instrument} audio: {output_audio_path}")
    return output_audio_path


def apply_audio_enhancement(audio, sr=44100):
    """Enhance MIDI audio quality with gentle processing"""
    # Normalize audio first
    max_val = np.abs(audio).max()
    if max_val > 0:
        audio = audio / max_val
    
    # Apply very gentle compression only to prevent clipping
    # Reduced compression to avoid "ục ục" sound
    threshold = 0.8  # Higher threshold - only compress loud peaks
    ratio = 2.0  # Lower ratio - gentler compression
    makeup_gain = 1.0  # No makeup gain to avoid distortion
    
    abs_audio = np.abs(audio)
    mask = abs_audio > threshold
    
    if mask.any():
        compressed = audio.copy()
        # Only compress peaks above threshold
        compressed[mask] = audio[mask] * (threshold + (abs_audio[mask] - threshold) / ratio) / abs_audio[mask]
        audio = compressed
    
    # Soft normalize to 0.95 to prevent clipping
    max_val = np.abs(audio).max()
    if max_val > 0:
        audio = audio * (0.95 / max_val) if max_val > 0.95 else audio
    
    return audio


# ===== VIDEO PROCESSING =====
def extract_audio_no_vocal(video_path, output_audio_path, sr=44100):
    """Extract audio from video and remove vocals using Demucs"""
    print(f"\n🎵 Extracting audio from video and removing vocals...")
    
    # Check ffmpeg
    try:
        subprocess.run(['ffmpeg', '-version'], check=True, capture_output=True)
    except:
        if os.path.exists('/kaggle/working'):
            subprocess.run(['apt-get', 'install', '-y', '-qq', 'ffmpeg'], check=True, capture_output=True)
        else:
            raise RuntimeError("ffmpeg is required")
    
    # Extract audio from video
    temp_audio = output_audio_path.replace('.wav', '_temp.wav')
    cmd_extract = ['ffmpeg', '-i', video_path, '-vn', '-acodec', 'pcm_s16le', 
                   '-ar', str(sr), '-ac', '2', '-y', temp_audio]
    
    result = subprocess.run(cmd_extract, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Failed to extract audio: {result.stderr}")
    
    print(f"   Extracted audio: {temp_audio}")
    
    # Separate vocals using Demucs
    demucs_out_dir = os.path.join(os.path.dirname(output_audio_path), 'demucs_out')
    if os.path.exists(demucs_out_dir):
        try:
            shutil.rmtree(demucs_out_dir)
        except:
            pass
    
    temp_audio_name = os.path.basename(temp_audio).replace('.wav', '')
    demucs_args = ['-n', 'htdemucs', '--two-stems=vocals', f'--out={demucs_out_dir}', temp_audio]
    
    print(f"   Running Demucs to separate vocals...")
    try:
        demucs_separate(demucs_args)
    except Exception as e:
        print(f"❌ Error running Demucs: {e}")
        raise
    
    # Find no_vocal file
    demucs_output_dir = os.path.join(demucs_out_dir, 'htdemucs', temp_audio_name)
    no_vocal_path = None
    
    # Try different names for the accompaniment/no_vocal file
    possible_names = ['no_vocals.wav', 'accompaniment.wav', 'other.wav', 'bass.wav', 'drums.wav']
    
    if os.path.exists(demucs_output_dir):
        files = os.listdir(demucs_output_dir)
        print(f"   Files in demucs output: {files}")
        
        for name in possible_names:
            test_path = os.path.join(demucs_output_dir, name)
            if os.path.exists(test_path):
                no_vocal_path = test_path
                print(f"   Found: {name}")
                break
        
        # If still not found, get any file that's not vocals.wav
        if no_vocal_path is None:
            for file in files:
                if file.endswith('.wav') and 'vocal' not in file.lower():
                    no_vocal_path = os.path.join(demucs_output_dir, file)
                    print(f"   Using: {file}")
                    break
    
    if no_vocal_path is None:
        raise FileNotFoundError(f"Could not find no_vocal file in {demucs_output_dir}")
    
    # Convert to mono and target sample rate
    audio, current_sr = librosa.load(no_vocal_path, sr=None, mono=True)
    if current_sr != sr:
        audio = librosa.resample(audio, orig_sr=current_sr, target_sr=sr)
    
    sf.write(output_audio_path, audio, sr)
    
    # Cleanup
    try:
        os.remove(temp_audio)
        shutil.rmtree(demucs_out_dir)
    except:
        pass
    
    print(f"✅ Extracted audio without vocal: {output_audio_path}")
    return output_audio_path


def create_video_with_instrument(video_path, audio_no_vocal_path, instrument_audio_path, output_video_path, 
                                 instrument_volume=1.5, background_volume=0.5):
    """Create video with mixed audio: original video + background + instrument
    
    Args:
        video_path: Path to original video
        audio_no_vocal_path: Background audio (no vocal)
        instrument_audio_path: Instrument audio from MIDI
        output_video_path: Output video path
        instrument_volume: Volume multiplier for instrument (0.0-2.0), default 1.5
        background_volume: Volume multiplier for background (0.0-1.0), default 0.5
    """
    print(f"\n🎬 Creating video with instrument...")
    print(f"   Instrument volume: {instrument_volume:.1f}x")
    print(f"   Background volume: {background_volume:.1f}x")
    
    # Check ffmpeg
    try:
        subprocess.run(['ffmpeg', '-version'], check=True, capture_output=True)
    except:
        if os.path.exists('/kaggle/working'):
            subprocess.run(['apt-get', 'install', '-y', '-qq', 'ffmpeg'], check=True, capture_output=True)
        else:
            raise RuntimeError("ffmpeg is required")
    
    # Get video duration
    cmd_duration = ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                    '-of', 'default=noprint_wrappers=1:nokey=1', video_path]
    try:
        result = subprocess.run(cmd_duration, capture_output=True, text=True)
        video_duration = float(result.stdout.strip())
        print(f"   Video duration: {video_duration:.2f}s")
    except:
        video_duration = None
    
    mixed_audio_path = output_video_path.replace('.mp4', '_mixed_audio.wav')
    
    print(f"   Preparing audio files...")
    
    # Load audio files
    audio_no_vocal, sr1 = librosa.load(audio_no_vocal_path, sr=None)
    instrument_audio, sr2 = librosa.load(instrument_audio_path, sr=None)
    
    # Resample to same sample rate
    target_sr = 44100
    if sr1 != target_sr:
        audio_no_vocal = librosa.resample(audio_no_vocal, orig_sr=sr1, target_sr=target_sr)
    if sr2 != target_sr:
        instrument_audio = librosa.resample(instrument_audio, orig_sr=sr2, target_sr=target_sr)
    
    print(f"   Audio background length: {len(audio_no_vocal)/target_sr:.2f}s")
    print(f"   Audio instrument length: {len(instrument_audio)/target_sr:.2f}s")
    
    # Normalize individual audio streams first
    audio_no_vocal = audio_no_vocal / (np.abs(audio_no_vocal).max() + 1e-8)
    instrument_audio = instrument_audio / (np.abs(instrument_audio).max() + 1e-8)
    
    # Match lengths to video duration if known
    if video_duration:
        target_length = int(video_duration * target_sr)
        print(f"   Target length from video: {target_length} samples ({video_duration:.2f}s)")
        
        if len(audio_no_vocal) < target_length:
            audio_no_vocal = np.pad(audio_no_vocal, (0, target_length - len(audio_no_vocal)))
        else:
            audio_no_vocal = audio_no_vocal[:target_length]
        
        if len(instrument_audio) < target_length:
            instrument_audio = np.pad(instrument_audio, (0, target_length - len(instrument_audio)))
        else:
            instrument_audio = instrument_audio[:target_length]
    else:
        max_len = max(len(audio_no_vocal), len(instrument_audio))
        if len(audio_no_vocal) < max_len:
            audio_no_vocal = np.pad(audio_no_vocal, (0, max_len - len(audio_no_vocal)))
        if len(instrument_audio) < max_len:
            instrument_audio = np.pad(instrument_audio, (0, max_len - len(instrument_audio)))
    
    # Scale volumes and mix
    print(f"   Mixing audio with scaled volumes...")
    audio_no_vocal_scaled = audio_no_vocal * background_volume
    instrument_audio_scaled = instrument_audio * instrument_volume
    
    mixed_audio = audio_no_vocal_scaled + instrument_audio_scaled
    
    # Soft clipping to prevent distortion
    max_val = np.abs(mixed_audio).max()
    if max_val > 1.0:
        # Apply soft clipping
        mixed_audio = np.tanh(mixed_audio)
    
    # Normalize to 0.95 for safety
    max_val = np.abs(mixed_audio).max()
    if max_val > 0:
        mixed_audio = mixed_audio * (0.95 / max_val)
    
    sf.write(mixed_audio_path, mixed_audio, target_sr)
    print(f"   ✅ Mixed audio saved: {mixed_audio_path}")
    
    # Replace video audio with mixed audio
    cmd_video = [
        'ffmpeg',
        '-i', video_path,
        '-i', mixed_audio_path,
        '-c:v', 'copy',
        '-c:a', 'aac',
        '-b:a', '192k',
        '-map', '0:v:0',
        '-map', '1:a:0',
        '-shortest',
        '-y',
        output_video_path
    ]
    
    print(f"   Replacing audio in video...")
    result = subprocess.run(cmd_video, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"❌ ffmpeg error: {result.stderr}")
        raise RuntimeError(f"Failed to create video: {result.stderr}")
    
    # Cleanup
    if os.path.exists(mixed_audio_path):
        try:
            os.remove(mixed_audio_path)
        except:
            pass
    
    print(f"✅ Created video: {output_video_path}")
    return output_video_path


# ===== EXPORT FUNCTIONS =====
def notes_to_txt(notes, output_path):
    """Export notes to TXT file"""
    with open(output_path, 'w') as f:
        f.write("# T3MS Transcription\n")
        f.write("# Format: onset(s), offset(s), pitch(MIDI), note-value\n")
        f.write(f"# Total notes: {len(notes)}\n\n")

        for onset, offset, pitch, note_value in notes:
            f.write(f"{onset:.3f}\t{offset:.3f}\t{pitch}\t{note_value}\n")

    print(f"✅ Saved TXT: {output_path}")


def notes_to_midi(notes, output_path, tempo=120, base_velocity=90, instrument_program=0):
    """Export notes to MIDI file
    
    Args:
        notes: List of (onset, offset, pitch, note_value) tuples
            - note_value: Rhythmic value (1-32), e.g., 1=whole note, 4=quarter note, 8=eighth note
        output_path: Output MIDI file path
        tempo: Tempo in BPM
        base_velocity: Base MIDI velocity (0-127). Note-value affects velocity:
            - Shorter notes (higher note_value) get slightly higher velocity for clarity
            - Longer notes (lower note_value) get slightly lower velocity
        instrument_program: MIDI program number (0-127) for the instrument
    """
    if not notes or len(notes) == 0:
        print(f"⚠️ Warning: No notes to export to MIDI!")
        return
    
    mid = MidiFile()
    track = MidiTrack()
    mid.tracks.append(track)

    # Set tempo meta message
    track.append(MetaMessage('set_tempo', tempo=mido.bpm2tempo(tempo)))
    
    # Set instrument program (program change message)
    track.append(Message('program_change', program=instrument_program, time=0))

    # Calculate ticks per second
    ticks_per_second = mid.ticks_per_beat * (tempo / 60.0)

    events = []
    for onset, offset, pitch, note_value in notes:
        # Validate inputs
        if onset < 0 or offset < 0 or offset <= onset:
            continue
        if pitch < 0 or pitch > 127:
            continue
        
        # Convert time (seconds) to ticks
        onset_tick = int(round(onset * ticks_per_second))
        offset_tick = int(round(offset * ticks_per_second))
        
        # Ensure offset is after onset
        if offset_tick <= onset_tick:
            offset_tick = onset_tick + 1

        # Calculate velocity based on note-value
        # Shorter notes (higher note_value like 16, 32) need higher velocity for clarity
        # Longer notes (lower note_value like 1, 2) can have lower velocity
        # Map note_value (1-32) to velocity adjustment: -10 to +10
        if note_value > 0:
            # Inverse mapping: higher note_value (shorter notes) = higher velocity
            # note_value 1 (whole note) -> -10, note_value 32 (very short) -> +10
            velocity_adjustment = int((note_value - 1) * (20 / 31) - 10)  # Range: -10 to +10
            velocity = base_velocity + velocity_adjustment
            velocity = max(60, min(127, velocity))  # Clamp to 60-127 for safety
        else:
            velocity = base_velocity

        events.append((onset_tick, 'note_on', int(pitch), int(velocity)))
        events.append((offset_tick, 'note_off', int(pitch), 0))

    if len(events) == 0:
        print(f"⚠️ Warning: No valid events to write to MIDI!")
        return

    # Sort events by time
    events.sort(key=lambda x: x[0])

    # Add events to track with delta times
    current_tick = 0
    for tick, event_type, pitch, velocity in events:
        delta = tick - current_tick
        if delta < 0:
            delta = 0

        track.append(Message(event_type, note=pitch, velocity=velocity, time=delta))
        current_tick = tick

    mid.save(output_path)
    print(f"✅ Saved MIDI: {output_path} ({(len(events)//2)} notes, program={instrument_program})")



# ===== TRANSCRIBE AUDIO FILE =====
def transcribe_audio_file(audio_path, model_path, output_dir=None,
                          device='cuda', batch_size=8,
                          instrument='trumpet', title=None):
    """
    Transcribe audio file to MIDI
    
    Args:
        audio_path: Path to audio file (wav, mp3, etc.)
        model_path: Path to trained T3MS model
        output_dir: Directory to save outputs
        device: 'cuda' or 'cpu'
        batch_size: Batch size for inference
        instrument: Instrument name for MIDI
        title: Title for sheet music (if None, will use filename)
    
    Returns:
        notes: List of (onset, offset, pitch, note_value) tuples
        txt_path: Path to text transcription file
        midi_path: Path to MIDI file
        title: Title for sheet music
    """
    if output_dir is None:
        output_dir = 'output'
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 70)
    print(f"T3MS INFERENCE - Audio File to MIDI ({instrument})")
    print("=" * 70)
    
    # Step 1: Load model
    print(f"\n📂 Loading model from {model_path}...")
    model = CNNT3MSModel(
        vocab_size=VOCAB_SIZE,
        d_model=512,
        nhead=8,
        encoder_layers=12,
        decoder_layers=8,
        d_ff=2048,
        dropout=0.1,
        cnn_type='simple'
    ).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ Loaded checkpoint (epoch {checkpoint.get('epoch', '?')})")
    else:
        model.load_state_dict(checkpoint)
        print("✅ Loaded model")
    
    model.eval()
    
    # Step 2: Process audio with Demucs + filter
    processed_audio_path = os.path.join(output_dir, 'audio_processed.wav')
    no_vocal_path = None
    try:
        result = process_audio_with_demucs(
            audio_path, processed_audio_path, sr=SR, use_filter=True,
            save_no_vocal=False  # Don't save for file upload (no video creation)
        )
        if isinstance(result, tuple):
            processed_audio_path, no_vocal_path = result
        else:
            # Backward compatibility: old function signature
            processed_audio_path = result
    except Exception as e:
        print(f"⚠️ Warning: Could not process with Demucs: {e}")
        print("   Using original audio...")
        # Copy original audio if Demucs fails
        import shutil
        shutil.copy(audio_path, processed_audio_path)
        no_vocal_path = None
    
    # Step 3: Create overlapping segments
    segments = create_overlapping_segments(processed_audio_path, hop_size=2.56)
    
    # Step 4: Run inference
    notes = inference_overlapping(model, segments, device, batch_size)
    
    # Step 5: Export results
    print(f"\n💾 Exporting results...")
    print(f"   Total notes: {len(notes)}")
    
    txt_path = os.path.join(output_dir, 'transcription.txt')
    midi_path = os.path.join(output_dir, 'transcription.mid')
    
    notes_to_txt(notes, txt_path)
    instrument_program = INSTRUMENT_PROGRAMS.get(instrument.lower(), 56)
    notes_to_midi(notes, midi_path, base_velocity=90, instrument_program=instrument_program)
    
    # Use filename as title if title not provided
    if title is None:
        title = os.path.splitext(os.path.basename(audio_path))[0]
    
    print("\n" + "=" * 70)
    print("✅ TRANSCRIPTION COMPLETED!")
    print(f"   Total notes: {len(notes)}")
    print(f"   TXT file: {txt_path}")
    print(f"   MIDI file: {midi_path}")
    print("=" * 70)
    
    return notes, txt_path, midi_path, title


# ===== MIDI TO SHEET MUSIC =====
def midi_to_sheet_music(midi_path, output_path=None, format='musicxml', title=None, max_title_length=50):
    """
    Convert MIDI file to sheet music format (MusicXML or LilyPond)
    
    Args:
        midi_path: Path to MIDI file
        output_path: Output file path (if None, auto-generate)
        format: 'musicxml' or 'lilypond'
        title: Title for the sheet music (if None, will use default)
        max_title_length: Maximum length for title (default: 50)
    
    Returns:
        output_path: Path to generated sheet music file
    """
    try:
        from music21 import converter, stream, meter, key, tempo, metadata
    except ImportError:
        print("⚠️ music21 not installed. Installing...")
        import subprocess
        subprocess.run(['pip', 'install', '-q', 'music21'], check=True)
        from music21 import converter, stream, meter, key, tempo, metadata
    
    print(f"\n🎼 Converting MIDI to sheet music ({format})...")
    
    # Load MIDI file
    try:
        score = converter.parse(midi_path)
    except Exception as e:
        print(f"❌ Error parsing MIDI: {e}")
        raise
    
    # Create or get metadata
    if score.metadata is None:
        score.metadata = metadata.Metadata()
    
    # Set composer to CNNT3MS (default)
    try:
        score.metadata.composer = 'CNNT3MS'
        print(f"   Set composer: CNNT3MS")
    except Exception as e:
        print(f"⚠️ Warning: Could not set composer: {e}")
    
    # Set title if provided (with length limit)
    if title:
        try:
            # Truncate title if too long
            if len(title) > max_title_length:
                truncated_title = title[:max_title_length - 3] + '...'
                print(f"   Title truncated from {len(title)} to {len(truncated_title)} characters")
                score.metadata.title = truncated_title
            else:
                score.metadata.title = title
            print(f"   Set title: {score.metadata.title}")
        except Exception as e:
            print(f"⚠️ Warning: Could not set title: {e}")
    
    # Auto-generate output path if not provided
    if output_path is None:
        base_name = midi_path.replace('.mid', '').replace('.midi', '')
        if format == 'musicxml':
            output_path = base_name + '.musicxml'
        else:
            output_path = base_name + '.ly'
    
    # Export to MusicXML (most compatible for web display)
    if format == 'musicxml':
        score.write('musicxml', fp=output_path)
        print(f"✅ Saved MusicXML: {output_path}")
    elif format == 'lilypond':
        score.write('lilypond', fp=output_path)
        print(f"✅ Saved LilyPond: {output_path}")
    else:
        raise ValueError(f"Unsupported format: {format}")
    
    return output_path


# ===== MAIN INFERENCE FUNCTION =====
def transcribe_youtube(youtube_url, model_path, output_dir=None,
                       device='cuda', batch_size=8, create_video=True,
                       instrument='trumpet', instrument_volume=.8, background_volume=1):
    """
    Complete pipeline: YouTube URL → MIDI + TXT + Video

    Args:
        youtube_url: YouTube video URL
        model_path: Path to trained T3MS model
        output_dir: Directory to save outputs. If None, will create directory based on video title
        device: 'cuda' or 'cpu'
        batch_size: Batch size for inference
        create_video: Whether to create video output with instrument
        instrument: Instrument name (trumpet, violin, flute, saxophone, piano, etc.)
        instrument_volume: Volume multiplier for instrument (0.0-2.0), default 1.5
        background_volume: Volume multiplier for background (0.0-1.0), default 0.5
    
    Returns:
        notes: List of (onset, offset, pitch, velocity) tuples
        txt_path: Path to text transcription file
        midi_path: Path to MIDI file
        video_output_path: Path to output video file (or None if not created)
    """
    
    # Get YouTube title and create output directory
    print("=" * 70)
    print(f"T3MS INFERENCE - YouTube to MIDI + Video ({instrument})")
    print("=" * 70)
    
    # Get YouTube title first (needed for sheet music)
    youtube_title = None
    if output_dir is None:
        print("📝 Getting YouTube video title...")
        youtube_title = get_youtube_title(youtube_url)
        if youtube_title:
            safe_title = sanitize_filename(youtube_title)
            # Use base output directory + title
            base_output = 'output' if not os.path.exists('/kaggle/working') else '/kaggle/working/output'
            output_dir = os.path.join(base_output, safe_title)
            print(f"   Video title: {youtube_title}")
            print(f"   Output directory: {output_dir}")
        else:
            # Fallback to default
            output_dir = 'output' if not os.path.exists('/kaggle/working') else '/kaggle/working/output'
            print(f"   ⚠️ Could not get title, using default: {output_dir}")
    else:
        print(f"   Output directory: {output_dir}")
        # Still try to get title for sheet music
        try:
            youtube_title = get_youtube_title(youtube_url)
            if youtube_title:
                print(f"   Video title: {youtube_title}")
        except:
            pass
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Instrument: {instrument} (volume: {instrument_volume:.1f}x)")
    print(f"Background: (volume: {background_volume:.1f}x)")
    # Step 3: Load model
    print(f"\n📂 Loading model from {model_path}...")
    model = CNNT3MSModel(
    vocab_size=VOCAB_SIZE,
    d_model=512,
    nhead=8,
    encoder_layers=12,
    decoder_layers=8,
    d_ff=2048,
    dropout=0.1,
    #use_lightweight=True  # True nếu muốn model nhẹ hơn
    cnn_type='simple' #'lightweight'
        ).to(device)

    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ Loaded checkpoint (epoch {checkpoint.get('epoch', '?')})")
    else:
        model.load_state_dict(checkpoint)
        print("✅ Loaded model")

    model.eval()
    
    # Step 1: Download audio and video
    audio_path = os.path.join(output_dir, 'audio.wav')
    download_youtube_audio(youtube_url, audio_path)
    
    video_path = None
    if create_video:
        video_path = os.path.join(output_dir, 'video.mp4')
        try:
            download_youtube_video(youtube_url, video_path)
        except Exception as e:
            print(f"⚠️ Could not download video: {e}")
            print("   Continuing without video output...")
            create_video = False

    # Step 2: Process audio with Demucs + filter
    # Save no_vocal if we're creating video (to avoid re-processing)
    processed_audio_path = os.path.join(output_dir, 'audio_processed.wav')
    no_vocal_path = None
    if create_video:
        # Save no_vocal for video creation
        no_vocal_path = os.path.join(output_dir, 'audio_no_vocal.wav')
        processed_audio_path, no_vocal_path = process_audio_with_demucs(
            audio_path, processed_audio_path, sr=SR, use_filter=True,
            save_no_vocal=True, no_vocal_output_path=no_vocal_path
        )
        print(f"✅ Saved no_vocal audio for video: {no_vocal_path}")
    else:
        processed_audio_path, _ = process_audio_with_demucs(
            audio_path, processed_audio_path, sr=SR, use_filter=True,
            save_no_vocal=False
        )



    # Step 4: Create overlapping segments from processed audio
    segments = create_overlapping_segments(processed_audio_path, hop_size=2.56)

    # Step 5: Run inference
    notes = inference_overlapping(model, segments, device, batch_size)

    # Step 6: Export results
    print(f"\n💾 Exporting results...")
    print(f"   Total notes: {len(notes)}")
    if len(notes) > 0:
        print(f"   First note: onset={notes[0][0]:.3f}s, offset={notes[0][1]:.3f}s, pitch={notes[0][2]}, note_value={notes[0][3]}")
    
    txt_path = os.path.join(output_dir, 'transcription.txt')
    midi_path = os.path.join(output_dir, 'transcription.mid')

    notes_to_txt(notes, txt_path)
    # Get instrument program for MIDI file
    instrument_program = INSTRUMENT_PROGRAMS.get(instrument.lower(), 56)
    notes_to_midi(notes, midi_path, base_velocity=90, instrument_program=instrument_program)

    # Step 7: Create video with instrument (if requested)
    video_output_path = None
    if create_video and video_path and os.path.exists(video_path):
        try:
            print(f"\n🎬 Creating video output with {instrument}...")
            
            # Use no_vocal from Demucs if available (already processed), otherwise extract from video
            audio_no_vocal_path = no_vocal_path
            if audio_no_vocal_path is None or not os.path.exists(audio_no_vocal_path):
                print("   No pre-processed no_vocal found, extracting from video...")
                audio_no_vocal_path = os.path.join(output_dir, 'audio_no_vocal.wav')
                extract_audio_no_vocal(video_path, audio_no_vocal_path, sr=44100)
            else:
                print(f"   ✅ Using pre-processed no_vocal from Demucs: {audio_no_vocal_path}")
            
            # Render MIDI to instrument audio
            instrument_audio_path = os.path.join(output_dir, f'{instrument}_audio.wav')
            try:
                midi_to_instrument_audio(midi_path, instrument_audio_path, instrument=instrument, sr=44100)
            except Exception as e:
                print(f"❌ Could not render MIDI to {instrument}: {e}")
                print("   Skipping video creation...")
                create_video = False
            
            if create_video:
                # Create final video with mixed audio
                video_output_path = os.path.join(output_dir, f'output_with_{instrument}.mp4')
                create_video_with_instrument(video_path, audio_no_vocal_path, instrument_audio_path, 
                                            video_output_path, instrument_volume, background_volume)
        except Exception as e:
            print(f"❌ Error creating video: {e}")
            import traceback
            traceback.print_exc()
            print("   Continuing without video output...")
            create_video = False

    print("\n" + "=" * 70)
    print("✅ TRANSCRIPTION COMPLETED!")
    print(f"   Total notes: {len(notes)}")
    print(f"   TXT file: {txt_path}")
    print(f"   MIDI file: {midi_path}")
    if video_output_path:
        print(f"   Video file: {video_output_path}")
    print("=" * 70)

    # Return title for sheet music
    return notes, txt_path, midi_path, video_output_path if create_video else None, youtube_title
