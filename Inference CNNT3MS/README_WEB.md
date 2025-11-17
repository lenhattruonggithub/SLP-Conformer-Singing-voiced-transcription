# 🎵 Singing Voice Transcription Web Application

Ứng dụng web chuyển giọng hát thành nốt nhạc và hiển thị sheet nhạc.

## ✨ Tính năng

- 📁 **Upload file audio** (WAV, MP3, M4A, FLAC, OGG)
- 🎬 **Nhập YouTube URL** để transcribe
- 🎼 **Tự động chuyển MIDI sang sheet nhạc** (MusicXML)
- 📊 **Hiển thị sheet nhạc trực tiếp trên web** sử dụng OpenSheetMusicDisplay
- 💾 **Tải xuống** MIDI, TXT, và MusicXML files
- 🎺 **Hỗ trợ nhiều nhạc cụ**: Trumpet, Violin, Piano, Flute, Saxophone, v.v.

## 🚀 Cài đặt

### 1. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

### 2. Đảm bảo có model checkpoint

Đặt file model checkpoint (`CNNT3MS64_checkpoint_latest.pth` hoặc `HT3MS_checkpoint_latest.pth`) trong thư mục gốc của project.

### 3. Chạy ứng dụng

```bash
python app.py
```

Ứng dụng sẽ chạy tại: `http://localhost:5000`

## 📖 Hướng dẫn sử dụng

### Upload file audio

1. Click tab **"📁 Upload File"**
2. Kéo thả file audio vào vùng upload hoặc click để chọn file
3. Chọn nhạc cụ và batch size (tùy chọn)
4. Click **"🎤 Bắt đầu Transcription"**
5. Đợi quá trình xử lý hoàn tất
6. Xem kết quả:
   - Sheet nhạc hiển thị trực tiếp trên web
   - Danh sách nốt nhạc
   - Tải xuống MIDI, TXT, MusicXML files

### Sử dụng YouTube URL

1. Click tab **"🎬 YouTube URL"**
2. Nhập URL video YouTube
3. Chọn nhạc cụ và batch size
4. Click **"🎤 Bắt đầu Transcription"**
5. Đợi quá trình download và xử lý
6. Xem kết quả tương tự như upload file

## 🎼 Sheet Nhạc

Sheet nhạc được tự động tạo từ MIDI file và hiển thị trực tiếp trên web sử dụng:
- **OpenSheetMusicDisplay**: Thư viện JavaScript để render sheet nhạc từ MusicXML
- **music21**: Thư viện Python để convert MIDI sang MusicXML

## 📁 Cấu trúc Project

```
.
├── app.py                  # Flask application
├── web_SVT.py              # Core transcription functions
├── templates/
│   └── index.html          # Web interface
├── static/
│   └── style.css           # CSS styling
├── uploads/                # Uploaded audio files (auto-created)
├── output/                 # Generated files (auto-created)
├── requirements.txt        # Python dependencies
└── README_WEB.md          # This file
```

## ⚙️ Cấu hình

### Thay đổi model path

Trong `app.py`, sửa biến `DEFAULT_MODEL_PATH`:

```python
DEFAULT_MODEL_PATH = 'path/to/your/model.pth'
```

### Thay đổi port

Trong `app.py`, sửa dòng cuối:

```python
app.run(debug=True, host='0.0.0.0', port=5000)  # Thay đổi port ở đây
```

## 🔧 Troubleshooting

### Lỗi: "Model not found"

- Đảm bảo file model checkpoint có trong thư mục gốc
- Hoặc chỉ định đường dẫn model trong `app.py`

### Lỗi: "music21 not installed"

```bash
pip install music21
```

### Sheet nhạc không hiển thị

- Kiểm tra console browser để xem lỗi JavaScript
- Đảm bảo kết nối internet (cần tải OpenSheetMusicDisplay từ CDN)
- Có thể tải MusicXML file và mở bằng phần mềm khác (MuseScore, Finale, v.v.)

### Lỗi khi upload file lớn

- Tăng `MAX_CONTENT_LENGTH` trong `app.py`
- Hoặc giảm kích thước file audio

## 📝 API Endpoints

### POST `/api/transcribe`

Transcribe audio file hoặc YouTube URL.

**Request:**
- `source_type`: "file" hoặc "youtube"
- `audio_file`: File audio (nếu source_type="file")
- `youtube_url`: YouTube URL (nếu source_type="youtube")
- `instrument`: Tên nhạc cụ (default: "trumpet")
- `batch_size`: Batch size (default: 8)

**Response:**
```json
{
  "session_id": "uuid",
  "total_notes": 100,
  "notes": [...],
  "files": {
    "midi": "/api/download/.../transcription.mid",
    "txt": "/api/download/.../transcription.txt",
    "musicxml": "/api/download/.../sheet_music.musicxml"
  }
}
```

### GET `/api/download/<session_id>/<filename>`

Tải xuống file đã tạo.

### GET `/api/health`

Health check endpoint.

## 🎯 Tính năng tương lai

- [ ] Hỗ trợ real-time transcription
- [ ] Export sheet nhạc sang PDF
- [ ] Chỉnh sửa sheet nhạc trên web
- [ ] Hỗ trợ nhiều giọng hát (polyphonic)
- [ ] Tích hợp với các dịch vụ cloud

## 📄 License

Xem file LICENSE trong project.

## 👥 Contributors

Tạo bởi: [Your Name]

---

**Lưu ý**: Ứng dụng này yêu cầu GPU để chạy nhanh. Nếu không có GPU, quá trình transcription có thể mất nhiều thời gian.

