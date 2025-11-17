from flask import Flask, render_template, request, redirect, url_for, session, flash
import os

app = Flask(__name__)
app.secret_key = "xuanxinhxan_music_secret"

# ------------------ Fake database (demo) ------------------
users = {}          # {email: {"name":..., "password":..., "dob":..., "address":...}}
saved_files = {}    # {email: [file1, file2, ...]}

# ------------------ Routes chính ------------------
@app.route('/')
def index():
    return render_template('index.html', user=session.get('user'))

# ------------------ Đăng nhập ------------------
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')

        if email in users and users[email]['password'] == password:
            session['user'] = users[email]['name']
            session['email'] = email
            flash("🎉 Đăng nhập thành công!", "success")
            return redirect(url_for('index'))
        else:
            flash("⚠️ Sai tài khoản hoặc mật khẩu!", "error")
    return render_template('login.html')

# ------------------ Đăng ký ------------------
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        password = request.form.get('password')
        dob = request.form.get('dob')
        address = request.form.get('address')

        if email in users:
            flash("⚠️ Email này đã được đăng ký!", "error")
        else:
            users[email] = {"name": name, "password": password, "dob": dob, "address": address}
            saved_files[email] = []
            flash("✅ Đăng ký thành công! Hãy đăng nhập.", "success")
            return redirect(url_for('login'))
    return render_template('register.html')

# ------------------ Đăng xuất ------------------
@app.route('/logout')
def logout():
    session.clear()
    flash("👋 Đã đăng xuất!", "info")
    return redirect(url_for('index'))

# ------------------ 4 Chức năng chính ------------------
@app.route('/melody', methods=['GET', 'POST'])
def melody():
    if request.method == 'POST':
        flash("🎶 Đang xử lý demo giai điệu...", "info")
    return render_template('melody.html', user=session.get('user'))

@app.route('/separate', methods=['GET', 'POST'])
def separate():
    if request.method == 'POST':
        flash("🎧 Đang tách bài hát (chế độ demo)...", "info")
    return render_template('separate.html', user=session.get('user'))

@app.route('/pitch', methods=['GET', 'POST'])
def pitch():
    if request.method == 'POST':
        flash("🔊 Đang thay đổi tone (demo)...", "info")
    return render_template('pitch.html', user=session.get('user'))

@app.route('/cut', methods=['GET', 'POST'])
def cut():
    if request.method == 'POST':
        flash("✂️ Đang xử lý cắt ghép (demo)...", "info")
    return render_template('cut.html', user=session.get('user'))

# ------------------ Lưu file (chỉ khi đã đăng nhập) ------------------
@app.route('/save', methods=['POST'])
def save():
    if 'email' not in session:
        flash("⚠️ Bạn cần đăng nhập để lưu file!", "error")
        return redirect(url_for('login'))

    filename = request.form.get('filename', 'file_demo.wav')
    email = session['email']
    saved_files[email].append(filename)
    flash(f"💾 Đã lưu file {filename}!", "success")
    return redirect(url_for('index'))

# ------------------ Tải file (chỉ khi đã đăng nhập) ------------------
@app.route('/download/<filename>')
def download(filename):
    if 'email' not in session:
        flash("⚠️ Cần đăng nhập để tải file!", "error")
        return redirect(url_for('login'))
    flash(f"⬇️ File {filename} đã được tải xuống!", "success")
    return redirect(url_for('index'))

# ------------------ Xem danh sách file đã lưu ------------------
# ------------------ Lưu file (theo chức năng, KHÔNG ghi đè code cũ) ------------------
@app.route('/save_file', methods=['POST'])
def save_file():
    if 'email' not in session:
        flash("⚠️ Bạn cần đăng nhập để lưu file!", "error")
        return redirect(url_for('login'))

    filename = request.form.get('filename', 'file_demo.wav')
    feature = request.form.get('feature', 'Khác')  # 👈 Lưu loại chức năng
    email = session['email']

    if email not in saved_files:
        saved_files[email] = []

    saved_files[email].append({"feature": feature, "filename": filename})
    flash(f"💾 Đã lưu file {filename} vào mục {feature}!", "success")
    return redirect(url_for('saved_files_page'))


# ------------------ Xem danh sách file đã lưu ------------------
@app.route('/saved_files')
def saved_files_page():
    if 'email' not in session:
        flash("⚠️ Vui lòng đăng nhập hoặc đăng ký để xem các file âm thanh đã lưu!", "error")
        return redirect(url_for('login'))

    email = session['email']
    files = saved_files.get(email, [])

    # Các chức năng mặc định (dù chưa có file vẫn hiển thị)
    features = ["Tách nhạc", "Thay đổi tone", "Cắt nhạc", "Nhận diện giai điệu"]

    # Gom file theo chức năng
    grouped = {feature: [] for feature in features}
    for f in files:
        feature = f.get("feature", "Khác")
        if feature not in grouped:
            grouped[feature] = []
        grouped[feature].append(f)

    return render_template('saved_files.html', grouped=grouped, user=session.get('user'))


# ------------------ Trang chi tiết từng chức năng ------------------
@app.route('/saved_files/<feature_name>')
def saved_files_detail(feature_name):
    if 'email' not in session:
        flash("⚠️ Vui lòng đăng nhập để xem các file âm thanh đã lưu!", "error")
        return redirect(url_for('login'))

    email = session['email']
    files = saved_files.get(email, [])
    feature_files = [f for f in files if f.get('feature') == feature_name]

    return render_template('saved_files_detail.html', feature_name=feature_name, files=feature_files)


# ------------------ Xóa file ------------------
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
    flash(f"🗑️ Đã xóa file {filename} khỏi {feature}!", "info")
    return redirect(url_for('saved_files_detail', feature_name=feature))


# ------------------ Tải file ------------------
@app.route('/download_file/<filename>')
def download_file(filename):
    if 'email' not in session:
        return redirect(url_for('login'))
    flash(f"⬇️ File {filename} đã được tải xuống!", "success")
    return redirect(url_for('saved_files_page'))


# ------------------ Giới thiệu ------------------
@app.route('/about')
def about():
    return render_template('about.html', user=session.get('user'))

# ------------------ Chạy app ------------------
if __name__ == "__main__":
    app.run(debug=True)
