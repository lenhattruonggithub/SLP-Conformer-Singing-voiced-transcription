import socket
import subprocess

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except:
        return "127.0.0.1"

def get_public_ip():
    try:
        import urllib.request
        return urllib.request.urlopen('https://api.ipify.org').read().decode('utf8')
    except:
        return "Không lấy được"

if __name__ == "__main__":
    local_ip = get_local_ip()
    public_ip = get_public_ip()
    
    print("=" * 50)
    print("🌐 THÔNG TIN KẾT NỐI SERVER")
    print("=" * 50)
    print(f"\n📍 IP Local (mạng LAN):  {local_ip}")
    print(f"🌍 IP Public (Internet):  {public_ip}")
    print(f"\n🔗 Link chia sẻ:")
    print(f"   - Trong mạng LAN:    http://{local_ip}:5000")
    if public_ip != "Không lấy được":
        print(f"   - Từ Internet:       http://{public_ip}:5000 (cần port forwarding)")
    print("\n💡 Lưu ý:")
    print("   1. Đảm bảo Firewall đã mở port 5000")
    print("   2. Nếu truy cập từ Internet, cần cấu hình Port Forwarding trên router")
    print("   3. Hoặc dùng ngrok để tạo link public tự động")
    print("\n" + "=" * 50)

