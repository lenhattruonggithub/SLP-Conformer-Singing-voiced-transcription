// Popup hiển thị trong 3 giây
function showPopup(message) {
  const popup = document.getElementById("popup");
  popup.textContent = message;
  popup.style.display = "block";
  popup.classList.add("show");

  setTimeout(() => {
    popup.classList.remove("show");
    popup.style.display = "none";
  }, 3000);
}

// Ghi âm demo (hiện popup thay vì alert)
document.addEventListener("DOMContentLoaded", () => {
  const recordBtns = document.querySelectorAll(".record-btn");
  recordBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      showPopup("🎙️ Bắt đầu ghi âm (demo)...");
    });
  });

  // Header interactions
  const notifBtn = document.getElementById('notifBtn');
  const notifMenu = document.getElementById('notifMenu');
  const notifBadge = document.getElementById('notifBadge');
  const markAllReadBtn = document.getElementById('markAllRead');
  const notifList = document.getElementById('notifList');

  const updatesBtn = document.getElementById('updatesBtn');
  const updatesMenu = document.getElementById('updatesMenu');
  const updatesBadge = document.getElementById('updatesBadge');
  const updatesList = document.getElementById('updatesList');
  const markUpdatesReadBtn = document.getElementById('markUpdatesRead');

  const settingsBtn = document.getElementById('settingsBtn');
  const settingsMenu = document.getElementById('settingsMenu');
  const toggleTheme = document.getElementById('toggleTheme');

  const avatarBtn = document.getElementById('avatarBtn');
  const userMenu = document.getElementById('userMenu');
  const accountInfoToggle = document.getElementById('accountInfoToggle');
  const accountInfoPanel = document.getElementById('accountInfoPanel');

  function closeAll() {
    [notifMenu, updatesMenu, settingsMenu, userMenu].forEach(el => { if (el) el.style.display = 'none'; });
    if (accountInfoPanel) accountInfoPanel.classList.remove('open');
  }

  function toggle(el) {
    if (!el) return;
    const isOpen = el.style.display === 'block';
    closeAll();
    el.style.display = isOpen ? 'none' : 'block';
  }

  if (notifBtn) notifBtn.addEventListener('click', () => toggle(notifMenu));
  if (updatesBtn) updatesBtn.addEventListener('click', () => toggle(updatesMenu));
  if (settingsBtn) settingsBtn.addEventListener('click', () => toggle(settingsMenu));
  if (avatarBtn) avatarBtn.addEventListener('click', () => toggle(userMenu));
  if (accountInfoToggle && accountInfoPanel) {
    accountInfoToggle.addEventListener('click', (e) => {
      e.stopPropagation();
      accountInfoPanel.classList.toggle('open');
    });
  }
  document.addEventListener('click', (e) => {
    const targets = [notifBtn, updatesBtn, settingsBtn, avatarBtn];
    if (!targets.some(t => t && t.contains(e.target))) closeAll();
  });

  // Format time from epoch seconds
  function fmt(ts) {
    try {
      const d = new Date(ts * 1000);
      return d.toLocaleString();
    } catch { return ''; }
  }

  // Fetch notifications
  async function loadNotifications() {
    try {
      const res = await fetch('/api/notifications');
      const data = await res.json();
      notifBadge.textContent = data.unread || 0;
      notifList.innerHTML = '';
      if (!data.items || data.items.length === 0) {
        notifList.innerHTML = '<div class="dropdown-item">Không có thông báo</div>';
        return;
      }
      data.items.forEach(it => {
        const div = document.createElement('div');
        div.className = `dropdown-item notif-item ${it.read ? '' : 'unread'}`;
        div.innerHTML = `<i class="fas fa-info-circle"></i><span>${it.message}</span><span class="notif-time">${fmt(it.timestamp)}</span>`;
        div.addEventListener('click', async () => {
          await fetch('/api/notifications/read', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ids: [it.id] }) });
          loadNotifications();
        });
        notifList.appendChild(div);
      });
    } catch (e) { /* ignore */ }
  }

  if (markAllReadBtn) {
    markAllReadBtn.addEventListener('click', async () => {
      await fetch('/api/notifications/read', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({}) });
      loadNotifications();
    });
  }

  // Fetch updates
  async function loadUpdates() {
    if (!updatesList) return;
    try {
      const res = await fetch('/api/updates');
      if (res.status === 401) {
        if (updatesBadge) updatesBadge.style.display = 'none';
        updatesList.innerHTML = '<div class="update-empty">Please login to view messages and feedback responses.</div>';
        return;
      }
      const data = await res.json();
      const items = data.items || [];
      const unread = data.unread || 0;
      if (updatesBadge) {
        updatesBadge.textContent = unread;
        updatesBadge.style.display = unread > 0 ? 'block' : 'none';
      }
      updatesList.innerHTML = '';
      if (items.length === 0) {
        updatesList.innerHTML = '<div class="update-empty">No messages yet.</div>';
        return;
      }
      items.forEach(it => {
        const div = document.createElement('div');
        div.className = `dropdown-item update-item ${it.read ? '' : 'unread'}`;
        const iconClass = it.read ? 'fa-envelope-open' : 'fa-envelope';
        div.innerHTML = `<i class="fas ${iconClass}"></i><div><strong>${it.title}</strong><span>${it.content}</span><span class="update-meta">${fmt(it.timestamp)}</span></div>`;
        if (!it.read) {
          div.addEventListener('click', async () => {
            await markUpdatesRead([it.id]);
          });
        }
        updatesList.appendChild(div);
      });
    } catch (e) { /* ignore */ }
  }

  async function markUpdatesRead(ids) {
    try {
      await fetch('/api/updates/read', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ids: ids || [] })
      });
      loadUpdates();
    } catch (e) { /* ignore */ }
  }

  if (markUpdatesReadBtn) {
    markUpdatesReadBtn.addEventListener('click', async () => {
      await markUpdatesRead();
    });
  }

  // Theme toggle - switch between dark and light mode
  if (toggleTheme) {
    // Load saved theme preference
    const savedTheme = localStorage.getItem('theme') || 'dark';
    if (savedTheme === 'light') {
      document.body.classList.add('light-theme');
      toggleTheme.innerHTML = '<i class="fas fa-sun"></i> Change theme';
    } else {
      toggleTheme.innerHTML = '<i class="fas fa-moon"></i> Change theme';
    }

    toggleTheme.addEventListener('click', () => {
      const isLight = document.body.classList.toggle('light-theme');
      if (isLight) {
        localStorage.setItem('theme', 'light');
        toggleTheme.innerHTML = '<i class="fas fa-sun"></i> Change theme';
      } else {
        localStorage.setItem('theme', 'dark');
        toggleTheme.innerHTML = '<i class="fas fa-moon"></i> Change theme';
      }
    });
  }

  // initial load and polling
  loadNotifications();
  loadUpdates();
  setInterval(loadNotifications, 15000);
  setInterval(loadUpdates, 20000);
});
