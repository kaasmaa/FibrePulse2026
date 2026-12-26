/* FiberPulse service worker — يخدم بدون إنترنت (offline) بعد أول زيارة.
   - الصفحة: network-first (التحديثات توصل)، وإذا ما كانش إنترنت تخرج من الكاش.
   - الملفات الثابتة + مكتبات CDN: من الكاش مع تحديث في الخلفية.
   - بلاطات الخريطة (OpenStreetMap) ما تتخزنش. */
const VERSION = 'fiberpulse-v1';
const CORE = ['./', './index.html', './manifest.json', './icon-192.png', './icon-512.png'];
const CDN_HOSTS = ['cdnjs.cloudflare.com', 'unpkg.com', 'fonts.googleapis.com', 'fonts.gstatic.com'];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(VERSION)
      .then((cache) => Promise.allSettled(CORE.map((url) => cache.add(url))))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== VERSION).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);

  // 1) page navigations: network first, cached copy as fallback
  if (req.mode === 'navigate') {
    event.respondWith(
      fetch(req)
        .then((res) => {
          if (res && res.ok) {
            const copy = res.clone();
            caches.open(VERSION).then((c) => c.put('./index.html', copy)).catch(() => {});
          }
          return res;
        })
        .catch(() => caches.match('./index.html').then((r) => r || caches.match('./')))
        .then((r) => r || Response.error())
    );
    return;
  }

  // 2) map tiles: never cache
  if (url.hostname.endsWith('tile.openstreetmap.org')) return;

  // 3) same-origin files and known CDNs: cache first + background refresh
  if (url.origin === self.location.origin || CDN_HOSTS.includes(url.hostname)) {
    event.respondWith(
      caches.match(req).then((cached) => {
        const network = fetch(req)
          .then((res) => {
            if (res && (res.ok || res.type === 'opaque')) {
              const copy = res.clone();
              caches.open(VERSION).then((c) => c.put(req, copy)).catch(() => {});
            }
            return res;
          })
          .catch(() => cached || Response.error());
        if (cached) event.waitUntil(network.catch(() => {}));
        return cached || network;
      })
    );
  }
});
