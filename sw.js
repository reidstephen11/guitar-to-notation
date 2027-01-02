// Keeps a copy of the app on the device so it opens offline. The page itself is fetched fresh when online,
// so a new version arrives the next time the app opens.
const VERSION = '1.10', CACHE = 'guitar-' + VERSION, v = '?v=' + VERSION;
const FILES = ['./', 'transcribe.js' + v, 'lib/verovio.js' + v, 'lib/tf.min.js' + v, 'lib/model.js' + v, 'lib/figtree.woff2', 'manifest.webmanifest', 'icons/icon-192.png', 'licences.txt'];
addEventListener('install', e => e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES.map(f => new Request(f, { cache: 'no-cache' })))).then(() => skipWaiting())));
addEventListener('activate', e => e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k.startsWith('guitar-') && k !== CACHE).map(k => caches.delete(k)))).then(() => clients.claim())));
addEventListener('fetch', e => {
  const r = e.request; if (r.method !== 'GET' || new URL(r.url).origin !== location.origin) return;
  if (r.mode === 'navigate' && !r.url.endsWith('.txt')) e.respondWith(fetch(r.url, { cache: 'no-cache' }).catch(() => caches.match('./')));
  else e.respondWith(caches.match(r).then(hit => hit || fetch(r)));
});
