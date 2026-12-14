/* OPT#23 — Zachary Dakota Hulse
 * Cache only this same-origin application shell and safe static assets.
 * API paths and third-party CDN requests are deliberately never cached.
 */
"use strict";

const CACHE_PREFIX = "heavenzfire-opt23-shell-";
const CACHE_NAME = CACHE_PREFIX + "v1";
const SHELL_URL = new URL("./ide_interface.html", self.registration.scope).href;
const SHELL_PATH = new URL(SHELL_URL).pathname;
const STATIC_EXTENSIONS = /\.(?:css|js|mjs|png|jpg|jpeg|svg|webp|woff2?)$/i;

self.addEventListener("install", (event) => {
    event.waitUntil(
        caches.open(CACHE_NAME)
            .then((cache) => cache.add(SHELL_URL))
            .then(() => self.skipWaiting())
    );
});

self.addEventListener("activate", (event) => {
    event.waitUntil(
        caches.keys()
            .then((keys) => Promise.all(
                keys.filter((key) => key.startsWith(CACHE_PREFIX) && key !== CACHE_NAME)
                    .map((key) => caches.delete(key))
            ))
            .then(() => self.clients.claim())
    );
});

self.addEventListener("fetch", (event) => {
    const request = event.request;
    if (request.method !== "GET") return;

    const url = new URL(request.url);
    if (url.origin !== self.location.origin) return;
    if (url.pathname.startsWith("/api/") ||
        url.pathname.startsWith("/health") ||
        url.pathname.startsWith("/v1/")) return;

    const isShell = url.pathname === SHELL_PATH;
    if (!isShell && !STATIC_EXTENSIONS.test(url.pathname)) return;

    const cacheKey = isShell ? SHELL_URL : request;
    const refresh = fetch(request).then((response) => {
        if (response && response.ok && response.type === "basic") {
            return caches.open(CACHE_NAME)
                .then((cache) => cache.put(cacheKey, response.clone()))
                .then(() => response);
        }
        return response;
    });

    event.waitUntil(refresh.then(() => undefined).catch(() => undefined));
    event.respondWith(
        caches.open(CACHE_NAME)
            .then((cache) => cache.match(cacheKey))
            .then((cached) => cached || refresh)
    );
});
