// Serve dist/ on this machine, to try the page after a build.
//   npm run serve            http://127.0.0.1:8787/   (and the base path, if the build was given one)
//   npm run serve -- 9000    another port
// It sends the two headers that make the page cross-origin isolated, so the network can use threads, and
// tells the browser to keep nothing, so a rebuild is seen at once. It is for trying the page, not for hosting it.
// It refuses an address that climbs out of dist/, but it does follow a symbolic link inside dist/ to wherever
// that points: dist/ is the build's own output and holds none, and this is no place to serve anything else from.
import { createReadStream, existsSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const DIST = path.join(path.dirname(fileURLToPath(import.meta.url)), 'dist');
const PORT = Number(process.argv[2]) || 8787;
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8',
  '.json': 'application/json', '.wasm': 'application/wasm', '.svg': 'image/svg+xml', '.txt': 'text/plain; charset=utf-8', '.onnx': 'application/octet-stream', '.bin': 'application/octet-stream' };
if (!existsSync(DIST)) { console.error('There is no dist/ yet: npm run build'); process.exit(1); }

createServer((req, res) => {
  let rel;
  try { rel = decodeURIComponent(new URL(req.url, 'http://x').pathname); } catch { res.writeHead(400).end(); return; }
  const file = path.join(DIST, rel);
  if (file !== DIST && !file.startsWith(DIST + path.sep)) { res.writeHead(403).end(); return; }            // nothing outside dist/
  const isDir = existsSync(file) && statSync(file).isDirectory();
  if (isDir && !rel.endsWith('/')) { res.writeHead(307, { Location: rel + '/' }).end(); return; }      // relative addresses need the slash
  const target = isDir ? path.join(file, 'index.html') : file;
  if (!existsSync(target) || !statSync(target).isFile() || path.basename(target) === '_headers') { res.writeHead(404, { 'Content-Type': 'text/plain' }).end('Not found\n'); return; }
  res.writeHead(200, {
    'Content-Type': TYPES[path.extname(target)] || 'application/octet-stream', 'Content-Length': statSync(target).size,
    'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp', 'Cache-Control': 'no-store'
  });
  if (req.method === 'HEAD') res.end(); else createReadStream(target).pipe(res);
}).listen(PORT, '127.0.0.1', () => console.log(`dist/ is at http://127.0.0.1:${PORT}/`));
