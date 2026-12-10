import http from 'node:http';
import {readFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import path from 'node:path';

const root = path.dirname(fileURLToPath(import.meta.url));
const port = Number(process.env.PORT || 4173);
const types = {'.html':'text/html; charset=utf-8','.css':'text/css; charset=utf-8','.js':'text/javascript; charset=utf-8','.json':'application/json; charset=utf-8','.svg':'image/svg+xml'};
http.createServer(async (req, res) => {
  const pathname = new URL(req.url, 'http://localhost').pathname;
  const name = pathname === '/' ? 'index.html' : pathname.slice(1);
  // Serve only the demo's public files, never repository files or local archives.
  if (!['index.html','styles.css','app.js','data.json','live.html','live.js','live.css'].includes(name)) {
    res.writeHead(404); return res.end('Not found');
  }
  try {
    const data = await readFile(path.join(root, name));
    res.writeHead(200, {'Content-Type': types[path.extname(name)], 'Cache-Control':'no-cache', 'X-Content-Type-Options':'nosniff'});
    res.end(data);
  } catch { res.writeHead(500); res.end('Demo asset unavailable'); }
}).listen(port, '127.0.0.1', () => console.log(`LLM Triage dashboard: http://127.0.0.1:${port}`));
