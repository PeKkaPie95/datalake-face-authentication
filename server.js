const http = require('http');

const server = http.createServer((req, res) => {
  if (req.method === 'POST' && req.url === '/attendance/sync') {
    let body = '';
    req.on('data', chunk => { body += chunk; });
    req.on('end', () => {
      try {
        const { records } = JSON.parse(body);
        console.log(`[SYNC] Received ${records.length} record(s):`);
        records.forEach(r => {
          console.log(`  → ${r.userName} (${r.userId}) at ${new Date(r.timestamp).toISOString()}, similarity: ${r.similarity}`);
        });
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ success: true, synced: records.length }));
      } catch (err) {
        console.error('[SYNC] Failed to parse payload:', err.message);
        res.writeHead(400);
        res.end(JSON.stringify({ error: 'Invalid JSON' }));
      }
    });
  } else {
    res.writeHead(404);
    res.end();
  }
});

server.listen(3000, '0.0.0.0', () => {
  console.log('[Mock Server] Listening on http://0.0.0.0:3000');
});
