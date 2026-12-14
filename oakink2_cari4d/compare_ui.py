#!/usr/bin/env python3
"""Lightweight local UI: OakInk2 GT pose vs CARI4D pose (synced side-by-side)."""

from __future__ import annotations

import argparse
import json
import mimetypes
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import quote, unquote

DEFAULT_ROOT = Path("data/cari4d-demo/oakink2")


def list_sequences(root: Path) -> List[str]:
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and (p / "meta.json").exists())


def resolve_seq(root: Path, seq: str) -> Dict[str, Optional[str]]:
    seq_dir = root / seq
    meta = json.loads((seq_dir / "meta.json").read_text()) if (seq_dir / "meta.json").exists() else {}

    def first_existing(paths):
        for p in paths:
            if p and Path(p).exists():
                return str(Path(p).resolve())
        return None

    gt = first_existing(
        [meta.get("gt_pose_video")]
        + [str(p) for p in sorted((seq_dir / "gt_pose").glob("*.mp4"))]
    )
    rgb = first_existing(
        [meta.get("rgb_video")]
        + [str(p) for p in sorted((seq_dir / "videos").glob("*.mp4"))]
    )
    cari_dir = seq_dir / "cari4d_pose"
    ready = sorted(p for p in cari_dir.glob("*.mp4") if "PENDING" not in p.name.upper()) if cari_dir.exists() else []
    pending = sorted(cari_dir.glob("*PENDING*.mp4")) if cari_dir.exists() else []
    cari = str(ready[0].resolve()) if ready else (str(pending[0].resolve()) if pending else None)

    return {
        "seq": seq,
        "meta": meta,
        "rgb": rgb,
        "gt": gt,
        "cari4d": cari,
        "pending": bool(cari and "PENDING" in Path(cari).name.upper()),
        "note": meta.get("note", ""),
    }


HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>OakInk2 vs CARI4D</title>
<style>
  :root { --bg:#0f1419; --panel:#1a222c; --text:#e8eef5; --muted:#9aa7b5; --accent:#3dbbff; --warn:#ffb020; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif; background:var(--bg); color:var(--text); }
  header { padding:18px 22px; border-bottom:1px solid #2a3542; display:flex; gap:16px; flex-wrap:wrap; align-items:center; }
  h1 { font-size:18px; margin:0; font-weight:650; letter-spacing:0.2px; }
  select, button { background:var(--panel); color:var(--text); border:1px solid #334152; border-radius:8px; padding:8px 12px; }
  button { cursor:pointer; }
  button:hover { border-color:var(--accent); }
  .wrap { padding:18px 22px 40px; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  @media (max-width: 960px) { .grid { grid-template-columns:1fr; } }
  .card { background:var(--panel); border:1px solid #2a3542; border-radius:12px; overflow:hidden; }
  .card h2 { margin:0; padding:12px 14px; font-size:14px; font-weight:600; border-bottom:1px solid #2a3542; color:var(--muted); }
  video { width:100%; display:block; background:#000; max-height:62vh; }
  .meta { margin-top:14px; padding:14px; background:var(--panel); border-radius:12px; border:1px solid #2a3542; white-space:pre-wrap; color:var(--muted); font-size:13px; line-height:1.45; }
  .badge { display:inline-block; padding:2px 8px; border-radius:999px; font-size:12px; margin-left:8px; }
  .ok { background:#163527; color:#6dffb0; }
  .pending { background:#3a2b10; color:var(--warn); }
  .controls { display:flex; gap:8px; flex-wrap:wrap; }
</style>
</head>
<body>
<header>
  <h1>OakInk2 GT vs CARI4D Pose</h1>
  <label>Sequence
    <select id="seq"></select>
  </label>
  <div class="controls">
    <button id="play">Play both</button>
    <button id="pause">Pause</button>
    <button id="sync">Sync to t=0</button>
  </div>
</header>
<div class="wrap">
  <div class="grid">
    <div class="card">
      <h2>OakInk2 GT pose <span id="gtBadge" class="badge ok">GT</span></h2>
      <video id="gt" controls playsinline></video>
    </div>
    <div class="card">
      <h2>CARI4D pose <span id="cariBadge" class="badge pending">...</span></h2>
      <video id="cari" controls playsinline></video>
    </div>
  </div>
  <div class="card" style="margin-top:14px">
    <h2>Raw RGB</h2>
    <video id="rgb" controls playsinline></video>
  </div>
  <div class="meta" id="meta"></div>
</div>
<script>
async function loadSeqs() {
  const r = await fetch('/api/sequences');
  const seqs = await r.json();
  const sel = document.getElementById('seq');
  sel.innerHTML = '';
  seqs.forEach(s => {
    const o = document.createElement('option');
    o.value = s; o.textContent = s; sel.appendChild(o);
  });
  if (seqs.length) await selectSeq(seqs[0]);
}
async function selectSeq(seq) {
  const r = await fetch('/api/seq/' + encodeURIComponent(seq));
  const d = await r.json();
  const media = (p) => p ? ('/media?path=' + encodeURIComponent(p)) : '';
  document.getElementById('gt').src = media(d.gt);
  document.getElementById('cari').src = media(d.cari4d);
  document.getElementById('rgb').src = media(d.rgb);
  const badge = document.getElementById('cariBadge');
  if (!d.cari4d) { badge.textContent = 'missing'; badge.className = 'badge pending'; }
  else if (d.pending) { badge.textContent = 'CUDA pending'; badge.className = 'badge pending'; }
  else { badge.textContent = 'ready'; badge.className = 'badge ok'; }
  document.getElementById('meta').textContent =
    `seq: ${d.seq}\\ncam: ${d.meta.cam_name || ''} (${d.meta.cam_serial || ''})\\nframes: ${d.meta.num_frames || ''}\\nobjects: ${(d.meta.objects||[]).join(', ')}\\n\\n${d.note || ''}`;
}
document.getElementById('seq').addEventListener('change', e => selectSeq(e.target.value));
function both(fn) { ['gt','cari','rgb'].forEach(id => { const v=document.getElementById(id); if (v.src) fn(v); }); }
document.getElementById('play').onclick = () => both(v => v.play());
document.getElementById('pause').onclick = () => both(v => v.pause());
document.getElementById('sync').onclick = () => both(v => { v.currentTime = 0; });
// keep GT and CARI4D roughly synced while scrubbing GT
document.getElementById('gt').addEventListener('timeupdate', () => {
  const gt = document.getElementById('gt');
  const cari = document.getElementById('cari');
  if (cari.src && Math.abs(cari.currentTime - gt.currentTime) > 0.25) cari.currentTime = gt.currentTime;
});
loadSeqs();
</script>
</body>
</html>
"""


def make_handler(root: Path, project_root: Path):
    root = root.resolve()
    project_root = project_root.resolve()

    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/sequences":
                body = json.dumps(list_sequences(root)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path.startswith("/api/seq/"):
                seq = unquote(self.path[len("/api/seq/") :])
                body = json.dumps(resolve_seq(root, seq)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path.startswith("/media?"):
                # /media?path=/abs/or/rel
                from urllib.parse import parse_qs, urlparse

                qs = parse_qs(urlparse(self.path).query)
                raw = qs.get("path", [""])[0]
                path = Path(unquote(raw)).resolve()
                allowed = [root, project_root / "data", project_root / "output"]
                if not any(str(path).startswith(str(a.resolve())) for a in allowed):
                    self.send_error(403, "path not allowed")
                    return
                if not path.exists():
                    self.send_error(404, "file not found")
                    return
                ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
                data = path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(404)

        def log_message(self, fmt, *args):
            print("[ui]", fmt % args)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    root = args.root
    if not root.is_absolute():
        root = (Path.cwd() / root).resolve()
    handler = make_handler(root, project_root)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    import socket

    node = socket.gethostname()
    print(f"Open http://127.0.0.1:{args.port}/  (on this node)")
    print(f"Bound {args.host}:{args.port}")
    print(f"Serving sequences under {root}")
    print("If using Open OnDemand reverse proxy, try:")
    print(f"  https://<YOUR-OOD-HOST>/rnode/{node}/{args.port}/")
    print(f"  https://<YOUR-OOD-HOST>/node/{node}/{args.port}/")
    server.serve_forever()


if __name__ == "__main__":
    main()
