// The teaser's headless three.js renderer (paper/figures/src/teaser/render.mjs) with per-vertex colours:
// a mesh may carry "col": [byte offset, vertex count] of linear RGB float32 colours in the job's .bin.
// usage: node render_vc.mjs JOBDIR OUTDIR SCALE NAME...
import { createRequire } from 'module';
const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
import http from 'http';
import fs from 'fs';
import path from 'path';
const [jobDir, outDir, scaleArg, ...names] = process.argv.slice(2);
const scale = Number(scaleArg || 1);
const libDir = path.resolve(path.dirname(new URL(import.meta.url).pathname),
  '../../../figures/src/teaser/lib/node_modules/three/build');   // npm install three@0.170.0 there
const page_html = `<!doctype html><html><head><script type="importmap">{"imports":{"three":"/three/three.module.js"}}</script></head>
<body style="margin:0;background:transparent"><script type="module">
import * as THREE from 'three';
window.renderJob = async (job, scale, light) => {
  const buf = await (await fetch('/jobs/' + job.bin)).arrayBuffer();
  const [W, H] = job.size;
  const renderer = new THREE.WebGLRenderer({antialias: true, alpha: true, preserveDrawingBuffer: true});
  renderer.setPixelRatio(1); renderer.setSize(W * scale, H * scale);
  renderer.setClearColor(0xffffff, 0);
  const scene = new THREE.Scene();
  for (const m of job.meshes) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buf, m.pos[0], m.pos[1] * 3), 3));
    g.setIndex(new THREE.BufferAttribute(new Uint32Array(buf, m.idx[0], m.idx[1]), 1));
    g.computeVertexNormals();
    let mat;
    if (m.col) {
      g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(buf, m.col[0], m.col[1] * 3), 3));
      mat = new THREE.MeshStandardMaterial({vertexColors: true, roughness: light.roughness, metalness: 0,
                                            flatShading: light.flat, side: THREE.DoubleSide});
    } else {
      const c = new THREE.Color().setRGB(m.color[0], m.color[1], m.color[2], THREE.SRGBColorSpace);
      mat = new THREE.MeshStandardMaterial({color: c, roughness: light.roughness, metalness: 0,
                                            flatShading: light.flat, side: THREE.DoubleSide});
    }
    scene.add(new THREE.Mesh(g, mat));
  }
  const cam = new THREE.PerspectiveCamera(job.camera.fov, W / H, job.camera.near, job.camera.far);
  cam.position.fromArray(job.camera.position); cam.up.fromArray(job.camera.up); cam.lookAt(...job.camera.target);
  cam.updateProjectionMatrix();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8a8a, light.hemi));
  const fwd = new THREE.Vector3().subVectors(new THREE.Vector3(...job.camera.target), cam.position).normalize();
  const right = new THREE.Vector3().crossVectors(fwd, cam.up).normalize();
  const up = new THREE.Vector3().crossVectors(right, fwd).normalize();
  const tgt = new THREE.Vector3(...job.camera.target);
  const d = cam.position.distanceTo(tgt);
  const key = new THREE.DirectionalLight(0xffffff, light.key);
  key.position.copy(cam.position).addScaledVector(right, -light.keyside * d).addScaledVector(up, light.keyup * d);
  key.target.position.copy(tgt); scene.add(key); scene.add(key.target);
  const fill = new THREE.DirectionalLight(0xffffff, light.fill);
  fill.position.copy(cam.position).addScaledVector(right, d); fill.target.position.copy(tgt);
  scene.add(fill); scene.add(fill.target);
  const head = new THREE.DirectionalLight(0xffffff, light.head);
  head.position.copy(cam.position); head.target.position.copy(tgt); scene.add(head); scene.add(head.target);
  renderer.render(scene, cam);
  const url = renderer.domElement.toDataURL('image/png');
  renderer.dispose();
  return url;
};
window.ready = true;
</script></body></html>`;
const server = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  let file = null, type = 'application/octet-stream';
  if (u === '/' || u === '/index.html') { res.writeHead(200, {'Content-Type': 'text/html'}); return res.end(page_html); }
  if (u.startsWith('/three/')) { file = path.join(libDir, path.basename(u)); type = 'text/javascript'; }
  if (u.startsWith('/jobs/')) { file = path.join(jobDir, path.basename(u)); }
  if (!file || !fs.existsSync(file)) { res.writeHead(404); return res.end(); }
  res.writeHead(200, {'Content-Type': type}); fs.createReadStream(file).pipe(res);
});
await new Promise(r => server.listen(0, '127.0.0.1', r));
const port = server.address().port;
const browser = await chromium.launch({args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist']});
const page = await browser.newPage();
page.on('console', m => { if (m.type() === 'error') console.log('page:', m.text()); });
await page.goto(`http://127.0.0.1:${port}/`);
await page.waitForFunction(() => window.ready === true);
const light = JSON.parse(process.env.LIGHT || '{"hemi":1.6,"key":1.1,"fill":0.25,"keyside":0.5,"keyup":0.4,"roughness":0.75,"flat":false,"head":1.2}');
for (const name of names) {
  const job = JSON.parse(fs.readFileSync(path.join(jobDir, name + '.json'), 'utf8'));
  const url = await page.evaluate(([j, s, l]) => window.renderJob(j, s, l), [job, scale, light]);
  fs.writeFileSync(path.join(outDir, name + '.png'), Buffer.from(url.split(',')[1], 'base64'));
  console.log('rendered', name);
}
await browser.close(); server.close();
