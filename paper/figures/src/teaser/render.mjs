// Render three.js jobs (prepare_jobs.py) headlessly: node render.mjs JOBDIR OUTDIR SCALE NAME...
import { createRequire } from 'module';
const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
import http from 'http';
import fs from 'fs';
import path from 'path';
const [jobDir, outDir, scaleArg, ...names] = process.argv.slice(2);
const scale = Number(scaleArg || 2);
const libDir = path.join(path.dirname(new URL(import.meta.url).pathname), 'lib', 'node_modules', 'three', 'build');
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
    const c = new THREE.Color().setRGB(m.color[0], m.color[1], m.color[2], THREE.SRGBColorSpace);
    const mat = new THREE.MeshStandardMaterial({color: c, roughness: light.roughness, metalness: 0,
                                                flatShading: light.flat, side: THREE.DoubleSide});
    scene.add(new THREE.Mesh(g, mat));
  }
  const cam = new THREE.PerspectiveCamera(job.camera.fov, W / H, job.camera.near, job.camera.far);
  cam.position.fromArray(job.camera.position); cam.up.fromArray(job.camera.up); cam.lookAt(...job.camera.target);
  cam.setViewOffset(W, H, -job.camera.shift[0], -job.camera.shift[1], W, H);
  cam.updateProjectionMatrix();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8a8a, light.hemi));
  const key = new THREE.DirectionalLight(0xffffff, light.key);
  // key light from the camera's upper left, fill from the right
  const fwd = new THREE.Vector3().subVectors(new THREE.Vector3(...job.camera.target), cam.position).normalize();
  const right = new THREE.Vector3().crossVectors(fwd, cam.up).normalize();
  const up = new THREE.Vector3().crossVectors(right, fwd).normalize();
  const tgt = new THREE.Vector3(...job.camera.target);
  key.position.copy(cam.position).addScaledVector(right, -light.keyside * cam.position.distanceTo(tgt)).addScaledVector(up, light.keyup * cam.position.distanceTo(tgt));
  key.target.position.copy(tgt); scene.add(key); scene.add(key.target);
  const fill = new THREE.DirectionalLight(0xffffff, light.fill);
  fill.position.copy(cam.position).addScaledVector(right, cam.position.distanceTo(tgt)); fill.target.position.copy(tgt);
  scene.add(fill); scene.add(fill.target);
  if (light.head) {
    const head = new THREE.DirectionalLight(0xffffff, light.head);
    head.position.copy(cam.position); head.target.position.copy(tgt); scene.add(head); scene.add(head.target);
  }
  if (light.top) {
    const top = new THREE.DirectionalLight(0xffffff, light.top);
    top.position.copy(tgt).add(new THREE.Vector3(0, 0, cam.position.distanceTo(tgt)));
    top.target.position.copy(tgt); scene.add(top); scene.add(top.target);
  }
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
const light = JSON.parse(process.env.LIGHT || '{"hemi":1.4,"key":1.2,"fill":0.2,"keyside":0.5,"keyup":0.3,"roughness":0.6,"flat":true,"top":3.5,"head":2.0}');
for (const name of names) {
  const job = JSON.parse(fs.readFileSync(path.join(jobDir, name + '.json'), 'utf8'));
  const url = await page.evaluate(([j, s, l]) => window.renderJob(j, s, l), [job, scale, light]);
  fs.writeFileSync(path.join(outDir, name + '.png'), Buffer.from(url.split(',')[1], 'base64'));
  console.log('rendered', name);
}
await browser.close(); server.close();
