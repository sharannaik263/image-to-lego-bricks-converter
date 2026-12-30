// Small dependency-free WebGL brick viewer.
// model: {shape:[x,y,z], zscale, palette:["#rrggbb"], parts:[[x,y,z,w,d,h,color,step]]}
// or {size:[x,y,z], palette, mesh:{unit, v:base64 int16, f:base64 uint32, e:base64 int16},
//     bodies:[[firstFace,faces,firstEdge,edges,colour,colourOfWholePiece,step]]}
function brickViewer(canvas, model) {
  const gl = canvas.getContext("webgl", { antialias: true, alpha: true });
  if (!gl) { canvas.replaceWith(Object.assign(document.createElement("p"), { textContent: "3D view needs WebGL, which this browser has turned off." })); return null; }
  const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255);
  const pal = model.palette.map(hex), Z = model.zscale;
  const tri = [], lin = [];
  const v = (a, p, n, c, s) => a.push(p[0], p[1], p[2], n[0], n[1], n[2], c[0], c[1], c[2], s);
  const N = 14, circ = [...Array(N + 1)].map((_, i) => [Math.cos(i / N * 2 * Math.PI), Math.sin(i / N * 2 * Math.PI)]);
  let plain = false;                       // one colour per piece
  const raw = (s, T) => new T(Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer);
  const M = model.mesh && { v: raw(model.mesh.v, Int16Array), f: raw(model.mesh.f, Uint32Array), e: raw(model.mesh.e, Int16Array), u: model.mesh.unit };
  function meshes() {
    tri.length = lin.length = 0;
    const P = i => [M.v[3 * i] * M.u, M.v[3 * i + 1] * M.u, M.v[3 * i + 2] * M.u];
    for (const [f0, fn, e0, en, c1, c2, s] of model.bodies) {
      const c = pal[plain ? c2 : c1];
      for (let i = f0; i < f0 + fn; i++) {
        const a = P(M.f[3 * i]), b = P(M.f[3 * i + 1]), d = P(M.f[3 * i + 2]);
        const p = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], q = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
        const n = [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]], l = Math.hypot(...n) || 1;
        n[0] /= l; n[1] /= l; n[2] /= l;
        v(tri, a, n, c, s); v(tri, b, n, c, s); v(tri, d, n, c, s);
      }
      for (let i = e0; i < e0 + 2 * en; i++) v(lin, [M.e[3 * i] * M.u, M.e[3 * i + 1] * M.u, M.e[3 * i + 2] * M.u], [0, 0, 1], c, s);
    }
  }
  if (M) meshes();
  for (const [x, y, z, w, d, h, ci, s] of model.parts || []) {
    const c = pal[ci], g = 0.012, a = [x + g, y + g, z * Z], b = [x + w - g, y + d - g, (z + h) * Z];
    const P = (i, j, k) => [i ? b[0] : a[0], j ? b[1] : a[1], k ? b[2] : a[2]];
    const quad = (q, n) => [0, 1, 2, 0, 2, 3].forEach(i => v(tri, q[i], n, c, s));
    quad([P(0,0,1), P(1,0,1), P(1,1,1), P(0,1,1)], [0,0,1]); quad([P(0,0,0), P(0,1,0), P(1,1,0), P(1,0,0)], [0,0,-1]);
    quad([P(0,0,0), P(1,0,0), P(1,0,1), P(0,0,1)], [0,-1,0]); quad([P(0,1,0), P(0,1,1), P(1,1,1), P(1,1,0)], [0,1,0]);
    quad([P(0,0,0), P(0,0,1), P(0,1,1), P(0,1,0)], [-1,0,0]); quad([P(1,0,0), P(1,1,0), P(1,1,1), P(1,0,1)], [1,0,0]);
    for (const [i, j] of [[0,0],[0,1],[1,0],[1,1]]) {
      v(lin, P(i,j,0), [0,0,1], c, s); v(lin, P(i,j,1), [0,0,1], c, s);
      for (const k of [0,1]) if (i === j) { v(lin, P(i,j,k), [0,0,1], c, s); v(lin, P(1-i,j,k), [0,0,1], c, s); v(lin, P(i,j,k), [0,0,1], c, s); v(lin, P(i,1-j,k), [0,0,1], c, s); }
    }
    // Studs are drawn even where a later part will cover them: earlier steps need them.
    for (let i = 0; i < w; i++) for (let j = 0; j < d; j++) {
      const cx = x + i + .5, cy = y + j + .5, t = b[2], u = t + .225, r = .3;
      for (let k = 0; k < N; k++) {
        const [c0, s0] = circ[k], [c1, s1] = circ[k + 1];
        const A = [cx + r*c0, cy + r*s0], B = [cx + r*c1, cy + r*s1];
        v(tri, [...A, t], [c0,s0,0], c, s); v(tri, [...B, t], [c1,s1,0], c, s); v(tri, [...B, u], [c1,s1,0], c, s);
        v(tri, [...A, t], [c0,s0,0], c, s); v(tri, [...B, u], [c1,s1,0], c, s); v(tri, [...A, u], [c0,s0,0], c, s);
        v(tri, [cx, cy, u], [0,0,1], c, s); v(tri, [...A, u], [0,0,1], c, s); v(tri, [...B, u], [0,0,1], c, s);
        v(lin, [...A, u], [0,0,1], c, s); v(lin, [...B, u], [0,0,1], c, s);
      }
    }
  }
  const sh = (t, src) => { const o = gl.createShader(t); gl.shaderSource(o, src); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw gl.getShaderInfoLog(o); return o; };
  const prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, `attribute vec3 p,n,c; attribute float s; uniform mat4 m; uniform mat3 r; uniform float step,line; varying vec3 col;
    void main(){ if(s>step){ gl_Position=vec4(2.,2.,2.,1.); return; }
      gl_Position=m*vec4(p,1.); if(line>.5) gl_Position.z-=.0006*gl_Position.w;
      vec3 q=r*n; float l=.42+.5*max(0.,dot(normalize(q),normalize(vec3(.35,.75,.6))))+.12*max(0.,n.z);
      bool isNew=abs(s-step)<.5; vec3 base=c;
      if(step<9e5 && !isNew) base=mix(c,vec3(.78),.62);
      if(line>.5) col=isNew? vec3(.86,.12,.05) : (step<9e5? base*.72 : c*.45+vec3(.05)); else col=base*l+vec3(.04); }`));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, "precision mediump float; varying vec3 col; void main(){ gl_FragColor=vec4(col,1.); }"));
  gl.linkProgram(prog); gl.useProgram(prog);
  const buf = arr => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(arr), gl.STATIC_DRAW); return [b, arr.length / 10]; };
  let T = buf(tri), L = buf(lin);
  const U = n => gl.getUniformLocation(prog, n);
  const S = model.size || [model.shape[0], model.shape[1], model.shape[2] * Z], ctr = S.map(q => q / 2), R = Math.hypot(...S) / 2;
  let yaw = -0.6, pitch = 0.5, zoom = 1, step = 1e6;
  function draw() {
    const dpr = window.devicePixelRatio || 1, W = canvas.clientWidth * dpr | 0, H = canvas.clientHeight * dpr | 0;
    if (!W || !H) return;
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    gl.viewport(0, 0, W, H); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST);
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    // Rows of the view rotation: screen right, screen up, towards the viewer.
    const r = [[cy, sy, 0], [-sy * sp, cy * sp, cp], [sy * cp, -cy * cp, sp]];
    const k = Math.min(W, H * 1.5) / W, sx = zoom * k * 1.05 / R, syy = sx * W / H, m = new Float32Array(16);
    for (let j = 0; j < 3; j++) { m[j*4] = r[0][j] * sx; m[j*4+1] = r[1][j] * syy; m[j*4+2] = -r[2][j] / (R * 3); }
    for (let i = 0; i < 3; i++) m[12 + i] = -(m[i] * ctr[0] + m[4 + i] * ctr[1] + m[8 + i] * ctr[2]);
    m[15] = 1;
    gl.uniformMatrix4fv(U("m"), false, m);
    gl.uniformMatrix3fv(U("r"), false, new Float32Array([r[0][0], r[1][0], r[2][0], r[0][1], r[1][1], r[2][1], r[0][2], r[1][2], r[2][2]]));
    gl.uniform1f(U("step"), step);
    for (const [[b, n], mode, line] of [[T, gl.TRIANGLES, 0], [L, gl.LINES, 1]]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.uniform1f(U("line"), line);
      [["p", 3, 0], ["n", 3, 12], ["c", 3, 24], ["s", 1, 36]].forEach(([a, sz, o]) => { const l = gl.getAttribLocation(prog, a); if (l >= 0) { gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, sz, gl.FLOAT, false, 40, o); } });
      gl.drawArrays(mode, 0, n);
    }
  }
  const req = () => requestAnimationFrame(draw);
  const ptr = new Map(); let pinch = 0;
  canvas.style.touchAction = "none";
  canvas.addEventListener("pointerdown", e => { ptr.set(e.pointerId, [e.clientX, e.clientY]); canvas.setPointerCapture(e.pointerId); pinch = 0; });
  canvas.addEventListener("pointermove", e => {
    if (!ptr.has(e.pointerId)) return;
    const o = ptr.get(e.pointerId); ptr.set(e.pointerId, [e.clientX, e.clientY]);
    if (ptr.size === 1) { yaw -= (e.clientX - o[0]) * .008; pitch = Math.max(-1.5, Math.min(1.5, pitch + (e.clientY - o[1]) * .008)); }
    else { const [a, b] = [...ptr.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (pinch) zoom = Math.max(.4, Math.min(8, zoom * d / pinch)); pinch = d; }
    req();
  });
  for (const t of ["pointerup", "pointercancel"]) canvas.addEventListener(t, e => { ptr.delete(e.pointerId); pinch = 0; });
  canvas.addEventListener("wheel", e => { e.preventDefault(); zoom = Math.max(.4, Math.min(8, zoom * Math.exp(-e.deltaY * .001))); req(); }, { passive: false });
  new ResizeObserver(req).observe(canvas); req();
  return { setStep(s) { step = s == null ? 1e6 : s; req(); }, setPlain(p) { plain = p; if (M) { meshes(); T = buf(tri); L = buf(lin); } req(); }, view(y, p) { yaw = y; pitch = p; req(); }, draw };
}
