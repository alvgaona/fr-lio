// Manufacturer STEP files -> GLB (geometry only, split into named parts, CAD frame, millimetres).
// Sources:
//   mid360: https://terra-1-g.djicdn.com/65c028cd298f4669a7f0e40e50ba1131/Mid360/mid-360-asm.stp
//   os1:    https://data.ouster.io/downloads/sensor-cad-models/sensor-cad-gen1-os1.zip
//           (Sensor/os1-04112019_flat_cap_fins_long_term_external.STEP)
// Usage:  npm i occt-import-js
//         node convert_step.mjs mid360 mid-360-asm.stp ../mid360.glb
//         node convert_step.mjs os1 os1-04112019_flat_cap_fins_long_term_external.STEP ../os1.glb
import fs from 'node:fs';
import assert from 'node:assert';
import occtimportjs from 'occt-import-js';

const [kind, src, dst] = process.argv.slice(2);
assert(kind === 'mid360' || kind === 'os1', 'first argument: mid360 or os1');
const occt = await occtimportjs();
const r = occt.ReadStepFile(new Uint8Array(fs.readFileSync(src)), {
  linearUnit: 'millimeter', linearDeflectionType: 'absolute_value', linearDeflection: 0.03, angularDeflection: 0.25,
});
assert(r.success, 'could not read the STEP file');

const parts = {};
const part = (name) => (parts[name] ??= { pos: [], nrm: [], idx: [] });
if (kind === 'mid360') {
  // Part of each mesh, by its index in this exact file (the STEP carries no usable names or colours).
  const PART = ['dome', 'base', 'connector', 'detail', 'detail', 'detail', 'detail', 'pin', 'pin', 'pin', 'pin',
    'screw', 'screw', 'screw', 'screw', 'insert', 'screw', 'screw', 'screw', 'screw', 'body', 'badge'];
  assert(r.meshes.length === PART.length, 'unexpected STEP content');
  r.meshes.forEach((m, i) => {
    const p = part(PART[i]), base = p.pos.length / 3;
    for (const v of m.attributes.position.array) p.pos.push(v);
    for (const v of m.attributes.normal.array) p.nrm.push(v);
    for (const v of m.index.array) p.idx.push(v + base);
  });
} else {
  // One solid whose faces carry three colours: split the triangles by face colour.
  const PART = { '0.59,0.64,0.85': 'alu', none: 'cap', '0.05,0.05,0.05': 'window' };
  assert(r.meshes.length === 1, 'unexpected STEP content');
  const m = r.meshes[0], pos = m.attributes.position.array, nrm = m.attributes.normal.array, idx = m.index.array, remap = {};
  for (const f of m.brep_faces) {
    const name = PART[f.color ? f.color.map((c) => c.toFixed(2)).join(',') : 'none'];
    assert(name, `unexpected face colour ${f.color}`);
    const p = part(name), map = (remap[name] ??= new Map());
    for (let i = f.first * 3; i <= f.last * 3 + 2; i++) {
      const v = idx[i];
      if (!map.has(v)) { map.set(v, p.pos.length / 3); p.pos.push(pos[3 * v], pos[3 * v + 1], pos[3 * v + 2]); p.nrm.push(nrm[3 * v], nrm[3 * v + 1], nrm[3 * v + 2]); }
      p.idx.push(map.get(v));
    }
  }
}

const chunks = [], gltf = {
  asset: { version: '2.0', generator: 'convert_step.mjs' }, scene: 0, scenes: [{ nodes: [] }],
  nodes: [], meshes: [], accessors: [], bufferViews: [], buffers: [{ byteLength: 0 }],
};
let offset = 0;
const add = (typed, target, type, minmax) => {
  const buf = Buffer.from(typed.buffer);
  gltf.bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: buf.length, target });
  gltf.accessors.push({ bufferView: gltf.bufferViews.length - 1, componentType: typed instanceof Uint32Array ? 5125 : 5126,
    count: typed.length / (type === 'VEC3' ? 3 : 1), type, ...minmax });
  chunks.push(buf); offset += buf.length; // all 4-byte types, so already aligned
  return gltf.accessors.length - 1;
};
const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
let tris = 0;
for (const [name, p] of Object.entries(parts)) {
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < p.pos.length; i++) { const k = i % 3; min[k] = Math.min(min[k], p.pos[i]); max[k] = Math.max(max[k], p.pos[i]); }
  for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], min[k]); hi[k] = Math.max(hi[k], max[k]); }
  const POSITION = add(new Float32Array(p.pos), 34962, 'VEC3', { min, max });
  const NORMAL = add(new Float32Array(p.nrm), 34962, 'VEC3');
  const indices = add(new Uint32Array(p.idx), 34963, 'SCALAR');
  gltf.meshes.push({ name, primitives: [{ attributes: { POSITION, NORMAL }, indices }] });
  gltf.nodes.push({ name, mesh: gltf.meshes.length - 1 });
  gltf.scenes[0].nodes.push(gltf.nodes.length - 1);
  tris += p.idx.length / 3;
}
gltf.buffers[0].byteLength = offset;

// Mid-360 spec sheet: 65 x 65 x 60 mm. OS1 (first generation): 85 mm diameter body, 73.5 mm tall.
// Both have a connector that sticks out of that footprint on one side.
const size = hi.map((v, k) => v - lo[k]);
const want = kind === 'mid360' ? [60, 65] : [73.5, 87];   // [height y, width across the connector-free axis]
assert(Math.abs(size[1] - want[0]) < 0.5 && Math.abs(Math.min(size[0], size[2]) - want[1]) < 0.5, `unexpected size ${size}`);

let json = Buffer.from(JSON.stringify(gltf));
json = Buffer.concat([json, Buffer.alloc((4 - json.length % 4) % 4, 0x20)]);
const bin = Buffer.concat(chunks);
const head = Buffer.alloc(12), jh = Buffer.alloc(8), bh = Buffer.alloc(8);
head.writeUInt32LE(0x46546c67, 0); head.writeUInt32LE(2, 4); head.writeUInt32LE(28 + json.length + bin.length, 8);
jh.writeUInt32LE(json.length, 0); jh.writeUInt32LE(0x4e4f534a, 4);
bh.writeUInt32LE(bin.length, 0); bh.writeUInt32LE(0x004e4942, 4);
fs.writeFileSync(dst, Buffer.concat([head, jh, json, bh, bin]));
console.log(`${Object.keys(parts).join(', ')}: ${tris} triangles, ${size.map(v => v.toFixed(1)).join(' x ')} mm -> ${dst}`);
