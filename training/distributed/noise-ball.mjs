// cos(dW_k, dW_k+1) between consecutive checkpoints -- plan section 5a item 2.
// h2 sits at -0.07 (a random walk); an arm that is LEARNING shows > +0.2. This turns
// negative BEFORE the Elo flattens, which is why it is the earliest plateau signal.
// weights.bin is raw float32, so this needs no torch and no new worker.
import { trainingDir } from '../paths.mjs';
import { readFileSync, existsSync } from 'node:fs';
const arms = process.argv[2].split(',');
const root = process.argv[3] || `${trainingDir}/runs`;
const load = (p) => { const b = readFileSync(p); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); };
const sub = (a, b) => { const o = new Float32Array(a.length); for (let i = 0; i < a.length; i++) o[i] = a[i] - b[i]; return o; };
const cos = (a, b) => { let d = 0, na = 0, nb = 0; for (let i = 0; i < a.length; i++) { d += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i]; } return d / Math.sqrt(na*nb); };
for (const arm of arms) {
  const it = (k) => `${root}/${arm}/weights/iter-${String(k).padStart(3,'0')}/weights.bin`;
  const present = []; for (let k = 0; k <= 45; k++) if (existsSync(it(k))) present.push(k);
  if (present.length < 3) { console.log(`${arm}: only ${present.length} checkpoints, skipping`); continue; }
  const cosines = [];
  let wPrev = load(it(present[0])), wCur = load(it(present[1]));
  let dPrev = sub(wCur, wPrev);
  for (let i = 2; i < present.length; i++) {
    const wNext = load(it(present[i]));
    const dCur = sub(wNext, wCur);
    cosines.push({ k: present[i-1], c: cos(dPrev, dCur) });
    wPrev = wCur; wCur = wNext; dPrev = dCur;
  }
  const mean = (xs) => xs.reduce((a,b)=>a+b,0)/xs.length;
  const all = cosines.map(x=>x.c);
  const last10 = all.slice(-10), first10 = all.slice(0,10);
  console.log(`${arm}  n=${all.length}  mean=${mean(all).toFixed(3)}  first10=${mean(first10).toFixed(3)}  last10=${mean(last10).toFixed(3)}  min=${Math.min(...all).toFixed(3)}  max=${Math.max(...all).toFixed(3)}`);
  const tail = cosines.slice(-8).map(x=>`${x.k}:${x.c.toFixed(2)}`).join(' ');
  console.log(`      last 8 per-iteration: ${tail}`);
}
