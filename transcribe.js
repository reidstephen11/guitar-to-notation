// Audio -> notes -> beats -> MusicXML. Pure functions, no page access, so they can be tested alone.
// The neural network is Spotify's Basic Pitch (Apache-2.0); lib/model.json and its .bin hold it.
const RATE = 22050, HOP = 256, WIN = RATE * 2 - HOP, OVER = 30, STEP = WIN - OVER * HOP;
const FRAMES_PER_WIN = 172 - OVER; // frames kept from each 2-second window
const TPQ = 12; // ticks in a beat: 16th = 3, triplet 8th = 4, 8th = 6
const LOW = 40, HIGH = 88; // E2 to E6, a 24-fret guitar in standard tuning

const TUNING = [64, 59, 55, 50, 45, 40], TOP_FRET = 22; // strings 1 (thin E) to 6 (thick E)

// Frame number -> seconds. Every window advances by exactly STEP samples.
const frameTime = f => (Math.floor(f / FRAMES_PER_WIN) * STEP + (f % FRAMES_PER_WIN) * HOP) / RATE;

async function runModel(tf, model, audio, progress = () => {}) {
  const pad = OVER * HOP / 2, src = new Float32Array(pad + audio.length);
  src.set(audio, pad);
  const frames = [], onsets = [], n = Math.max(1, Math.ceil(src.length / STEP));
  for (let i = 0; i < n; i++) {
    const w = new Float32Array(WIN);
    w.set(src.subarray(i * STEP, i * STEP + WIN));
    const out = tf.tidy(() => model.execute(tf.tensor(w, [1, WIN, 1]), ['Identity_1', 'Identity_2'])
      .map(t => t.slice([0, OVER / 2, 0], [1, FRAMES_PER_WIN, -1]).squeeze([0])));
    const [f, o] = await Promise.all(out.map(t => t.array()));
    out.forEach(t => t.dispose());
    frames.push(...f); onsets.push(...o);
    progress((i + 1) / n);
  }
  return { frames, onsets };
}

// Network output -> [{t, end, p (MIDI pitch), a (strength), legato}]
function findNotes({ frames, onsets }, { sensitivity = 0.5, single = false, audio = null } = {}) {
  const N = frames.length, on = 0.75 - 0.5 * sensitivity, hold = 0.42 - 0.24 * sensitivity;
  const F = (i, p) => frames[i]?.[p - 21] ?? 0, O = (i, p) => onsets[i]?.[p - 21] ?? 0;
  const used = Array.from({ length: N }, () => new Uint8Array(128)), notes = [];
  const extend = (i, p) => { // follow a pitch until it has been quiet for about 60 ms
    let j = i, quiet = 0;
    while (j < N && quiet < 5) { quiet = F(j, p) < hold || used[j][p] ? quiet + 1 : 0; j++; }
    return j - quiet;
  };
  const add = (i, j, p, legato) => {
    let a = 0; for (let k = i; k < j; k++) { a += F(k, p); used[k][p] = 1; }
    notes.push({ s: i, e: j, p, a: a / (j - i), o: Math.max(O(i, p), O(i + 1, p)), legato });
  };
  // Picked notes: peaks in the onset output. Later ones first, so a repeated note ends the earlier one.
  const picks = [];
  for (let i = 0; i < N; i++) for (let p = LOW; p <= HIGH; p++) {
    const v = O(i, p);
    if (v >= on && v > O(i - 1, p) && v >= O(i + 1, p)) picks.push([i, p]);
  }
  for (const [i, p] of picks.reverse()) { const j = extend(i, p); if (j - i >= 6) add(i, j, p, false); }
  // Notes that sound with no pick attack: hammer-ons, slides, the top of a bend.
  for (let p = LOW; p <= HIGH; p++) for (let i = 0; i < N; i++) {
    if (used[i][p] || F(i, p) < hold + 0.08) continue;
    const j = extend(i, p);
    if (j - i >= 9) add(i, j, p, true);
    i = Math.max(i, j);
  }
  notes.sort((a, b) => a.s - b.s || a.p - b.p);
  const overlap = (a, b) => Math.min(a.e, b.e) - Math.max(a.s, b.s);
  let keep = notes.filter(n => !notes.some(m => { // overtones of a stronger, lower note
    const d = n.p - m.p;
    return [12, 19, 24, 28, 31].includes(d) && overlap(n, m) > 0.6 * (n.e - n.s) && n.s >= m.s - 2 &&
      (n.a < 0.62 * m.a || (n.legato && n.a < 0.9 * m.a));
  }));
  // A no-attack note must grow out of a note next to it; otherwise it is ringing or noise.
  keep = keep.filter(n => !n.legato || keep.some(m => m !== n && m.s < n.s && m.e >= n.s - 6 &&
    Math.abs(m.p - n.p) <= 4 && overlap(n, m) < 0.5 * (n.e - n.s)));
  if (single) {
    const score = n => n.a + 0.5 * n.o;
    keep = keep.filter(n => !keep.some(m => m !== n && score(m) > score(n) &&
      (Math.abs(m.s - n.s) <= 4 || overlap(n, m) > 0.6 * (n.e - n.s))));
  }
  let out = keep.map(n => ({ t: frameTime(n.s), end: frameTime(n.e), p: n.p, a: n.a, legato: n.legato }));
  if (audio) out = checkAttacks(out, audio, sensitivity);
  return out;
}

// How sharply the treble jumps at time t, in dB. A pick stroke gives 6 or more; vibrato and bends about 0.
function attackAt(audio, t) {
  const level = (from, d) => {
    let s = 1e-7, k = 0;
    for (let i = Math.max(1, from * RATE | 0), z = (from + d) * RATE; i < z && i < audio.length; i++, k++) s += (audio[i] - audio[i - 1]) ** 2;
    return 10 * Math.log10(s / Math.max(k, 1) + 1e-9);
  };
  let top = 0; for (let d = -0.03; d <= 0.051; d += 0.01) top = Math.max(top, level(t + d, 0.03) - level(t + d - 0.03, 0.03));
  return top;
}
function checkAttacks(notes, audio, sensitivity) {
  const out = [];
  for (const n of notes) {
    if (attackAt(audio, n.t) >= 3.5) { out.push({ ...n, legato: n.legato && n.a < 0.5 }); continue; }
    const same = out.findLast(m => m.p === n.p && m.end > n.t - 0.12);
    if (same) { same.end = Math.max(same.end, n.end); continue; }              // vibrato: one held note
    const from = out.findLast(m => m.p !== n.p && Math.abs(m.p - n.p) <= 4 && m.end > n.t - 0.12 && m.t < n.t);
    if (from) { out.push({ ...n, legato: true }); continue; }                  // hammer-on, slide or bend
    if (n.a > 0.62 - 0.3 * sensitivity) out.push(n);                           // very soft pick, or noise
  }
  // The pitches a bend or slide passes through on its way are not notes.
  return out.filter((n, i) => !(n.legato && n.end - n.t < 0.11 && out.some(m => m.legato && m.t > n.t && m.t - n.t < 0.13 && Math.abs(m.p - n.p) <= 2)));
}

// Notes struck together become one event (a chord).
function groupEvents(notes, gap = 0.05) {
  const ev = [];
  for (const n of [...notes].sort((a, b) => a.t - b.t)) {
    const e = ev[ev.length - 1];
    if (e && n.t - e.t < gap && !e.notes.some(m => m.p === n.p)) { e.notes.push(n); e.end = Math.max(e.end, n.end); }
    else ev.push({ t: n.t, end: n.end, notes: [n] });
  }
  for (const e of ev) e.legato = e.notes.every(n => n.legato);
  return ev;
}

// ---------- chords
// A strum takes up to about a tenth of a second to cross the strings: gather it into one event.
function strums(notes) {
  const ev = [];
  for (const n of [...notes].sort((a, b) => a.t - b.t)) {
    const e = ev[ev.length - 1];
    if (e && n.t - e.last < 0.055 && n.t - e.t < 0.125) { e.last = n.t; e.end = Math.max(e.end, n.end); if (!e.notes.some(m => m.p === n.p)) e.notes.push(n); }
    else ev.push({ t: n.t, last: n.t, end: n.end, notes: [n] });
  }
  return ev;
}
// What was heard at each pitch from LOW to HIGH just after a strum, compared with the loudest pitch.
function strumFeatures({ frames, onsets }, audio, first, next, last = first) {
  const t = Math.max(first, last - 0.06); // listen once the last string has sounded
  const idx = s => { const w = Math.floor(s * RATE / STEP); return Math.min(frames.length - 1, Math.max(0, w * FRAMES_PER_WIN + Math.round((s * RATE - w * STEP) / HOP))); };
  const a = idx(t + 0.03), b = Math.max(a + 3, idx(Math.min(next - 0.02, t + 0.45))), b0 = idx(first - 0.09), b1 = idx(first - 0.03), o0 = idx(first - 0.03), o1 = idx(t + 0.13);
  const stat = (m, i, j, p) => { let mx = 0, s = 0, n = 0; for (let k = i; k <= j && k < m.length; k++) { const v = m[k][p - 21] ?? 0; mx = Math.max(mx, v); s += v; n++; } return [mx, s / Math.max(1, n)]; };
  // strength of single frequencies in the sound itself, 0.2 s from just after the strum
  const n0 = Math.max(0, (t + 0.04) * RATE | 0), len = Math.min(audio.length - n0, Math.max(1500, Math.min(4400, (next - t - 0.05) * RATE)) | 0), seg = new Float32Array(Math.max(len, 1));
  for (let i = 0; i < len; i++) seg[i] = audio[n0 + i] * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / len));
  const tone = p => { const c = 2 * Math.cos(2 * Math.PI * 440 * 2 ** ((p - 69) / 12) / RATE); let x = 0, y = 0; for (let i = 0; i < len; i++) { const z = seg[i] + c * x - y; y = x; x = z; } return Math.log10(1e-6 + Math.max(0, x * x + y * y - c * x * y) / (len * len)); };
  const T0 = LOW - 1, tones = []; let loud = -9; for (let p = T0; p <= HIGH + 24; p++) { tones.push(tone(p)); loud = Math.max(loud, tones[tones.length - 1]); }
  const E = p => p < T0 || p > HIGH + 24 ? -4 : Math.max(-4, tones[p - T0] - loud);
  const F = {}; let top = 0.1; for (let p = LOW - 24; p <= HIGH + 24; p++) { F[p] = p < 21 || p > 108 ? [0, 0] : stat(frames, a, b, p); if (p >= LOW && p <= HIGH) top = Math.max(top, F[p][0]); }
  const out = []; for (let p = LOW; p <= HIGH; p++) {
    const o = stat(onsets, o0, o1, p)[0], near = Math.max(F[p - 1][0], F[p + 1][0]);
    out.push([F[p][0], F[p][1], F[p][0] / top, o, Math.sqrt(o), Math.sqrt(F[p][1]), stat(frames, b0, b1, p)[1], F[p - 12][1], F[p - 19][1], F[p - 24][1], F[p + 12][1], near, E(p), E(p + 12), E(p + 19), Math.max(E(p - 1), E(p + 1)), E(p) - E(p - 12), (p - 60) / 12, Math.abs(p - 58) / 12, F[p][1] * o]);
  }
  return out;
}

// A small trained network turns those features into "was this pitch played?" (above 0 means yes).
const NET = {"w":[[2.133,-2.405,0.232,0.021,-0.471,-3.463,-0.042,-2.671,1.074,-2.884,1.776,-0.037,-0.471,0.016,0.296,0.052,-0.197,-0.755,-0.715,-1.62],[0.648,-1.578,-0.659,0.195,-0.369,-2.408,-0.573,3.78,-3.743,-4.63,2.651,-0.681,-0.409,-0.106,0.371,0.012,-0.103,-0.475,0.423,-0.536],[-0.989,-0.946,-2.444,-0.257,-0.879,-1.356,-2.933,2.685,1.217,0.29,-2.547,1.169,0.301,0.015,-0.235,0.198,0.336,0.078,0.758,-0.612],[-0.429,-1.873,-2.287,-0.001,-0.117,-1.912,-4.722,0.499,-0.009,0.658,-0.502,0.692,0.441,0.05,-0.194,0.261,0.627,0.089,0.424,-1.515],[-1.155,-0.374,0.052,0.704,0.92,-0.144,-1.763,0.844,-1.952,-0.732,2.356,1.843,-0.077,0.491,0.298,0.188,-0.017,-0.127,-1.093,0.121],[-0.908,1.467,0.137,-0.06,0.486,2.381,0.784,4.77,-1.12,-1.697,-0.682,1.119,0.655,-0.053,-0.454,-0.108,0.315,0.49,0.06,0.659],[-1.246,0.426,0.471,-0.204,0.338,0.318,2.581,-2.876,-0.948,2.032,2.391,0.213,-0.48,0.378,0.132,0.02,-0.465,0.064,-0.547,-0.283],[1.17,-3.198,-0.919,0.56,0.149,-3.954,0.88,3.548,2.916,1.976,3.094,-0.646,0.17,0.023,-0.089,-0.125,-0.456,-0.134,-0.071,-1.801],[-1.199,2.091,1.334,-1.13,-0.384,2.376,-0.024,0.477,0.578,0.275,-1.674,-0.668,-0.253,-0.06,0.229,-0.57,-0.389,-0.276,-0.496,-0.258],[1.504,-1.978,-0.183,0.262,-0.378,-2.999,1.095,-4.422,3.705,2.15,1.915,0.443,-0.394,-0.117,-0.087,0.228,-0.133,-0.12,0.198,-0.577],[1.806,-0.593,-0.681,-0.88,-1.652,-0.168,2.506,-0.049,0.641,1.298,-3.32,2.756,0.419,-0.36,0.197,0.264,0.214,0.307,1.37,-0.677],[1.589,1.409,1.232,-0.63,-0.561,0.494,-0.506,2.67,1.654,2.126,-0.667,1.677,-0.332,0.195,-0.433,0.521,-0.662,0.008,-0.271,1.324],[-1.605,0.956,0.348,-1.271,-0.733,2.127,-0.969,-3.286,2.04,-1.399,-0.095,0.354,-0.168,0.441,0.227,0.249,0.398,0.105,-0.036,-1.035],[-1.119,3.623,0.753,-0.494,-0.155,4.259,-0.141,-2.917,-1.123,-2.031,-2.884,0.899,-0.265,-0.187,0.06,0.017,0.349,0.146,0.047,2.416],[0.961,-0.996,-0.173,0.295,0.261,-0.645,-4.636,-2.131,-1.662,1.536,1.437,0.513,0.218,-0.298,-0.353,0.247,0.254,0.206,-0.04,-1.167],[1.176,1.523,1.285,1.281,1.697,2.529,0.179,0.54,-1.472,1.32,-0.435,-1.157,0.308,0.173,0.165,-0.038,0.404,0.049,-0.178,0.955]],"b":[2.13,1.527,1.914,4.079,2.724,-1.928,1.16,0.881,-1.696,0.035,0.005,-3.063,1.835,-2.376,1.979,-1.677],"v":[-1.367,-1.021,-0.875,-0.896,0.941,1.109,0.723,-1.041,0.741,-0.936,-1.213,1.027,0.813,0.95,-0.661,0.81],"c":-3.298};
const played = x => NET.c + NET.w.reduce((s, w, k) => s + NET.v[k] * Math.tanh(w.reduce((a, v, i) => a + v * x[i], NET.b[k])), 0);

// Common ways to hold a chord, low string to high: open shapes, then shapes that slide up the neck.
const OPEN = '320003 320033 3x0003 x32010 x32033 x32030 x32000 032010 xx0232 xx0231 xx0212 xx0233 xx0230 xx0222 200232 022000 022030 020000 020030 022100 020100 022200 x02220 x02210 x02020 x02010 x02120 x02200 x02230 x21202 xx3211 xx3210 320001 x32310 3x0033 022130'.split(' ');
const MOVE = '133211 133111 131211 131111 132211 133311 x13331 x13321 x13131 x13121 x13231 x13341 x13311 x2123x x21222 xx1232 xx1231 xx1212 xx1223 xx1222 x4321x 133xxx x133xx xx133x xx1244 13xxxx x13xxx 1x221x 1x111x 1x121x xxx433 xxx321 xxx331 xxx212 xxx221 xxx111 xx332x xx211x xx212x xx210x'.split(' ');
const VOICINGS = (() => {
  const seen = new Map(), add = (f, cost) => { const ps = f.map((x, i) => x === 'x' ? null : TUNING[5 - i] + x).filter(x => x !== null); if (ps.length < 2 || Math.max(...ps) > HIGH) return; const k = ps.join(); if (!(seen.get(k)?.cost <= cost)) seen.set(k, { ps, cost }); };
  const parts = (f, cost) => { add(f, cost); const on = f.map((x, i) => x === 'x' ? -1 : i).filter(i => i >= 0);
    for (let a = 0; a < on.length; a++) for (let b = a + 2; b < on.length; b++) if (b - a + 1 < on.length) add(f.map((x, i) => i < on[a] || i > on[b] ? 'x' : x), cost + 0.7); };
  const read = t => [...t].map(c => c === 'x' ? c : +c);
  OPEN.forEach(t => parts(read(t), 0)); MOVE.forEach(t => { for (let up = 0; up < 12; up++) parts(read(t).map(x => x === 'x' ? x : x + up), 0.3); });
  return [...seen.values()];
})();
// The notes of one strum: the pitches heard, or a known shape when it explains them about as well.
function readStrum(x, bias) {
  const s = x.map(f => Math.max(-6, Math.min(6, played(f) + bias))), S = p => s[p - LOW], raw = []; let base = 0;
  s.forEach((v, i) => { if (v > 0) { raw.push(i + LOW); base += v; } });
  if (raw.length < 3) return raw;
  let best = raw, top = base - (shapes({ pitches: raw }).length ? 0 : 4);
  for (const v of VOICINGS) { let c = PRIOR - v.cost; for (const p of v.ps) c += S(p); if (c > top) { top = c; best = v.ps; } }
  return best;
}
const PRIOR = 2.5, REPEAT = 3, SLOW = 0.22;
const jump = (audio, t) => { const lv = (from, d) => { let s = 1e-7; const a = Math.max(1, from * RATE | 0), z = Math.min(audio.length, (from + d) * RATE | 0); for (let i = a; i < z; i++) s += (audio[i] - audio[i - 1]) ** 2; return 10 * Math.log10(s / Math.max(1, z - a) + 1e-9); }; return lv(t, 0.03) - lv(t - 0.035, 0.03); };
function chordEvents(raw, audio, { sensitivity = 0.4 } = {}) {
  const found = strums(findNotes(raw, { sensitivity, single: false, audio }).filter(n => n.end - n.t > 0.06));
  const level = (from, to) => { let x = 1e-9, n = 1; for (let i = Math.max(0, from * RATE | 0); i < to * RATE && i < audio.length; i++, n++) x += audio[i] ** 2; return 10 * Math.log10(x / n); };
  // a faint pitch the note finder imagined just before a real strum
  const faint = e => e.notes.length === 1 && !e.notes[0].legato && e.notes[0].a < 0.45 && attackAt(audio, e.t) < 5 && level(e.t + 0.01, e.t + 0.06) - level(e.t - 0.06, e.t - 0.01) < 1;
  // Soft repeat strums of a ringing chord: a jump in the treble that the note finder let pass.
  const extra = [];
  found.forEach((e, i) => {
    const ghost = faint(e);
    if (!ghost && e.notes.length < 2 && !(found[i - 1]?.notes.length > 1 && e.t - found[i - 1].t < SLOW)) return;
    const stop = Math.min(found[i + 1]?.t ?? e.end, e.t + 4) - 0.1; let best = null;
    for (let t = e.last + (ghost ? 0.06 : 0.14); t <= stop; t += 0.01) {
      const j = jump(audio, t);
      if (j > REPEAT && j >= jump(audio, t - 0.01) && j > jump(audio, t + 0.01)) { if (best && t - best.t < 0.1) { if (j > best.j) best.t = t, best.j = j; } else { best = { t, last: t, j, end: ghost ? t + 0.4 : Math.max(t + 0.1, e.end), notes: [], extra: true, sure: ghost && j > 20 }; extra.push(best); } }
    }
  });
  // One unhurried strum can take a fifth of a second, and arrive here in pieces: the first strings, then the
  // rest with a softer attack. A piece with a sharp attack of its own is a new strum.
  const ev = [];
  // a click of the pick on a damped string dies at once; a strum rings on
  const rings = e => level(e.t + 0.07, e.t + 0.12) > level(e.t, e.t + 0.05) - 15;
  for (const e of [...found.filter(e => !(faint(e) && extra.some(x => x.t > e.t && x.t - e.t < 0.2))), ...extra.filter(rings)].sort((x, y) => x.t - y.t)) {
    e.hit = attackAt(audio, e.t);
    const q = ev[ev.length - 1], gap = q ? e.t - q.t : 9, size = q ? new Set(found.filter(x => x.t >= q.t && x.t < q.t + SLOW).flatMap(x => x.notes.map(n => n.p))).size : 0;
    const apart = q && e.hit < 2 && gap < 0.1 && e.notes.every(n => q.notes.every(m => Math.abs(m.p - n.p) > 4)); // too far apart for a hammer-on
    const same = apart || q && (size > 2 || q.extra) && (gap < 0.1 || (gap < 0.3 && e.t - q.last < 0.08 && e.hit < 2.5) || (gap < SLOW && !e.extra && e.t - q.last < 0.19 && (e.notes.every(n => n.legato) || e.hit < Math.min(6, q.hit) || ((q.extra || gap < 0.13) && e.hit < q.hit) || (q.notes.length === 1 && q.hit < 4))));
    if (!same) { ev.push(e); continue; }
    q.end = Math.max(q.end, e.end); q.last = Math.max(q.last, e.last); q.hit = Math.max(q.hit, e.hit); q.extra = q.extra && e.extra;
    q.notes = [...q.notes, ...e.notes.filter(n => !q.notes.some(m => m.p === n.p))];
  }
  // Lifting the fingers makes a click and a blip of sound, but the guitar gets no louder.
  const lift = (e, i) => i && ev[i + 1] && !(e.notes.length === 1 && !ev[i - 1].notes.some(n => n.p === e.notes[0].p)) && Math.min(e.end, ev[i + 1].t) - e.t < 0.16 && level(e.t + 0.06, e.t + 0.14) - level(e.t - 0.12, e.t - 0.04) < 1.5;
  const out = [];
  ev.filter((e, i) => !lift(e, i)).forEach((e, i, ev) => {
    const next = ev[i + 1]?.t ?? e.end + 1, one = e.notes.length === 1 && e.notes[0].legato, q = out[out.length - 1];
    if (one && q && q.notes.length > 2 && (e.end - e.t < 0.35 || q.notes.some(n => n.p === e.notes[0].p))) { q.end = Math.max(q.end, Math.min(next, e.end)); return; } // a string of the ringing chord
    const x = one ? null : strumFeatures(raw, audio, e.t, next, e.last), end = Math.min(next, e.end); let ps = one ? [] : readStrum(x, 3 * (sensitivity - 0.4));
    // one picked note: what starts just after it is the next note, not part of a chord
    if (e.notes.length === 1 && next - e.t < 0.35) { const then = ev[i + 1].notes.map(n => n.p), own = ps.filter(p => p === e.notes[0].p || !then.includes(p)); if (own.length) ps = own; }
    if (e.extra && ps.length < (e.sure ? 1 : 3)) return;
    if (ps.length) out.push({ ...e, end, ring: e.end, x, notes: ps.map(p => ({ t: e.t, end, p, a: 1, legato: false })) });
    else out.push({ ...e, end });
  });
  // The same grip tends to come back. Where one differs from a chord heard at least twice elsewhere only by faint
  // missing strings, take it as that chord; most readily when it is the chord just played.
  const key = e => e.notes.map(n => n.p).sort((a, b) => a - b).join(), grips = new Map(); for (const e of out) if (e.notes.length > 2) grips.set(key(e), (grips.get(key(e)) ?? 0) + 1);
  let last = null;
  for (const e of out) {
    const have = e.notes.map(n => n.p); let best = null, top = 0;
    if (e.x && have.length < 6 && !e.notes[0].legato) for (const [k, count] of grips) {
      const ps = k.split(',').map(Number); if (count < 2 || ps.length <= have.length || !have.every(p => ps.includes(p))) continue;
      const again = last && last.k === k && e.t - last.t < 3, s = ps.filter(p => !have.includes(p)).reduce((a, p) => a + Math.min(0, played(e.x[p - LOW])), 0) + (have.length < 2 ? (again && e.hit > 20 ? 5 : 1) : again ? 5 : PRIOR);
      if (s > top) { top = s; best = ps; }
    }
    if (best) e.notes = best.map(p => ({ ...e.notes[0], p }));
    if (e.notes.length > 2) last = { k: key(e), t: e.t };
  }
  // one or two strings just ahead of the chord they belong to are the start of the strum
  for (let i = out.length - 2; i >= 0; i--) { const e = out[i], n = out[i + 1]; if (e.notes.length < 3 && n.notes.length > 2 && n.t - e.t < 0.3 && e.notes.every(a => n.notes.some(b => b.p === a.p))) { n.t = e.t; n.hit = Math.max(e.hit, n.hit); out.splice(i, 1); } }
  return out.map(({ x, ...e }) => ({ ...e, legato: e.notes.every(n => n.legato) }));
}

// The page shows the idea, not the performance: quick slides and hammer-ons into a note, and quick shakes on it, are
// left out, and only the note itself is written.
function ornaments(ev, audio) {
  const out = [], lone = e => e && e.notes.length === 1, p = e => e.notes[0].p, soft = e => e.legato || attackAt(audio, e.t) < 2, near = (a, b) => p(a) !== p(b) && Math.abs(p(a) - p(b)) <= 2;
  for (let i = 0; i < ev.length; i++) {
    const e = ev[i], n = ev[i + 1], m = ev[i + 2];
    if (lone(e) && lone(n) && near(e, n) && n.t - e.t < 0.115 && soft(n)) {
      if (lone(m) && p(m) === p(e) && m.t - n.t < 0.115) { out.push({ ...e, end: m.end }); i += 2; continue; }   // there and back
      if ((e.ring ?? e.end) > (n.ring ?? n.end) + 0.2) { out.push({ ...e, end: Math.min(e.ring ?? e.end, m?.t ?? Infinity) }); i++; continue; }
      out.push({ ...n, t: e.t, legato: false, notes: [{ ...n.notes[0], legato: false }] }); i++; continue;
    }
    out.push({ ...e });
  }
  return out;
}

// How awkward the written rhythm would be, per note. A note off the beat that hangs over an empty next
// beat counts against it: many of those mean the wrong tempo or feel.
function clumsy(ev, beats, feel) {
  const q = quantise(ev, beats, feel), on = new Set(q.notes.map(n => n.tick)); let odd = 0;
  for (const n of q.notes) if (n.tick % TPQ && !on.has((Math.floor(n.tick / TPQ) + 1) * TPQ)) odd += n.tick % TPQ === 6 && feel === 'straight' ? 0.2 : 1;
  return (q.cost + 5 * odd + (feel === 'swing' ? 1 : 0)) / ev.length;
}
const guessFeel = (ev, beats) => clumsy(ev, beats, 'swing') < clumsy(ev, beats, 'straight') ? 'swing' : 'straight';
// Chords if a fair share of the notes were struck together with another; otherwise a single line.
// The chord reader also catches a tune with a chord under it here and there.
const guessMode = (ev, read = []) => read.filter(e => e.notes.length > 2).length >= Math.max(2, 0.12 * read.length) ? 'poly' : ev.filter(e => e.notes.length > 1).length >= Math.max(2, 0.2 * ev.length) ? 'poly' : 'single';

// Tempo for recordings made without the click. First, which beat length best explains the gaps between
// notes; then write the rhythm out at that tempo and at related ones, and keep the simplest reading.
function guessTempo(ev) {
  if (ev.length < 4) return 100;
  const near = (x, w) => Math.exp(-((x / w) ** 2)), usual = bpm => Math.log2(bpm / 92) / 0.75, S = {};
  for (let bpm = 48; bpm <= 200; bpm++) {
    const beat = 60 / bpm; let s = 0;
    for (let i = 0; i < ev.length; i++) for (let j = i + 1; j < ev.length && ev[j].t - ev[i].t < 4.2 * beat; j++) {
      const x = (ev[j].t - ev[i].t) / beat, off = k => x - Math.round(x * k) / k;
      if (Math.round(x)) s += near(off(1), 0.07);
      s += 0.35 * Math.max(near(off(2), 0.07), near(off(3), 0.05));
    }
    S[bpm] = s * Math.exp(-0.5 * usual(bpm) ** 2);
  }
  const peak = (lo, hi) => { let best = 0, top = -1; for (let b = Math.max(48, Math.round(lo)); b <= Math.min(200, hi); b++) if (S[b] > top) { top = S[b]; best = b; } return best; };
  // Chords mostly change once a bar, so the time between changes hints at the bar length.
  let turn = 0;
  if (ev.filter(e => e.notes.length > 2).length > 0.6 * ev.length) {
    const c = nameChords(ev.map(e => ({ pitches: e.notes.map(n => n.p).sort((a, b) => a - b) }))), at = ev.filter((e, i) => !i || c[i].root !== c[i - 1].root || c[i].kind !== c[i - 1].kind).map(e => e.t);
    const gaps = at.slice(1).map((t, i) => t - at[i]).sort((a, b) => a - b); if (gaps.length > 2) turn = gaps[gaps.length >> 1];
  }
  const bars = bpm => { if (!turn) return 0; const k = Math.log2(turn * bpm / 240); return Math.abs(k - Math.round(k)) > 0.12 ? 0.9 : 0.8 * Math.min(1, Math.abs(Math.round(k))); };
  const first = peak(48, 200), tries = new Set([1, 1 / 2, 2, 2 / 3, 3 / 2, 3 / 4, 4 / 3, 1 / 3, 3].map(k => peak(first * k * 0.95, first * k * 1.05)).filter(Boolean));
  let best = first, low = Infinity; const some = ev.slice(0, 80);
  for (const bpm of tries) {
    const beats = trackBeats(some, bpm);
    const c = Math.min(clumsy(some, beats, 'straight'), clumsy(some, beats, 'swing')) + 0.4 * usual(bpm) ** 2 + bars(bpm);
    if (c < low) { low = c; best = bpm; }
  }
  return best;
}

// Beat times that follow small speed changes (dynamic programming, after Ellis 2007).
function trackBeats(ev, bpm) {
  const dt = 0.01, last = Math.max(...ev.map(e => e.end)), N = Math.ceil((last + 1) / dt), env = new Float32Array(N);
  for (const e of ev) for (let k = -4; k <= 4; k++) {
    const i = Math.round(e.t / dt) + k; if (i >= 0 && i < N) env[i] += Math.exp(-((k / 2) ** 2)) * (e.legato ? 0.5 : 1);
  }
  const P = 60 / bpm / dt, C = new Float32Array(N), B = new Int32Array(N).fill(-1);
  for (let i = 0; i < N; i++) {
    let m = 0;
    for (let j = Math.max(0, Math.round(i - 1.4 * P)); j <= i - 0.7 * P; j++) {
      const v = C[j] - 60 * Math.log((i - j) / P) ** 2; if (v > m) { m = v; B[i] = j; }
    }
    C[i] = env[i] + m;
  }
  let i = N - 1; for (let k = N - 1; k > N - 1.5 * P && k >= 0; k--) if (C[k] > C[i]) i = k;
  const beats = []; for (; i >= 0; i = B[i]) beats.unshift(i * dt);
  const b = 60 / bpm; while (beats[0] > ev[0].t + 0.1 * b) beats.unshift(beats[0] - b);
  return beats;
}

// Phrases often start with a few quick pickup notes that lead to a longer one on beat 1. If that keeps happening on the
// same beat, put the bar lines there.
function downbeat(ev, beats, per) {
  const hits = Array(per).fill(0); let b = 0;
  ev.forEach((e, i) => {
    while (b < beats.length - 2 && beats[b + 1] <= e.t) b++; const L = beats[b + 1] - beats[b], x = (e.t - beats[b]) / L, near = Math.round(x);
    if (!i || !ev[i + 1] || ev[i - 1].notes.length > 2 || Math.abs(x - near) > 0.15 || e.t - ev[i - 1].t > 0.6 * L || ev[i + 1].t - e.t < 0.85 * L) return; hits[(b + near) % per]++;
  });
  const all = hits.reduce((x, y) => x + y, 0), k = hits.indexOf(Math.max(...hits)); if (!k || hits[k] < 3 || hits[k] < 0.7 * all) return beats;
  const out = [...beats]; for (let i = k; i < per; i++) out.unshift(out[0] - (beats[1] - beats[0])); return out;
}

// Even notes fit equally well half a beat out. Prefer the simpler reading, and a first note on the beat.
function settleBeats(ev, beats, beatsPerBar = 4) {
  const moved = x => { const bs = beats.map((b, i) => b + x * (i < beats.length - 1 ? beats[i + 1] - b : b - beats[i - 1])); bs.unshift(bs[0] - (beats[1] - beats[0])); return bs; };
  const rate = bs => { const q = quantise(ev, bs, 'straight'), z = quantise(ev, bs, 'swing'), late = Math.min(...[q, z].map(x => x.notes[0]?.tick % TPQ ? 1 : 0));
    return Math.min(clumsy(ev, bs, 'straight'), clumsy(ev, bs, 'swing')) + 0.35 * late; };
  let out = beats;
  if (beats.length > 2) { let top = rate(beats) - 0.05; for (const x of [1 / 2, 1 / 3, 2 / 3]) { const bs = moved(x), c = rate(bs); if (c < top) { top = c; out = bs; } } }
  while (out.length > 2 && ev[0].t > out[1] - 0.2 * (out[1] - out[0])) out.shift(); // bar 1 starts with the playing
  return downbeat(ev, out, beatsPerBar);
}

function clickBeats(bpm, start, until) {
  const out = []; for (let t = start; t < until + 60 / bpm; t += 60 / bpm) out.push(t); return out;
}
// Playing sits slightly before or after the click (sound delay in the computer, or feel). Find that shift.
// The click is often heard by the microphone too. Find it, so the beat is known exactly however long the phone takes to
// play and record sound. Returns when bar 1 starts, or null if the click can't be heard.
const CLICK = [4200, 3100]; // first beat of the bar, other beats
function findClick(audio, bpm, start, per) {
  const hop = 0.005, n = Math.floor(audio.length / RATE / hop) - 6, env = CLICK.map(f => {
    const c = 2 * Math.cos(2 * Math.PI * f / RATE), out = new Float32Array(Math.max(0, n));
    for (let k = 0; k < n; k++) { let x = 0, y = 0; const at = k * hop * RATE | 0; for (let i = 0; i < 330; i++) { const z = audio[at + i] * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / 330)) + c * x - y; y = x; x = z; } out[k] = 0.5 * Math.log(1e-9 + Math.max(0, x * x + y * y - c * x * y)); }
    return out;
  });
  const beat = 60 / bpm, all = []; let best = null, top = -Infinity;
  for (let d = -0.1; d <= 0.7; d += hop) {
    let s = 0, m = 0; for (let k = -per; ; k++) { const i = Math.round((start + d + k * beat) / hop), e = env[((k % per) + per) % per ? 1 : 0]; if (i >= n - 4) break; if (i < 12) continue; s += Math.min(4, Math.max(e[i], e[i + 1], e[i + 2]) - Math.max(e[i - 6], e[i - 8], e[i - 10])); m++; }
    if (!m) return null; s /= m; all.push(s); if (s > top) { top = s; best = start + d; }
  }
  const usual = all.sort((a, b) => a - b)[all.length >> 1]; return top > 0.8 && top > usual + 0.8 ? best : null;
}
// A click over a ringing chord can pass for a new strum. At each click, keep a strum only if the guitar itself gets
// louder; otherwise the chord before it goes on.
function ignoreClicks(ev, audio, bpm, start) {
  const low = Float32Array.from(audio), k = 1 - Math.exp(-2 * Math.PI * 1200 / RATE); for (let n = 0; n < 4; n++) { let y = 0; for (let i = 0; i < low.length; i++) low[i] = y += k * (low[i] - y); }
  const level = (from, to) => { let x = 1e-9, n = 1; for (let i = Math.max(0, from * RATE | 0); i < to * RATE && i < low.length; i++, n++) x += low[i] ** 2; return 10 * Math.log10(x / n); };
  const beat = 60 / bpm, loud = ev.map(e => level(e.t + 0.05, e.t + 0.12)).sort((a, b) => a - b)[ev.length >> 1], out = [];
  for (const e of ev) {
    const x = (e.t - start) / beat, q = out[out.length - 1], now = level(e.t + 0.06, e.t + 0.12);
    if (Math.abs(x - Math.round(x)) * beat < 0.06) {
      if (now < loud - 25) continue;
      if (q && e.t - q.end < 0.1 && now - level(e.t - 0.08, e.t - 0.03) < 1 && e.notes.every(n => q.notes.some(m => m.p === n.p))) { q.end = Math.max(q.end, e.end); if (q.ring) q.ring = Math.max(q.ring, e.ring ?? e.end); continue; }
    }
    out.push({ ...e });
  }
  return out;
}
// The click was only in headphones: sound still arrives a little late, by an unknown amount. Take the delay that gives
// the simplest rhythm, and the shortest of equals.
function guessDelay(ev, beats) {
  let best = beats, low = Infinity;
  for (const d of [0, 0.1, 0.2, 0.3, 0.4]) { const bs = fitOffset(ev, beats.map(b => b + d)), c = Math.min(clumsy(ev, bs, 'straight'), clumsy(ev, bs, 'swing')) + d; if (c < low - 0.02) { low = c; best = bs; } }
  return best;
}

function fitOffset(ev, beats) {
  const b = beats[1] - beats[0]; let best = 0, top = -Infinity;
  for (let o = -0.12; o <= 0.121; o += 0.005) {
    let s = -Math.abs(o) * 0.5 * ev.length;
    for (const e of ev) { const x = (e.t - beats[0] - o) / b, d = k => Math.abs(x * k - Math.round(x * k)) / k * b;
      s += Math.exp(-((d(1) / 0.03) ** 2)) + 0.5 * Math.exp(-((d(2) / 0.03) ** 2)) + 0.3 * Math.exp(-((d(3) / 0.03) ** 2)); }
    if (s > top) { top = s; best = o; }
  }
  return beats.map(x => x + best);
}

// Rhythms allowed inside one beat: played position (of 12), written position, cost of choosing it.
const GRIDS = {
  straight: [{ at: [0, 6], cost: 0 }, { at: [0, 3, 6, 9], cost: 1 }, { at: [0, 4, 8], cost: 2.5, tri: true }],
  swing: [{ at: [0, 8], write: [0, 6], cost: 0 }, { at: [0, 4, 8], cost: 0.6, tri: true }, { at: [0, 3, 6, 9], cost: 3 }],
};
const SKIP = 45;
// Put every event on the beat grid: the cheapest overall fit, one event per slot, in order.
function quantise(ev, beats, feel, fussy = [0, 0]) { // fussy: extra cost of triplets and of 16ths
  const n = beats.length, len = i => (beats[Math.min(i + 1, n - 1)] - beats[Math.min(i, n - 2)]) || 0.6;
  const E = ev.length, INF = 1e9; let cur = new Map([[0, { c: 0, back: null }]]);
  for (let b = 0; b < n; b++) {
    const L = len(b), sig = Math.max(0.035, 0.06 * L), next = new Map();
    const put = (i, c, back) => { const o = next.get(i); if (!o || c < o.c) next.set(i, { c, back }); };
    for (const [i, st] of cur) {
      put(i, st.c, { prev: st, b, slots: [] });
      GRIDS[feel].forEach((g, gi) => {
        // best cost of placing events i.. on slots, in order
        let row = [{ k: 0, c: st.c + g.cost + (g.tri ? fussy[0] : g.at.length > 3 ? fussy[1] : 0), slots: [] }];
        g.at.forEach((x, si) => {
          const grown = [];
          for (const r of row) {
            if (i + r.k >= E) continue;
            const d = (ev[i + r.k].t - beats[b] - x / 12 * L) / sig;
            if (Math.abs(d) < 7) grown.push({ k: r.k + 1, c: r.c + d * d, slots: [...r.slots, si] });
          }
          const all = [...row, ...grown], best = {};
          for (const r of all) if (!best[r.k] || r.c < best[r.k].c) best[r.k] = r;
          row = Object.values(best);
        });
        for (const r of row) if (r.k) put(i + r.k, r.c, { prev: st, b, gi, slots: r.slots, from: i });
      });
    }
    // an event with no free slot nearby may be left out, at a price; one whose beat has gone by must be
    for (let i = Math.min(...next.keys()); i < E && ev[i].t < beats[b] + L; i++) if (next.has(i)) put(i + 1, next.get(i).c + SKIP, { prev: next.get(i), skip: i });
    let late = 0; while (late < E && ev[late].t < beats[b] + 0.5 * L) late++;
    const due = ([i, st]) => st.c + SKIP * Math.max(0, late - i);
    cur = new Map([...next].filter(([i]) => i >= late - 12).sort((x, z) => due(x) - due(z)).slice(0, 24));
  }
  let end = null; for (const [i, st] of cur) { const c = st.c + (E - i) * SKIP; if (!end || c < end.c) end = { c, st }; }
  const out = [], tri = new Set();
  for (let s = end?.st; s?.back; s = s.back.prev) {
    const k = s.back; if (k.skip !== undefined || !k.slots.length) continue;
    const g = GRIDS[feel][k.gi], w = g.write || g.at;
    // a "triplet" beat with nothing on its middle slot is only a swung or late pair
    if (g.tri) tri.add(k.b);
    k.slots.forEach((si, q) => { const e = ev[k.from + q]; out.push({ tick: k.b * TPQ + w[si], ev: e }); });
  }
  out.sort((a, b) => a.tick - b.tick);
  const toTick = t => { let b = 0; while (b < n - 1 && beats[b + 1] <= t) b++; return (b + (t - beats[b]) / len(b)) * TPQ; };
  return {
    cost: end?.c ?? Infinity, tri: [...tri], notes: out.map((q, i) => {
      const nx = out[i + 1]?.tick ?? Infinity, unit = t => tri.has(Math.floor(t / TPQ)) ? 4 : 3;
      const raw = toTick(q.ev.end), u = unit(raw) === 4 ? 4 : 6;
      const e0 = Math.round(raw / u) * u; let e = Math.max(e0, q.tick + unit(q.tick));
      if (nx - e <= (q.ev.notes.length > 2 ? TPQ : 6) || e > nx) e = Math.min(nx, Math.max(e, nx));       // small gaps are not worth a rest
      if (nx === Infinity) e = Math.ceil(e / TPQ) * TPQ;
      if (q.tick % TPQ === 0 && e - q.tick < TPQ && nx - q.tick >= TPQ) e = q.tick + TPQ;   // a clipped note on the beat is still one beat long
      const prev = out[i - 1];
      return { tick: q.tick, dur: e - q.tick, pitches: q.ev.notes.map(n => n.p).sort((a, b) => a - b),
        slur: !!(q.ev.legato && prev && q.ev.t - prev.ev.end < 0.1), t: q.ev.t, at: toTick(q.ev.t) };
    }),
  };
}

// How much new sound starts within 0.08 s of time t, over all pitches at once: hears a soft strum inside a ringing chord.
const freshSound = (() => {
  const N = 1024, bins = []; for (let k = 4; k < 230; k += 2) bins.push(k);
  let cos, win;
  const spectrum = (audio, t) => {
    if (!cos) { cos = Float32Array.from({ length: N }, (_, i) => Math.cos(2 * Math.PI * i / N)); win = cos.map(v => 0.5 - 0.5 * v); }
    const s = t * RATE | 0; return bins.map(k => { let x = 0, y = 0; for (let i = 0; i < N; i++) { const v = win[i] * (audio[s + i] ?? 0), j = k * i; x += v * cos[j & 1023]; y += v * cos[(j + 256) & 1023]; } return Math.log(1e-3 + Math.hypot(x, y)); });
  };
  return (audio, t) => { let top = 0, at = t; for (let d = -0.08; d <= 0.081; d += 0.016) { const a = spectrum(audio, t + d - 0.03), b = spectrum(audio, t + d + 0.02); let f = 0; for (let i = 0; i < a.length; i++) f += Math.max(0, b[i] - a[i]); if (f > top) { top = f; at = t + d; } } return { top, at }; };
})();
// A piece mostly divides its beats one way. Where triplets or 16ths clearly lead, read the odd doubtful beat the same way.
function quantiseSimply(ev, beats, feel) {
  const q = quantise(ev, beats, feel), six = new Set(q.notes.filter(n => n.tick % TPQ === 3 || n.tick % TPQ === 9).map(n => Math.floor(n.tick / TPQ))).size, tri = q.tri.length;
  return tri >= 3 && tri >= 3 * six ? quantise(ev, beats, feel, [0, 7]) : six >= 3 && six >= 3 * tri ? quantise(ev, beats, feel, [7, 0]) : q;
}
// Strummed chords: people repeat a strumming pattern. Where most bars like this one agree, use that to settle doubtful
// strums: one written a 16th out, one strum heard as two, or a faint sound between strums (a string catching, a
// change of hand). Strums that are clear in the recording stay, on the pattern or off it. A soft strum is added only where the pattern
// expects one and the recording has new sound at that moment.
function steadyStrums(q, audio, beatsPerBar = 4, beats = null) {
  const bar = beatsPerBar * TPQ, tri = new Set(q.tri), power = (t, d) => { let x = 1e-9, n = 1; for (let i = Math.max(0, t * RATE | 0); i < (t + d) * RATE && i < audio.length; i++, n++) x += audio[i] ** 2; return 10 * Math.log10(x / n); };
  let ns = q.notes.map(n => ({ ...n, loud: power(n.t + 0.05, 0.08), rise: power(n.t + 0.05, 0.08) - power(n.t - 0.1, 0.08), fix: tri.has(Math.floor(n.tick / TPQ)) }));
  const names = nameChords(ns, beatsPerBar);
  ns = ns.filter((n, i) => !(i && n.slur && n.pitches.length === 1 && KINDS[names[i].kind][2].some(x => mod12(x + names[i].root) === mod12(n.pitches[0])))); // one string still ringing
  const bars = Math.ceil((ns.at(-1).tick + 1) / bar), hits = Array.from({ length: bars }, () => new Set()); ns.forEach(n => hits[Math.floor(n.tick / bar)].add(n.tick % bar));
  // for each bar: how many of the similar bars nearby have a strum at each place
  const share = hits.map((h, b) => {
    const like = hits.filter((g, c) => { if (c === b || Math.abs(c - b) > 6) return false; let both = 0; for (const x of h) if (g.has(x)) both++; return both >= 2 && both >= 0.5 * Math.max(g.size, 1) && both >= 0.5 * h.size; });
    return like.length < 3 ? null : at => like.filter(g => g.has(at)).length / like.length;
  });
  const usual = n => share[Math.floor(n.tick / bar)]?.(n.tick % bar), taken = new Set(ns.map(n => n.tick));
  for (const n of ns) { // written next to a place the pattern uses, and played nearly as close to it
    const f = share[Math.floor(n.tick / bar)], here = f?.(n.tick % bar); if (!f || n.fix || here >= 0.3) continue;
    for (const d of [-3, 3]) { const to = n.tick + d; if (to >= 0 && Math.floor(to / bar) === Math.floor(n.tick / bar) && !taken.has(to) && f(to % bar) >= 0.5 && Math.abs(n.at - to) < 2.4) { taken.delete(n.tick); n.tick = to; taken.add(to); break; } }
  }
  const drop = new Set(), after = nameChords(ns, beatsPerBar), chordAt = new Map(ns.map((n, i) => [n, after[i].root * 100 + after[i].kind]));
  ns.forEach((n, i) => {
    const s = usual(n); if (s === undefined || s >= 0.3) return;
    const near = [ns[i - 1], ns[i + 1]].find(m => m && !drop.has(m) && Math.abs(m.t - n.t) < 0.17 && usual(m) >= 0.5);
    if (near) { if (n.pitches.length > near.pitches.length) near.pitches = n.pitches; near.t = Math.min(near.t, n.t); drop.add(n); return; }
    const peers = ns.filter(m => m !== n && Math.abs(m.tick - n.tick) < bar && usual(m) >= 0.5).map(m => m.loud).sort((x, y) => x - y);
    const turn = [ns[i - 1], ns[i + 1]].some(m => m && chordAt.get(m) !== chordAt.get(n)); // the hand on its way to the next chord
    if ((turn || n === ns.at(-1)) && n.rise < 5 && peers.length && n.loud < peers[peers.length >> 1] - 6) drop.add(n);
  });
  ns = ns.filter(n => !drop.has(n));
  if (beats) share.forEach((f, b) => {
    if (!f) return; const time = tick => { const x = tick / TPQ, i = Math.min(Math.floor(x), beats.length - 2); return beats[i] + (x - i) * (beats[i + 1] - beats[i]); };
    const inBar = ns.filter(n => Math.floor(n.tick / bar) === b), gaps = [];
    for (let at = 0; at < bar; at += 3) {
      if (f(at) < 0.6 || inBar.some(n => Math.abs(n.tick - b * bar - at) < 3)) continue; const t = time(b * bar + at);
      if (ns.some(n => Math.abs(n.t - t) < 0.12)) continue;
      if (!gaps.length) for (let k = 0; k < bar; k += 1.5) { const x = time(b * bar + k); if (f(Math.round(k / 3) * 3) < 0.3 && !ns.some(n => Math.abs(n.t - x) < 0.17)) gaps.push(freshSound(audio, x).top); }
      const quiet = gaps.sort((x, y) => x - y)[gaps.length >> 1], got = freshSound(audio, t), from = ns.findLast(n => n.tick < b * bar + at);
      if (quiet && from && got.top > 1.6 * quiet) ns.push({ tick: b * bar + at, dur: 3, pitches: [...from.pitches], slur: false, t: got.at, at: b * bar + at });
    }
    ns.sort((x, y) => x.tick - y.tick);
  });
  // with no pattern to go by, a strum standing alone a 16th from the beat is only a little late or early
  ns.forEach((n, i) => {
    const at = n.tick % TPQ, to = at === 3 ? n.tick - 3 : n.tick + 3; if (n.pitches.length < 3 || n.fix || at !== 3 && at !== 9 || usual(n) >= 0.3) return;
    if ((ns[i - 1]?.tick ?? -99) <= to - TPQ && (ns[i + 1]?.tick ?? 1e9) >= to + TPQ) n.tick = to;
  });
  ns.forEach((n, i) => { const old = q.notes.find(m => m.t === n.t) ?? n, end = old.tick + old.dur, nx = ns[i + 1]?.tick ?? Math.max(end, n.tick + 3); n.dur = nx - end <= TPQ || end > nx ? nx - n.tick : Math.max(3, end - n.tick); });
  // what a dropped sound covered belongs to the strum before it
  ns.forEach((n, i) => { const nx = ns[i + 1]; if (nx && [...drop].some(d => d.tick >= n.tick && d.tick < nx.tick)) n.dur = nx.tick - n.tick; });
  return { ...q, notes: ns.map(({ loud, rise, fix, ...n }) => n) };
}

const MAJ = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const MIN = [6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];
const FIFTHS = { major: [0, -5, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5], minor: [-3, 4, -1, -6, 1, -4, 3, -2, 5, 0, -5, 2] };
const TONICS = { major: ['C', 'Db', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B'], minor: ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'G#', 'A', 'Bb', 'B'] };
function guessKey(notes) {
  const h = Array(12).fill(0); for (const n of notes) for (const p of n.pitches) h[p % 12] += Math.min(n.dur, 24);
  if (notes.length) h[notes[notes.length - 1].pitches[0] % 12] += 12; // phrases tend to end on the home note
  const mean = a => a.reduce((x, y) => x + y) / 12, corr = (a, b) => { const x = mean(a), y = mean(b); let s = 0, u = 0, v = 0;
    a.forEach((_, i) => { s += (a[i] - x) * (b[i] - y); u += (a[i] - x) ** 2; v += (b[i] - y) ** 2; }); return s / Math.sqrt(u * v || 1); };
  let best = 'C major', top = -2;
  for (const [mode, prof] of [['major', MAJ], ['minor', MIN]]) for (let t = 0; t < 12; t++) {
    const c = corr(h.map((_, i) => h[(i + t) % 12]), prof); if (c > top) { top = c; best = TONICS[mode][t] + ' ' + mode; }
  }
  return best;
}
const NAT = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 }, LET = 'CDEFGAB';
// Spell a pitch by its place in the key, so a blues in A gets C natural and G natural, not B sharp.
function spell(p, key) {
  const [ton] = key.split(' '), tpc = (NAT[ton[0]] + (ton[1] === '#' ? 1 : ton[1] === 'b' ? -1 : 0) + 12) % 12;
  const deg = [0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6, 6][(p - tpc + 120) % 12];
  const fix = l => { let a = (p - NAT[l] + 120) % 12; return a > 6 ? a - 12 : a; };
  let li = (LET.indexOf(ton[0]) + deg) % 7, alter = fix(LET[li]);
  if (Math.abs(alter) > 1) { li = (li + (alter < 0 ? 6 : 1)) % 7; alter = fix(LET[li]); }
  return { step: LET[li], alter, octave: (p - alter - NAT[LET[li]]) / 12 - 1 };
}

// ---------- tab: which string and fret to play each note on
// Ways to hold one chord or note: a string for every pitch, no string twice, fretted notes within reach.
function shapes(n) {
  const out = [], go = (i, used, pick) => {
    if (i === n.pitches.length) {
      const f = pick.map((s, k) => n.pitches[k] - TUNING[s]).filter(x => x), lo = Math.min(...f), hi = Math.max(...f);
      if (!f.length || hi - lo <= 5) out.push({ strings: pick, lo: f.length ? lo : null, hi: f.length ? hi : null, forced: n.pitches.filter((p, k) => n.on?.[p] !== undefined && n.on[p] !== pick[k]).length });
      return;
    }
    for (let s = 0; s < 6; s++) { const f = n.pitches[i] - TUNING[s]; if (!used.includes(s) && f >= 0 && f <= TOP_FRET) go(i + 1, [...used, s], [...pick, s]); }
  };
  go(0, [], []); return out;
}
// The easiest path through all the shapes: little hand movement, small stretches, slurs on one string.
// n.on = {pitch: string} holds strings the player chose. Returns, per note, the string for each pitch.
function fingering(notes) {
  let cur = [{ c: 0, pos: null, sh: null, back: null }];
  for (const n of notes) {
    const opts = shapes(n), next = new Map();
    if (!opts.length) opts.push({ strings: n.pitches.map(() => null), lo: null, hi: null, forced: 0 });
    for (const sh of opts) {
      const stretch = sh.lo === null ? 0 : sh.hi - sh.lo, order = sh.strings.reduce((a, s, i) => { const d = i ? sh.strings[i - 1] - s : 1; return a + (d < 0 ? 4 : 1.2 * (d - 1)); }, 0);
      const own = 100 * sh.forced + (stretch > 3 ? 3 * (stretch - 3) : 0) + order + (sh.lo > 12 ? 0.35 * (sh.lo - 12) : 0) + (sh.lo === null ? 0.3 : 0);
      for (const st of cur) {
        // the hand covers four frets from its position; reaching outside means moving
        let pos = st.pos, move = 0;
        if (sh.lo !== null) { if (pos === null) { pos = Math.max(1, sh.lo); move = 0.12 * pos; } else if (sh.lo < pos) { move = pos - sh.lo; pos = sh.lo; } else if (sh.hi > pos + 3) { move = sh.hi - pos - 3; pos = Math.min(sh.lo, sh.hi - 3); } }
        pos = pos === null ? null : Math.max(1, pos);
        const open = sh.strings.some((s, k) => s !== null && n.pitches[k] === TUNING[s]) && pos > 3 ? 2.5 : 0; // open strings suit low positions
        let slur = 0;
        if (st.sh) { const a = st.sh.strings, b = sh.strings; if (n.slur && a.at(-1) !== b.at(-1)) slur = 9; else slur = 0.25 * Math.max(0, Math.abs(a.at(-1) - b.at(-1)) - 1); }
        const c = st.c + own + (move ? 1 + 0.8 * move : 0) + open + slur, key = sh.strings + '|' + pos, o = next.get(key);
        if (!o || c < o.c) next.set(key, { c, pos, sh, back: st });
      }
    }
    cur = [...next.values()].sort((a, b) => a.c - b.c).slice(0, 60);
  }
  const out = []; for (let s = cur[0]; s?.sh; s = s.back) out.unshift(s.sh.strings); return out;
}

// ---------- chord names and finger diagrams
// [suffix, MusicXML kind, steps above the root, how unusual]
const KINDS = [['', 'major', [0, 4, 7], 0], ['m', 'minor', [0, 3, 7], 0], ['5', 'power', [0, 7], 0.42], ['7', 'dominant', [0, 4, 7, 10], 0.3], ['m7', 'minor-seventh', [0, 3, 7, 10], 0.3], ['maj7', 'major-seventh', [0, 4, 7, 11], 0.35],
  ['sus4', 'suspended-fourth', [0, 5, 7], 0.4], ['sus2', 'suspended-second', [0, 2, 7], 0.45], ['add9', 'major-ninth', [0, 2, 4, 7], 0.45], ['7sus4', 'suspended-fourth', [0, 5, 7, 10], 0.6], ['6', 'major-sixth', [0, 4, 7, 9], 0.6], ['m6', 'minor-sixth', [0, 3, 7, 9], 0.7],
  ['9', 'dominant-ninth', [0, 2, 4, 7, 10], 0.6], ['m9', 'minor-ninth', [0, 2, 3, 7, 10], 0.7], ['maj9', 'major-ninth', [0, 2, 4, 7, 11], 0.7], ['dim', 'diminished', [0, 3, 6], 0.6], ['dim7', 'diminished-seventh', [0, 3, 6, 9], 0.7], ['m7b5', 'half-diminished', [0, 3, 6, 10], 0.7], ['aug', 'augmented', [0, 4, 8], 0.7]];
const mod12 = x => ((x % 12) + 12) % 12;
// The chord under each strum. A partial strum takes the name of the chord around it: changing chord costs a little,
// least on the first beat of a bar. A chord the player chose (n.chord) is kept.
function nameChords(notes, beatsPerBar = 4) {
  if (!notes.length) return [];
  const all = []; for (let root = 0; root < 12; root++) KINDS.forEach(([, , tones, odd], kind) => all.push({ root, kind, set: new Set(tones.map(t => mod12(root + t))), need: tones.length, odd }));
  const cost = (n, c) => {
    if (n.chord) return n.chord.root === c.root && n.chord.kind === c.kind ? 0 : 99;
    const pcs = new Set(n.pitches.map(mod12)), low = mod12(n.pitches[0]); let x = c.odd;
    for (const p of pcs) if (!c.set.has(p)) x += 1.1;
    for (const p of c.set) if (!pcs.has(p)) x += p === mod12(c.root + 7) ? 0.25 : p === c.root ? 0.8 : 0.5;
    return x + (low === c.root ? 0 : low === mod12(c.root + 7) ? 0.35 : 0.6);
  };
  let score = all.map(c => cost(notes[0], c)); const from = [];
  for (let i = 1; i < notes.length; i++) {
    const t = notes[i].tick, change = notes[i].chord || notes[i - 1].chord ? 0 : t === undefined ? 1 : t % (beatsPerBar * TPQ) === 0 ? 0.6 : t % (2 * TPQ) === 0 ? 1.1 : t % TPQ === 0 ? 1.5 : 2;
    const best = score.reduce((b, v, k) => v < score[b] ? k : b, 0), back = [];
    score = all.map((c, k) => { const stay = score[k] <= score[best] + change; back.push(stay ? k : best); return cost(notes[i], c) + (stay ? score[k] : score[best] + change); });
    from.push(back);
  }
  let k = score.reduce((b, v, j) => v < score[b] ? j : b, 0); const path = [k];
  for (let i = from.length - 1; i >= 0; i--) path.unshift(k = from[i][k]);
  // a single quick strum between two chords is the hand moving, not a chord of its own
  for (let i = 1; i < path.length - 1; i++) if (path[i] !== path[i - 1] && path[i] !== path[i + 1] && !notes[i].chord && notes[i].tick % TPQ && notes[i + 1].tick - notes[i].tick <= 6) path[i] = cost(notes[i], all[path[i - 1]]) < cost(notes[i], all[path[i + 1]]) ? path[i - 1] : path[i + 1];
  const out = path.map(k => ({ root: all[k].root, kind: all[k].kind, bass: null }));
  for (let i = 0; i < out.length;) { // name the bass too when the chord sits on its third or on another note
    let j = i; while (j < out.length && path[j] === path[i]) j++;
    const low = mod12(Math.min(...notes.slice(i, j).map(n => n.pitches[0]))), full = notes.slice(i, j).some(n => n.pitches.length > 3);
    if (full && low !== out[i].root && low !== mod12(out[i].root + 7) && !notes[i].chord) for (let m = i; m < j; m++) out[m].bass = low;
    i = j;
  }
  return out;
}
const pitchName = (pc, key) => { const s = spell(60 + pc, key); return s.step + (s.alter > 0 ? '#'.repeat(s.alter) : 'b'.repeat(-s.alter)); };
const chordName = (c, key) => pitchName(c.root, key) + KINDS[c.kind][0] + (c.bass == null ? '' : '/' + pitchName(c.bass, key));
// The usual way to hold a chord, as frets from the thick string to the thin one (null = not played). Among the
// standard shapes, prefer the one closest to what was heard.
function chordShape(c, heard = []) {
  const tones = KINDS[c.kind][2].map(t => mod12(c.root + t)), need = tones.filter(p => p !== mod12(c.root + 7) || tones.length < 3); let best = null, top = -Infinity;
  const consider = (f, prior) => {
    const ps = f.map((x, i) => x == null ? null : TUNING[5 - i] + x), on = ps.filter(p => p !== null), pcs = new Set(on.map(mod12));
    if (mod12(on[0]) !== (c.bass ?? c.root) || [...pcs].some(p => !tones.includes(p) && p !== c.bass) || need.some(p => !pcs.has(p))) return;
    let s = prior; for (const [p, w] of heard) s += on.includes(p) ? w : -w; 
    if (s > top) { top = s; best = f; }
  };
  const read = t => [...t].map(x => x === 'x' ? null : +x);
  OPEN.forEach(t => consider(read(t), 0.5)); MOVE.forEach(t => { for (let up = 0; up < 12; up++) consider(read(t).map(x => x == null ? x : x + up), -0.08 * up - (t.match(/x/g)?.length ?? 0) * 0.12); });
  return best;
}
// Each different chord in the piece once, in order: [{name, frets, root, kind, bass}]
function chordList(notes, names, key) {
  const seen = new Map();
  notes.forEach((n, i) => { const name = chordName(names[i], key), e = seen.get(name) ?? { ...names[i], name, count: 0, heard: new Map(), full: n }; e.count++; n.pitches.forEach(p => e.heard.set(p, (e.heard.get(p) ?? 0) + 1)); if (n.pitches.length > e.full.pitches.length) e.full = n; seen.set(name, e); });
  return [...seen.values()].map(e => {
    let frets = chordShape(e, [...e.heard].map(([p, k]) => [p, k / e.count]));
    if (!frets) { const strs = fingering([e.full])[0]; frets = Array(6).fill(null); e.full.pitches.forEach((p, i) => { frets[5 - strs[i]] = p - TUNING[strs[i]]; }); }
    return { name: e.name, root: e.root, kind: e.kind, bass: e.bass, frets };
  });
}

const TYPES = { 3: ['16th'], 6: ['eighth'], 9: ['eighth', 1], 12: ['quarter'], 18: ['quarter', 1], 24: ['half'], 36: ['half', 1], 48: ['whole'] };
// Cut a stretch of a bar into written note lengths that keep the beats easy to see.
function pieces(start, dur, bar, isTri) {
  const out = []; let t = start, left = dur;
  while (left > 0) {
    const at = t % TPQ, b = Math.floor(t / TPQ), room = TPQ - at; let d;
    if (at === 0 && left >= TPQ) {
      d = [48, 36, 24, 18, 12].find(x => x <= left && t + x <= bar && !(x === 18 && isTri(b + 1)) &&
        (x <= 12 || t === 0 || (x === 18 ? t % 24 === 0 : x === 24 ? bar !== 48 || t !== 12 || true : bar === 48 && x === 36 && t === 12)));
    } else if (isTri(b)) d = Math.min(left, room);
    else if (at === 6 && left >= 12 && !isTri(b + 1) && (t + 6) % 24 !== 0) d = 12;
    else { d = Math.min(left, room); if (at === 3 && d === 9) d = 3; }
    if (isTri(b) && d % 4) d = Math.min(4, left);
    out.push({ t, d, tri: isTri(b) && d < TPQ }); t += d; left -= d;
  }
  return out;
}
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

// Chord names for a tune with chords in it: [tick, chord] wherever the chord changes. Single notes are not named. When
// notes lead into a bar's first chord, the name goes at the start of the bar, as on a lead sheet.
function tuneChords(notes, beatsPerBar) {
  const bar = beatsPerBar * TPQ, hits = notes.filter(n => n.chord || new Set(n.pitches.map(mod12)).size > 2), names = nameChords(hits, beatsPerBar), out = [];
  hits.forEach((n, i) => {
    const q = hits[i - 1], c = names[i], b = names[i - 1], from = n.tick - n.tick % bar; if (q && b.root === c.root && b.kind === c.kind && b.bass === c.bass) return;
    out.push([n.tick - from <= bar / 2 && !(q && q.tick + q.dur > from) ? from : n.tick, c]);
  });
  return out;
}
// The chord under every note: in a tune with a few chords, single notes belong to the chord they are played over.
function songChords(notes, beatsPerBar) {
  const some = notes.length && notes.filter(n => n.pitches.length > 2).length <= 0.5 * notes.length, at = some ? tuneChords(notes, beatsPerBar) : [];
  return at.length ? notes.map(n => ({ ...(at.filter(([t]) => t <= n.tick).at(-1) ?? at[0])[1] })) : nameChords(notes, beatsPerBar);
}
// score = {notes:[{id,tick,dur,pitches,slur,on}], tri:[beat], key, beatsPerBar, bpm, feel, title}; view = notation, tab, both or chart (slashes under chord names)
function toMusicXML(score, view = 'notation') {
  const staves = view === 'both' ? ['notation', 'tab'] : [view], two = staves.length > 1;
  const bar = score.beatsPerBar * TPQ, tri = new Set(score.tri), notes = [...score.notes].sort((a, b) => a.tick - b.tick);
  const end = Math.max(bar, ...notes.map(n => n.tick + n.dur)), bars = Math.ceil(end / bar), stuff = Array.from({ length: bars }, () => []);
  const lay = (from, to, note) => {
    for (let t = from; t < to;) {
      const m = Math.floor(t / bar), stop = Math.min(to, (m + 1) * bar);
      for (const p of pieces(t - m * bar, stop - t, bar, b => tri.has(b + m * score.beatsPerBar)))
        stuff[m].push({ ...p, note, first: note && t === from && p.t === from - m * bar, last: note && m * bar + p.t + p.d === to });
      t = stop;
    }
  };
  let pos = 0;
  notes.forEach((n, i) => { if (n.tick > pos) lay(pos, n.tick, null); const to = Math.min(n.tick + n.dur, notes[i + 1]?.tick ?? Infinity); lay(n.tick, to, n); pos = to; });
  if (pos < bars * bar) lay(pos, bars * bar, null);
  const chart = view === 'chart', names = score.chordy || chart ? songChords(notes, score.beatsPerBar) : null, over = new Map(names ? [] : tuneChords(notes, score.beatsPerBar));
  const strings = view === 'notation' || chart ? [] : fingering(notes);
  const [, mode] = score.key.split(' '), ti = TONICS[mode].indexOf(score.key.split(' ')[0]);
  const slurTo = new Set(notes.map((n, i) => n.slur ? i : -1).filter(i => i > 0));
  const idx = new Map(notes.map((n, i) => [n, i]));
  const part = (tag, pc) => { const s = spell(60 + pc, score.key); return `<${tag}><${tag}-step>${s.step}</${tag}-step>${s.alter ? `<${tag}-alter>${s.alter}</${tag}-alter>` : ''}</${tag}>`; };
  const harmony = c => `<harmony>${part('root', c.root)}<kind text="${KINDS[c.kind][0]}">${KINDS[c.kind][1]}</kind>${c.bass == null ? '' : part('bass', c.bass)}</harmony>`;
  let x = `<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">\n<score-partwise version="3.1"><work><work-title>${esc(score.title || 'Untitled')}</work-title></work><part-list><score-part id="P1"><part-name print-object="no">Guitar</part-name><midi-instrument id="P1-I1"><midi-channel>1</midi-channel><midi-program>27</midi-program></midi-instrument></score-part></part-list><part id="P1">\n`;
  stuff.forEach((list, m) => {
    x += `<measure number="${m + 1}">`;
    if (!m) {
      x += `<attributes><divisions>${TPQ}</divisions><key><fifths>${FIFTHS[mode][ti]}</fifths><mode>${mode}</mode></key><time><beats>${score.beatsPerBar}</beats><beat-type>4</beat-type></time>${two ? '<staves>2</staves>' : ''}`;
      const num = i => two ? ` number="${i + 1}"` : '';
      staves.forEach((v, i) => { x += v === 'tab' ? `<clef${num(i)}><sign>TAB</sign><line>5</line></clef>` : `<clef${num(i)}><sign>G</sign><line>2</line>${chart ? '' : '<clef-octave-change>-1</clef-octave-change>'}</clef>`; });
      staves.forEach((v, i) => { if (v === 'tab') x += `<staff-details${num(i)}><staff-lines>6</staff-lines>${[['E', 2], ['A', 2], ['D', 3], ['G', 3], ['B', 3], ['E', 4]].map(([a, o], k) => `<staff-tuning line="${k + 1}"><tuning-step>${a}</tuning-step><tuning-octave>${o}</tuning-octave></staff-tuning>`).join('')}</staff-details>`; });
      x += '</attributes>';
      x += `<direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>${Math.round(score.bpm)}</per-minute></metronome></direction-type><sound tempo="${Math.round(score.bpm)}"/></direction>`;
      if (score.feel === 'swing') x += `<direction placement="above"><direction-type><words font-style="italic">Swing</words></direction-type></direction>`;
    }
    let said = null; // the chord named last in this bar
    if (list.length && list.every(p => !p.note)) list = [{ rest: true, d: bar, t: 0 }];
    // beams join short notes inside each beat
    const short = p => p.note && p.d < TPQ && (p.tri ? p.d === 4 : true), beat = p => Math.floor(p.t / TPQ);
    list.forEach((p, i) => {
      if (!short(p)) return; const a = list[i - 1], z = list[i + 1];
      const l = a && short(a) && beat(a) === beat(p), r = z && short(z) && beat(z) === beat(p);
      p.beam = l && r ? 'continue' : l ? 'end' : r ? 'begin' : '';
    });
    const shown = {}, sharps = 'FCGDAEB', f = FIFTHS[mode][ti]; // accidentals already in force in this bar
    const inKey = l => f > 0 && sharps.indexOf(l) < f ? 1 : f < 0 && sharps.indexOf(l) >= 7 + f ? -1 : 0;
    staves.forEach((v, si) => {
      const tab = v === 'tab', voice = si ? 5 : 1, staff = two ? `<staff>${si + 1}</staff>` : '';
      const slurAt = t => si ? '' : `<slur type="${t}" number="1"${tab && t === 'start' ? ' placement="below"' : ''}/>`; // drawn once
      if (si) x += `<backup><duration>${bar}</duration></backup>`;
    list.forEach((p, i) => {
      if (p.rest) { x += `<note><rest measure="yes"/><duration>${bar}</duration><voice>${voice}</voice>${staff}</note>`; return; }
      const [type, dot] = p.tri ? [p.d === 8 ? 'quarter' : 'eighth'] : TYPES[p.d];
      const tm = p.tri ? '<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>' : '';
      const tup = !p.tri ? '' : p.t % TPQ === 0 ? '<tuplet type="start" bracket="yes"/>' : (p.t + p.d) % TPQ === 0 ? '<tuplet type="stop"/>' : '';
      const tail = `<voice>${voice}</voice><type>${type}</type>${dot ? '<dot/>' : ''}`;
      if (!si && over.has(m * bar + p.t)) x += harmony(over.get(m * bar + p.t));
      if (!p.note) { x += `<note><rest/><duration>${p.d}</duration>${tail}${tm}${staff}${tup ? `<notations>${tup}</notations>` : ''}</note>`; return; }
      if (names && !si && (p.first || said === null)) {
        const c = names[idx.get(p.note)], name = chordName(c, score.key);
        if (name !== said) {
          said = name; x += harmony(c);
        }
      }
      (chart ? [71] : p.note.pitches).forEach((pitch, c) => {
        const s = chart ? { step: 'B', alter: 0, octave: 4 } : spell(pitch, score.key), n = idx.get(p.note);
        const tie = (p.first ? '' : '<tie type="stop"/>') + (p.last ? '' : '<tie type="start"/>');
        const notn = tie.replace(/tie /g, 'tied ') + (c ? '' : tup + (p.first && slurTo.has(n) ? slurAt('stop') : '') + (p.last && slurTo.has(n + 1) ? slurAt('start') : ''));
        const line = s.step + s.octave, held = !p.first; let acc = '';
        if (!tab && !chart && !held && (shown[line] ?? inKey(s.step)) !== s.alter) { acc = `<accidental>${{ '-1': 'flat', 0: 'natural', 1: 'sharp' }[s.alter]}</accidental>`; shown[line] = s.alter; }
        const str = tab ? strings[n][c] : null, tech = str == null ? '' : `<technical><string>${str + 1}</string><fret>${pitch - TUNING[str]}</fret></technical>`;
        x += `<note id="${tab ? 't' : 'n'}${p.note.id}-${c}-${m}-${i}">${c ? '<chord/>' : ''}<pitch><step>${s.step}</step>${s.alter ? `<alter>${s.alter}</alter>` : ''}<octave>${s.octave}</octave></pitch><duration>${p.d}</duration>${tie}${tail}${acc}${tm}${chart ? '<notehead>slash</notehead>' : ''}${staff}${p.beam && !c ? `<beam number="1">${p.beam}</beam>` : ''}${notn || tech ? `<notations>${notn}${tech}</notations>` : ''}</note>`;
      });
    });
    });
    x += m === bars - 1 ? '<barline location="right"><bar-style>light-heavy</bar-style></barline></measure>\n' : '</measure>\n';
  });
  return x + '</part></score-partwise>\n';
}

const Transcribe = { RATE, TPQ, TONICS, runModel, findNotes, attackAt, groupEvents, chordEvents, ornaments, strums, strumFeatures, TUNING, shapes, fingering, guessTempo, guessFeel, guessMode, trackBeats, settleBeats, clickBeats, findClick, ignoreClicks, guessDelay, fitOffset, quantise, quantiseSimply, steadyStrums, freshSound, guessKey, spell, KINDS, nameChords, chordName, tuneChords, songChords, chordShape, chordList, pieces, toMusicXML };
if (typeof module !== 'undefined') module.exports = Transcribe;
