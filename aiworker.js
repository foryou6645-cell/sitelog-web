// 사진 분석 일꾼 — 브라우저 안에서만 동작 (밖으로 보내지 않음)
import { initSession, preparePhoto, oldPrep, embedMany } from './engine2.js?v=20261226h';
onmessage = async e => {
  const m = e.data;
  if (m.init) { try { await initSession(m.wasm, m.model); postMessage({ ready: 1 }); } catch (err) { postMessage({ err: String(err) }); } return; }
  const preps = [];
  for (const it of m.items) {
    try { preps.push(it.kind === 'photo' ? await preparePhoto(it.file) : await oldPrep(it.blob, it.rot, it.flipH, it.flipV)); }
    catch (err) { preps.push({ err: String(err) }); }
  }
  const ok = preps.filter(p => !p.err);
  let embs = [];
  try { embs = ok.length ? await embedMany(ok.map(p => p.cv)) : []; } catch (err) { postMessage({ res: preps.map(() => ({ err: String(err) })) }); return; }
  let j = 0; const res = [];
  for (const p of preps) {
    if (p.err) { res.push({ err: p.err }); continue; }
    const thumb = await p.cv.convertToBlob({ type: 'image/jpeg', quality: 0.78 });
    res.push({ emb: embs[j++], thumb, w: p.w, h: p.h, aspect: p.aspect, info: p.info || null, full: p.full || null });
  }
  postMessage({ res });
};
