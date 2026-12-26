// 이 PC 브라우저 안에만 저장 (서버·인터넷으로 보내지 않음)
//  ana     : 분석 기록 — 사진마다 AI 숫자 + 작은 미리보기 사진 (같은 사진은 다시 분석 안 함)
//  learn   : 학습 — 워드 만들 때의 최종 배치 「이 사진 = 이 설비」 정답
//  backups : 백업 — 칸 배치·설정(작업 기록) + 완성 워드
//  meta    : 기록 관리 설정
//  fav     : 즐겨찾기 보관함 — 사진(워드에 넣기 충분한 크기) + 폴더(전선·전화기…) — 다른 워드 작업에서도 꺼내 씀
const DBN = 'sitelog-local', VER = 2, DAY = 86400000;
let dbp = null;
function open() {
  if (dbp) return dbp;
  dbp = new Promise((res, rej) => {
    const r = indexedDB.open(DBN, VER);
    r.onupgradeneeded = () => {
      const d = r.result;
      if (!d.objectStoreNames.contains('ana')) d.createObjectStore('ana', { keyPath: 'k' });
      if (!d.objectStoreNames.contains('learn')) d.createObjectStore('learn', { keyPath: 'k' });
      if (!d.objectStoreNames.contains('backups')) d.createObjectStore('backups', { keyPath: 'id' });
      if (!d.objectStoreNames.contains('meta')) d.createObjectStore('meta', { keyPath: 'k' });
      if (!d.objectStoreNames.contains('fav')) d.createObjectStore('fav', { keyPath: 'id' });   // 즐겨찾기 보관함 (다른 작업에서도 사용)
    };
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  }).catch(e => { console.warn('저장 공간을 열 수 없음', e); dbp = null; return null; });
  return dbp;
}
const req = r => new Promise((res, rej) => { r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });
async function tx(store, mode, fn) {
  const d = await open(); if (!d) return null;
  const t = d.transaction(store, mode); const st = t.objectStore(store);
  const out = await fn(st);
  await new Promise((res, rej) => { t.oncomplete = res; t.onerror = () => rej(t.error); t.onabort = () => rej(t.error); });
  return out;
}
export const available = async () => !!(await open());

// ---- 열쇠 (같은 파일인지 알아보는 이름)
export const photoKey = f => `p|${f.webkitRelativePath || f.name}|${f.size}|${f.lastModified}`;
export const photoRef = f => `${f.webkitRelativePath || f.name}|${f.size}`;      // 백업에서 사진 찾기용
export const oldKey = (docFile, target) => `o|${docFile.name}|${docFile.size}|${target}`;

// ---- 분석 기록
export async function getMany(store, keys) {
  const out = new Map(); if (!keys.length) return out;
  await tx(store, 'readonly', async st => { await Promise.all(keys.map(k => req(st.get(k)).then(v => { if (v) out.set(k, v); }))); });
  return out;
}
export async function putMany(store, rows) {
  if (!rows.length) return;
  try { await tx(store, 'readwrite', async st => { for (const r of rows) st.put(r); }); } catch (e) { console.warn('저장 실패', e); }
}
export async function getAll(store) { return (await tx(store, 'readonly', st => req(st.getAll()))) || []; }
export async function count(store) { return (await tx(store, 'readonly', st => req(st.count()))) || 0; }
export async function del(store, key) { await tx(store, 'readwrite', st => req(st.delete(key))); }
export async function clearAll() { for (const s of ['ana', 'learn', 'backups']) await tx(s, 'readwrite', st => req(st.clear())); }

// ---- 학습: 너무 많아지면 오래된 것부터 정리
export async function trimLearn(max = 5000) {
  const all = await getAll('learn'); if (all.length <= max) return;
  all.sort((a, b) => a.t - b.t);
  await tx('learn', 'readwrite', async st => { for (const r of all.slice(0, all.length - max)) st.delete(r.k); });
}

// ---- 설정
const DEF = { auto30: false, keepWords: 3 };
export async function getSettings() { const v = await tx('meta', 'readonly', st => req(st.get('settings'))); return { ...DEF, ...(v ? v.v : {}) }; }
export async function setSettings(v) { await tx('meta', 'readwrite', st => req(st.put({ k: 'settings', v }))); }

// ---- 30일 지난 기록 지우기 (설정을 켰을 때만)
export async function autoClean() {
  const s = await getSettings(); if (!s.auto30) return 0;
  const lim = Date.now() - 30 * DAY; let n = 0;
  for (const store of ['ana', 'learn', 'backups']) {
    const all = await getAll(store);
    const old = all.filter(r => (r.t || 0) < lim); n += old.length;
    if (old.length) await tx(store, 'readwrite', async st => { for (const r of old) st.delete(store === 'backups' ? r.id : r.k); });
  }
  return n;
}

// ---- 백업
export async function listBackups() {
  const all = await getAll('backups');
  // 목록에는 완성 워드 파일 자체는 빼고 크기만 (가볍게)
  return all.map(b => ({ ...b, word: null, hasWord: !!b.word })).sort((a, b) => b.t - a.t);
}
export async function getBackup(id) { return await tx('backups', 'readonly', st => req(st.get(id))); }
export async function putBackup(b) {
  await tx('backups', 'readwrite', st => req(st.put(b)));
  // 완성 워드는 최근 N개만 보관 (작업 기록은 남김)
  const s = await getSettings(); const all = (await getAll('backups')).sort((a, c) => c.t - a.t);
  const drop = all.filter(x => x.word).slice(s.keepWords);
  if (drop.length) await tx('backups', 'readwrite', async st => { for (const x of drop) st.put({ ...x, word: null }); });
}
export async function usage() { try { const e = await navigator.storage.estimate(); return e.usage || 0; } catch (e) { return 0; } }
