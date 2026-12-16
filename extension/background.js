// 유튜브 페이지(공개 사이트)에서 바로 더빙 서버를 부르면 CORS·로컬 네트워크 접근 제한에 걸립니다.
// 확장 서비스 워커가 대신 불러 줍니다(host_permissions 로 허용된 주소만).
// 서버는 이 PC 의 더빙 서버(기본 127.0.0.1:8765, 설정 화면에서 포트를 바꿀 수 있음)입니다.
// 그리고 사이드 패널(더빙 창)을 열고, 탭마다 지금 보고 있는 영상·더빙 작업을 기억해 패널에 알려 줍니다.
// 더빙이 끝나면 서버의 결과 재생 화면(/play/…)을 새 탭으로 엽니다. 자막 켬/끔은 열린 결과 탭에도 바로 반영합니다.
importScripts('settings.js');

// 툴바의 확장 아이콘을 눌러도 사이드 패널이 열리게
chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(() => {});

const API_METHODS = new Set(['GET']);
const JOB_ID_RE = /^[A-Za-z0-9_-]{11}_\d{1,7}-(?:\d{1,7}|end)$/;
const VID_RE = /^[A-Za-z0-9_-]{11}$/;
const OID_RE = /^[a-f0-9]{32}$/;
const OPENED_MAX = 100;
const OVERLAY_TTL_MS = 60 * 1000;
// content.js 는 조회(GET)만 필요하므로 쓰기(POST) 엔드포인트는 서비스 워커 브리지에서 열지 않습니다
const API_PATH_RE = /^\/api\/(?:jobs\/[A-Za-z0-9_-]{11}_\d{1,7}-(?:\d{1,7}|end)|videos\/[A-Za-z0-9_-]{11})$/;

const isYouTubeTab = (sender) => (
  sender.tab?.id != null
  && sender.frameId === 0
  && typeof sender.url === 'string'
  && sender.url.startsWith('https://www.youtube.com/')
);

const isPlayerPage = (sender) => {
  if (typeof sender.url !== 'string') return false;
  try {
    return sender.url.startsWith(chrome.runtime.getURL('player.html'));
  } catch (e) {
    return false;
  }
};

function makeOverlayToken() {
  const buf = new Uint8Array(16);
  crypto.getRandomValues(buf);
  return Array.from(buf, (b) => b.toString(16).padStart(2, '0')).join('');
}

function fmtSec(sec) {
  sec = Math.max(0, Math.floor(sec || 0));
  const hh = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  const mm = hh ? String(m).padStart(2, '0') : String(m);
  return (hh ? `${hh}:` : '') + `${mm}:${String(s).padStart(2, '0')}`;
}

function apiUrlFor(path, server) {
  if (typeof path !== 'string' || !path.startsWith('/api/') || path.includes('\\')) return null;
  let u;
  try { u = new URL(path, server); } catch (e) { return null; }
  if (u.origin !== server || u.hash || !API_PATH_RE.test(u.pathname)) return null;
  const isJob = u.pathname.startsWith('/api/jobs/');
  for (const [k, v] of u.searchParams.entries()) {
    if (isJob && k === 'lipsync' && ['0', '1', 'true', 'false'].includes(v.toLowerCase())) continue;
    return null;
  }
  return u.href;
}

async function rawApi(msg) {
  const { server } = await ksdSettings();
  const method = String(msg.method || 'GET').toUpperCase();
  const url = apiUrlFor(msg.path, server);
  if (!API_METHODS.has(method) || !url) {
    return { ok: false, status: 400, error: '허용되지 않은 API 요청입니다.', server };
  }
  try {
    const r = await fetch(url, {
      method,
      headers: { 'Content-Type': 'application/json', 'X-Dubapp': '1' },
      cache: 'no-store',
      // 서버가 바빠 연결이 오래 매달리면 차례(serial)가 막히므로
      signal: AbortSignal.timeout(15000),
    });
    const data = await r.json().catch(() => ({}));
    return { ok: r.ok, status: r.status, data, server };
  } catch (e) {
    return { ok: false, status: 0, error: String(e), server };
  }
}

function stripMediaTokens(data) {
  if (!data || typeof data !== 'object') return data;
  const scrub = (item) => {
    if (!item || typeof item !== 'object') return item;
    const copy = { ...item };
    delete copy.result_url;
    delete copy.play_url;
    return copy;
  };
  if (Array.isArray(data.jobs)) {
    return { ...data, jobs: data.jobs.map(scrub) };
  }
  return scrub(data);
}

// 영상 탭의 요청은 여기를 거치므로, 응답에 보이는 작업 상태로 '끝날 때까지 지켜볼 작업'을 고칩니다.
// content.js(유튜브 페이지 컨텍스트)에는 MEDIA_TOKEN 이 포함된 result_url/play_url 을 돌려주지 않습니다.
// 요청 시작 전의 watch 세대 토큰을 스냅샷해 두고 settleWatch 에 넘겨, 비행 중 재시작(ABA)된 작업을 해제하지 않게 합니다.
async function callApi(msg, nearTab) {
  const { watch = {} } = await chrome.storage.session.get('watch');
  const watchGens = {};
  for (const [k, v] of Object.entries(watch)) {
    watchGens[k] = String(v?.gen || '');
  }
  const resp = await rawApi(msg);
  if (resp.ok) serial(() => trackState(resp.data, nearTab, resp.server, watchGens)).catch(() => {});
  return resp.ok ? { ...resp, data: stripMediaTokens(resp.data) } : resp;
}

// 저장소를 읽고 고쳐 쓰는 일(지켜볼 작업·연 결과)을 하나씩 차례로.
// 실패 시 호출자에게는 예외를 그대로 전파하되 공용 chain 은 끊기지 않게 이어 갑니다.
let chain = Promise.resolve();
function serial(fn) {
  const run = chain.then(fn);
  chain = run.catch(() => {});
  return run;
}

// 결과 재생 화면 주소인지(지금 설정된 서버의 /play/<작업>/<결과 파일>?t=…)
async function playUrlOk(url, expectedJobId = null, expectedLipsync = null) {
  if (typeof url !== 'string') return false;
  const { server } = await ksdSettings();
  let u;
  try { u = new URL(url); } catch (e) { return false; }
  if (u.origin !== server || u.hash) return false;
  if (expectedJobId != null) {
    const wantPath = `/play/${expectedJobId}/${expectedLipsync ? 'result_ls.mp4' : 'result.mp4'}`;
    if (u.pathname !== wantPath) return false;
  } else if (!/^\/play\/[A-Za-z0-9_-]{11}_\d{1,7}-(?:\d{1,7}|end)\/result(_ls)?\.mp4$/.test(u.pathname)) {
    return false;
  }
  const ts = u.searchParams.getAll('t');
  if (ts.length !== 1 || !/^[A-Za-z0-9_-]+$/.test(ts[0])) return false;
  for (const [k, v] of u.searchParams.entries()) {
    if (k === 't') continue;
    if (k === 'sub' && v === '1') continue;
    return false;
  }
  return true;
}

// url 은 playUrlOk 를 지난 주소. 자막을 켜 두었으면 자막을 켠 화면으로 엽니다(서버가 &sub=1 을 보고 자막을 기본으로 켬)
async function openPlayTab(url, nearTab) {
  const u = new URL(url);
  if ((await ksdSettings()).subs) u.searchParams.set('sub', '1');
  else u.searchParams.delete('sub');
  url = u.href;
  if (nearTab?.index != null) {  // 영상 탭 바로 옆에. 그 창이 그사이 닫혔으면 아래로
    try {
      await chrome.tabs.create({ url, active: true, index: nearTab.index + 1, windowId: nearTab.windowId });
      return true;
    } catch (e) { /* 아래 */ }
  }
  try {
    await chrome.tabs.create({ url, active: true });
    return true;
  } catch (e) {
    try {  // 창이 하나도 없을 때
      await chrome.windows.create({ url, focused: true });
      return true;
    } catch (e2) {
      return false;
    }
  }
}

// 끝난 더빙을 새 탭으로. 더빙 창·영상 탭·지켜보기가 모두 '끝남'을 알릴 수 있으므로 한 결과(작업·입모양·만든 시각)에 한 번만 엽니다.
// 탭을 실제로 연 뒤에야 '열었음'을 남깁니다. 돌려주는 값: 'opened' | 'skipped'(끔·이미 엶·주소 거절) | 'failed'(탭을 못 엶)
async function openDone(st, nearTab) {
  const { autoOpen } = await ksdSettings();
  if (!autoOpen || !validJobId(st.job_id) || !(await playUrlOk(st.play_url, st.job_id, !!st.lipsync))) return 'skipped';
  const rawFin = Number(st.finished);
  const fin = Number.isFinite(rawFin) && rawFin >= 0 ? Math.floor(rawFin) : 0;
  const key = `opened:${st.job_id}:${st.lipsync ? 1 : 0}:${fin}`;
  if ((await chrome.storage.session.get(key))[key]) return 'skipped';
  if (!(await openPlayTab(st.play_url, nearTab))) return 'failed';
  await chrome.storage.session.set({ [key]: Date.now() });
  // 세션 저장소에 opened:* 키가 무한 누적되지 않게 오래된 항목을 정리합니다
  const all = await chrome.storage.session.get(null);
  const opened = Object.entries(all).filter(([k]) => k.startsWith('opened:'));
  if (opened.length > OPENED_MAX) {
    opened.sort((a, b) => Number(a[1] || 0) - Number(b[1] || 0));
    await chrome.storage.session.remove(opened.slice(0, opened.length - OPENED_MAX).map(([k]) => k));
  }
  return 'opened';
}

// 지켜보기 목록에서 빼기. 탭을 못 열었으면 남겨 두어 다음 확인 때 다시 엽니다
async function unwatch(key) {
  const { watch = {} } = await chrome.storage.session.get('watch');
  if (!watch[key]) return;
  delete watch[key];
  await chrome.storage.session.set({ watch });
  if (!Object.keys(watch).length) await chrome.alarms.clear(WATCH_ALARM);
}

// ------------------------------------------------------------ 끝날 때까지 지켜보기
// 영상 탭이나 더빙 창이 그 작업을 보고 있을 때는 그쪽이 바로 알립니다. 그런데 기다리는 동안 다른 영상으로 넘어가거나
// 더빙 창을 닫으면 아무도 확인하지 않으므로, 진행 중으로 보인 작업은 여기서 30초마다 직접 확인합니다.
const WATCH_ALARM = 'ksd-watch';
const WATCH_MAX_MS = 12 * 3600 * 1000;
const watchKey = (jobId, lipsync) => `${jobId}:${lipsync ? 1 : 0}`;
const validJobId = (id) => typeof id === 'string' && JOB_ID_RE.test(id);

function sanitizeJob(raw, tabId) {
  if (!raw || typeof raw !== 'object' || !validJobId(raw.id)) return null;
  const start = Number(raw.start);
  const end = raw.end == null || raw.end === '' ? null : Number(raw.end);
  // vid 는 항상 검증된 raw.id 접두에서 파생해 불일치 스푸핑을 막습니다
  const vid = String(raw.id).replace(/_\d+-(?:\d+|end)$/, '');
  return {
    id: raw.id,
    lipsync: Boolean(raw.lipsync),
    start: Number.isFinite(start) && start >= 0 ? Math.floor(start) : 0,
    end: end != null && Number.isFinite(end) && end > 0 ? Math.floor(end) : null,
    vid: VID_RE.test(vid) ? vid : null,
    title: String(raw.title || '').slice(0, 200),
    tabId,
    at: Date.now(),
  };
}

async function addWatch(jobId, lipsync, reset = false) {
  if (!validJobId(jobId)) return;
  const { watch = {} } = await chrome.storage.session.get('watch');
  const key = watchKey(jobId, lipsync);
  if (reset || !watch[key]) {
    // 신규 등록 또는 명시적 재시작(reset=true) 시 새 128비트 토큰을 발급해 이전 checkWatched 응답과 충돌(ABA)을 막습니다
    watch[key] = { job_id: jobId, lipsync: !!lipsync, since: Date.now(), gen: makeOverlayToken() };
    await chrome.storage.session.set({ watch });
  }
  if (!(await chrome.alarms.get(WATCH_ALARM))) await chrome.alarms.create(WATCH_ALARM, { periodInMinutes: 0.5 });
}

// 지켜보던 작업이 진행 중이 아니게 됨: 완료면 새 탭, 아니면(멈춤·취소) 지켜보기만 끝냅니다
async function settleWatch(st, nearTab, expectedGen = null) {
  const { watch = {} } = await chrome.storage.session.get('watch');
  const key = watchKey(st.job_id, st.lipsync);
  if (!watch[key]) return;
  if (expectedGen != null && String(watch[key].gen || '') !== String(expectedGen)) return;
  if (st.state === 'done' && !st.play_url) return;  // 결과 주소가 없는 응답: 판단을 미룹니다
  if (st.state === 'done' && (await openDone(st, nearTab)) === 'failed') return;
  await unwatch(key);
}

async function trackState(d, nearTab, respServer, watchGens = null) {
  if (respServer && (await ksdSettings()).server !== respServer) return;
  for (const st of Array.isArray(d?.jobs) ? d.jobs : [d]) {
    if (!st || !validJobId(st.job_id) || typeof st.state !== 'string') continue;
    if (st.state === 'running' || st.state === 'queued') {
      await addWatch(st.job_id, st.lipsync);
    } else {
      const key = watchKey(st.job_id, st.lipsync);
      // 요청 시작 시점에 없던 watch 항목(비행 중 재시작)은 빈 센티널('')로 세대 불일치 처리해 해제하지 않습니다
      const expectedGen = watchGens != null ? (Object.prototype.hasOwnProperty.call(watchGens, key) ? watchGens[key] : '') : null;
      await settleWatch(st, nearTab, expectedGen);
    }
  }
}

async function checkWatched() {
  // 네트워크 호출(최대 15초)은 serial() 바깥에서 병렬 수행해 다른 저장소 갱신을 막지 않습니다
  const snapServer = (await ksdSettings()).server;
  const { watch = {} } = await chrome.storage.session.get('watch');
  const entries = Object.values(watch).map((w) => ({ ...w }));
  if (!entries.length) {
    await serial(async () => {
      const left = (await chrome.storage.session.get('watch')).watch || {};
      if (!Object.keys(left).length) await chrome.alarms.clear(WATCH_ALARM);
    });
    return;
  }
  const results = (await Promise.all(entries.map(async (w) => {
    const gen = String(w.gen || '');
    if (Date.now() - w.since > WATCH_MAX_MS) {
      return { job_id: w.job_id, lipsync: w.lipsync, state: 'expired', _watchGen: gen };
    }
    const r = await rawApi({ path: `/api/jobs/${w.job_id}?lipsync=${w.lipsync ? 1 : 0}` });
    if (r.server !== snapServer) return null;
    if (r.ok && r.data?.job_id === w.job_id && r.data?.state && r.data.state !== 'running' && r.data.state !== 'queued') {
      return { ...r.data, job_id: w.job_id, lipsync: w.lipsync, _watchGen: gen };
    }
    return null;
  }))).filter(Boolean);
  await serial(async () => {
    if ((await ksdSettings()).server !== snapServer) return;
    for (const st of results) await settleWatch(st, null, st._watchGen);
    const left = (await chrome.storage.session.get('watch')).watch || {};
    if (!Object.keys(left).length) await chrome.alarms.clear(WATCH_ALARM);
  });
}

// 오버레이(player.html)용 1회용 토큰 발급: YouTube 페이지 스크립트가 player.html 쿼리를 위조하거나
// iframe 안에서 직접 127.0.0.1 을 fetch(LNA 제한)하지 않도록 서비스 워커가 결과·자막을 한 번에 준비합니다.
async function prepareOverlay(jobId, lipsync, tabId) {
  const ls = !!lipsync;
  const r = await rawApi({ path: `/api/jobs/${jobId}?lipsync=${ls ? 1 : 0}` });
  const oid = makeOverlayToken();
  const now = Date.now();
  let entry = {
    tabId,
    jobId,
    lipsync: ls,
    title: '',
    resultUrl: null,
    subsVtt: null,
    server: r.server,
    error: '',
    createdAt: now,
  };
  if (r.ok && r.data?.job_id === jobId && r.data?.state === 'done' && typeof r.data.result_url === 'string') {
    const st = r.data;
    const rng = `${fmtSec(st.start)}~${st.end ? fmtSec(st.end) : '끝'}`;
    entry.title = `${st.title ? `${st.title} · ` : ''}${rng} · 입모양 ${ls ? 'O' : 'X'}`;
    entry.resultUrl = st.result_url;
    try {
      const mu = new URL(st.result_url);
      const expectedPath = `/media/${jobId}/${ls ? 'result_ls.mp4' : 'result.mp4'}`;
      if (mu.origin === r.server && !mu.hash && mu.pathname === expectedPath) {
        const subUrl = new URL(mu.href);
        subUrl.pathname = `/media/${jobId}/subs.vtt`;
        const sr = await fetch(subUrl.href, { cache: 'no-store', signal: AbortSignal.timeout(8000) });
        if (sr.ok) entry.subsVtt = await sr.text();
      }
    } catch (e) { /* 자막 없이 재생 */ }
  } else {
    entry.error = r.ok
      ? (r.data?.error || '결과 영상을 불러오지 못했습니다. 더빙 서버 상태를 확인한 뒤 다시 여세요.')
      : '결과 영상을 불러오지 못했습니다. 더빙 서버가 켜져 있는지 확인하세요.';
  }
  let stored = false;
  await serial(async () => {
    if ((await ksdSettings()).server !== r.server) return;
    const all = await chrome.storage.session.get(null);
    const expired = Object.entries(all)
      .filter(([k, v]) => k.startsWith('ov_') && (!v || now - Number(v.createdAt || 0) > OVERLAY_TTL_MS))
      .map(([k]) => k);
    if (expired.length) await chrome.storage.session.remove(expired);
    await chrome.storage.session.set({ [`ov_${oid}`]: entry });
    stored = true;
  });
  if (!stored) {
    return { ok: false, error: '서버 설정이 바뀌었습니다. 다시 열어 주세요.' };
  }
  return { ok: true, oid, st: r.ok && r.data?.job_id === jobId ? stripMediaTokens(r.data) : null };
}

async function claimOverlay(oid, tabId) {
  if (typeof oid !== 'string' || !OID_RE.test(oid) || tabId == null) {
    return { ok: false, error: '유효하지 않은 재생 요청입니다.' };
  }
  const key = `ov_${oid}`;
  let entry = null;
  let valid = false;
  await serial(async () => {
    entry = (await chrome.storage.session.get(key))[key] || null;
    if (!entry) return;
    const expired = Date.now() - Number(entry.createdAt || 0) > OVERLAY_TTL_MS;
    if (entry.tabId === tabId || expired) {
      await chrome.storage.session.remove(key);
    }
    valid = entry.tabId === tabId && !expired;
  });
  if (!valid || !entry) {
    return { ok: false, error: '유효하지 않거나 만료된 재생 요청입니다. 영상 위 버튼을 다시 눌러 주세요.' };
  }
  return { ok: true, ...entry };
}

let checkQueued = false;  // 이미 차례에 있으면 또 넣지 않습니다(서버가 늦을 때 30초마다 쌓이지 않게)
chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name !== WATCH_ALARM || checkQueued) return;
  checkQueued = true;
  checkWatched().catch(() => {}).finally(() => { checkQueued = false; });
});

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (sender.id !== chrome.runtime.id || !msg || typeof msg.type !== 'string') return false;
  const tabId = sender.tab?.id;

  if (msg.type === 'ksd-api') {
    if (!isYouTubeTab(sender) || typeof msg.path !== 'string' || !msg.path.startsWith('/api/')) {
      sendResponse({ ok: false, status: 400, error: '허용되지 않은 API 요청입니다.' });
      return false;
    }
    callApi(msg, sender.tab)
      .then(sendResponse)
      .catch((e) => sendResponse({ ok: false, status: 0, error: String(e) }));
    return true; // 비동기 응답
  }

  if (msg.type === 'ksd-overlay-prepare') {
    if (!isYouTubeTab(sender) || !validJobId(msg.job_id)) {
      sendResponse({ ok: false, error: '허용되지 않은 오버레이 요청입니다.' });
      return false;
    }
    prepareOverlay(msg.job_id, !!msg.lipsync, tabId)
      .then(sendResponse)
      .catch((e) => sendResponse({ ok: false, error: String(e) }));
    return true;
  }

  if (msg.type === 'ksd-overlay-claim') {
    if (!isPlayerPage(sender) || tabId == null) {
      sendResponse({ ok: false, error: '허용되지 않은 호출입니다.' });
      return false;
    }
    claimOverlay(msg.oid, tabId)
      .then(sendResponse)
      .catch((e) => sendResponse({ ok: false, error: String(e) }));
    return true;
  }

  if (msg.type === 'ksd-done' && validJobId(msg.job_id) && (!sender.tab || isYouTubeTab(sender))) {
    serial(async () => {
      const nearTab = sender.tab || (Number.isInteger(msg.nearTabId)
        ? await chrome.tabs.get(msg.nearTabId).catch(() => null)
        : null);
      if ((await openDone(msg, nearTab)) !== 'failed') await unwatch(watchKey(msg.job_id, msg.lipsync));
    })
      .then(() => sendResponse({ ok: true }))
      .catch((e) => sendResponse({ ok: false, error: String(e) }));
    return true;
  }

  if (msg.type === 'ksd-watch' && !sender.tab && validJobId(msg.job_id)) {  // 사이드 패널이 진행 중인 작업을 봤음(패널은 서버를 직접 부릅니다)
    serial(() => addWatch(msg.job_id, msg.lipsync, !!msg.reset))
      .then(() => sendResponse({ ok: true }))
      .catch((e) => sendResponse({ ok: false, error: String(e) }));
    return true;
  }

  if (msg.type === 'ksd-unwatch' && !sender.tab && validJobId(msg.job_id)) {  // 닫힌 탭 작업을 사이드 패널에서 취소했을 때 즉시 감시 해제
    serial(() => unwatch(watchKey(msg.job_id, msg.lipsync)))
      .then(() => sendResponse({ ok: true }))
      .catch((e) => sendResponse({ ok: false, error: String(e) }));
    return true;
  }

  if (msg.type === 'ksd-open-tab') {  // 사이드 패널의 '새 탭'(확장 페이지 전용)
    if (sender.tab) {
      sendResponse({ ok: false, error: '허용되지 않은 호출입니다.' });
      return false;
    }
    (async () => {
      if (!(await playUrlOk(msg.url))) return false;
      const nearTab = Number.isInteger(msg.nearTabId)
        ? await chrome.tabs.get(msg.nearTabId).catch(() => null)
        : null;
      return openPlayTab(msg.url, nearTab);
    })()
      .then((opened) => sendResponse({ ok: !!opened }))
      .catch((e) => sendResponse({ ok: false, error: String(e) }));
    return true;
  }

  if (msg.type === 'ksd-pagehide' && isYouTubeTab(sender)) {
    // 유튜브 페이지를 벗어나거나 탭을 닫을 때: tab_<id> 는 지우되 닫힌 탭에서도 대본·결과 탭이 이어지도록 last 는 tabId 만 끊습니다
    serial(async () => {
      await chrome.storage.session.remove(`tab_${tabId}`);
      const { last } = await chrome.storage.session.get('last');
      if (last?.tabId === tabId) await chrome.storage.session.set({ last: { ...last, tabId: null } });
    })
      .then(() => sendResponse({ ok: true }))
      .catch((e) => sendResponse({ ok: false, error: String(e) }));
    return true;
  }

  if (msg.type === 'ksd-current' && isYouTubeTab(sender)) {
    // 유튜브 탭이 지금 보여 주는 더빙 작업(없으면 null). 사이드 패널이 이걸 보고 대본을 띄웁니다.
    serial(async () => {
      // 이미 닫히거나 비유튜브로 이동한 탭의 뒤늦은 메시지가 좀비 tab_<id> 항목을 만들지 않게 확인
      // (host_permissions 의 https://www.youtube.com/* 덕분에 유튜브 탭만 tab.url 이 노출되고 타 사이트는 undefined)
      const tab = await chrome.tabs.get(tabId).catch(() => null);
      if (!tab || !tab.url?.startsWith('https://www.youtube.com/')) return;
      const key = `tab_${tabId}`;
      if (msg.job) {
        const job = sanitizeJob(msg.job, tabId);
        if (!job) return;
        await chrome.storage.session.set({ [key]: job, last: job });
      } else {
        // 영상 탭인데 지금 영상에는 더빙 작업이 없음. 이 탭의 옛 작업을 '마지막 작업'으로도 남기지 않습니다.
        const vid = typeof msg.vid === 'string' && VID_RE.test(msg.vid) ? msg.vid : null;
        await chrome.storage.session.set({ [key]: { none: true, tabId, vid, title: String(msg.title || '').slice(0, 200) } });
        const all = await chrome.storage.session.get(['last', key]);
        if (all[key]?.none && all.last?.tabId === tabId) await chrome.storage.session.remove('last');
      }
    })
      .then(() => sendResponse({ ok: true }))
      .catch((e) => sendResponse({ ok: false, error: String(e) }));
    return true;
  }

  if (msg.type === 'ksd-open-panel' && isYouTubeTab(sender)) {
    // 사용자가 버튼을 누른 흐름 안에서만 열 수 있습니다
    chrome.sidePanel.open({ tabId })
      .then(() => sendResponse({ ok: true }))
      .catch((e) => sendResponse({ ok: false, error: String(e) }));
    return true;
  }
  return false;
});

chrome.tabs.onRemoved.addListener((tabId) => {
  serial(async () => {
    await chrome.storage.session.remove(`tab_${tabId}`);
    // 닫힌 탭의 작업은 대화·반영만 되고 영상 이동은 안 되므로 탭 연결만 끊어 둡니다
    const { last } = await chrome.storage.session.get('last');
    if (last?.tabId === tabId) await chrome.storage.session.set({ last: { ...last, tabId: null } });
  }).catch(() => {});
});

chrome.tabs.onUpdated?.addListener((tabId, changeInfo, tab) => {
  // 유튜브 탭은 host_permissions 로 tab.url 이 보이고 타 사이트 이동 완료(complete) 시 undefined 가 되므로 함께 감지합니다
  if ((changeInfo.url || changeInfo.status === 'loading' || changeInfo.status === 'complete')
      && !tab?.url?.startsWith('https://www.youtube.com/')) {
    serial(async () => {
      await chrome.storage.session.remove(`tab_${tabId}`);
      const { last } = await chrome.storage.session.get('last');
      if (last?.tabId === tabId) await chrome.storage.session.set({ last: { ...last, tabId: null } });
    }).catch(() => {});
  }
});

// 자막 켬/끔: 이미 열린 결과 탭(서버의 /play/…)의 자막도 바로 바꿉니다. 영상 위 재생 화면은 스스로 저장소를 보고 따릅니다.
async function applySubsToPlayTabs(on) {
  const { server } = await ksdSettings();
  for (const t of await chrome.tabs.query({})) {
    if (!t.url?.startsWith(`${server}/play/`)) continue;  // 서버 주소 권한이 있는 탭만 주소가 보입니다
    chrome.scripting.executeScript({
      target: { tabId: t.id },
      func: (show) => {
        for (const tr of document.querySelector('video')?.textTracks || []) tr.mode = show ? 'showing' : 'hidden';
      },
      args: [on],
    }).catch(() => {});
  }
}

chrome.storage.onChanged.addListener((changes, area) => {
  if (area === 'local' && changes.subs) applySubsToPlayTabs(changes.subs.newValue === true).catch(() => {});
});

// 서버를 바꾸면 이전 서버의 작업 기억(탭별 작업·마지막 작업·지켜보던 작업)은 버립니다: 새 서버에는 그 작업이 없습니다.
// 열려 있는 영상 탭에는 새 서버 기준으로 다시 붙으라고 알립니다(우리 확장이 없는 탭은 응답이 없어 그냥 넘어감).
chrome.storage.onChanged.addListener((changes, area) => {
  if (area !== 'local' || !changes.server) return;
  // 실효 서버(정규화 origin)가 실제로 바뀌었을 때만 세션을 비웁니다(autoOpen 저장이나 기본값 재저장은 유지)
  serial(async () => {
    const fallback = (await ksdPackagedServer()) || KSD_LOCAL_SERVER;  // 비워 두면 server.json(데스크톱) → 이 PC
    const prev = ksdNormServer(changes.server.oldValue) || fallback;
    const next = ksdNormServer(changes.server.newValue) || fallback;
    if (prev === next) return;
    await chrome.storage.session.clear();
    await chrome.alarms.clear(WATCH_ALARM);
    for (const t of await chrome.tabs.query({})) {
      chrome.tabs.sendMessage(t.id, { type: 'ksd-reattach' }).catch(() => {});
    }
  }).catch(() => {});
});
