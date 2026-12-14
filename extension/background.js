// 유튜브 페이지(공개 사이트)에서 바로 더빙 서버를 부르면 CORS·로컬 네트워크 접근 제한에 걸린다.
// 확장 서비스 워커가 대신 불러 준다(host_permissions 로 허용된 주소만).
// 서버는 이 PC(127.0.0.1)이거나, Tailscale 로 이어진 데스크톱(설정 화면 또는 server.json)이다.
// 그리고 사이드 패널(더빙 창)을 열고, 탭마다 지금 보고 있는 영상·더빙 작업을 기억해 패널에 알려 준다.
// 더빙이 끝나면 서버의 결과 재생 화면(/play/…)을 새 탭으로 연다. 자막 켬/끔은 열린 결과 탭에도 바로 반영한다.
importScripts('settings.js');

// 툴바의 확장 아이콘을 눌러도 사이드 패널이 열리게
chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(() => {});

async function rawApi(msg) {
  const { server } = await ksdSettings();
  try {
    const r = await fetch(server + msg.path, {
      method: msg.method || 'GET',
      headers: { 'Content-Type': 'application/json', 'X-Dubapp': '1' },
      body: msg.body ? JSON.stringify(msg.body) : undefined,
      cache: 'no-store',
      // 노트북이 잠들었다 깨거나 와이파이가 바뀌는 순간 연결이 오래 매달리면 차례(serial)가 막히므로
      signal: AbortSignal.timeout(15000),
    });
    const data = await r.json().catch(() => ({}));
    return { ok: r.ok, status: r.status, data, server };
  } catch (e) {
    return { ok: false, status: 0, error: String(e), server };
  }
}

// 영상 탭의 요청은 여기를 거치므로, 응답에 보이는 작업 상태로 '끝날 때까지 지켜볼 작업'을 고친다
async function callApi(msg, nearTab) {
  const resp = await rawApi(msg);
  if (resp.ok) serial(() => trackState(resp.data, nearTab));
  return resp;
}

// 저장소를 읽고 고쳐 쓰는 일(지켜볼 작업·연 결과)을 하나씩 차례로
let chain = Promise.resolve();
function serial(fn) {
  chain = chain.then(fn).catch(() => {});
  return chain;
}

// 결과 재생 화면 주소인지(지금 설정된 서버의 /play/<작업>/<결과 파일>?t=…)
async function playUrlOk(url) {
  const { server } = await ksdSettings();
  return typeof url === 'string'
    && url.startsWith(`${server}/play/`)
    && /\/play\/[A-Za-z0-9_.-]+\/result(_ls)?\.mp4\?t=[A-Za-z0-9_-]+$/.test(url);
}

// url 은 playUrlOk 를 지난 주소. 자막을 켜 두었으면 자막을 켠 화면으로 연다(서버가 &sub=1 을 보고 자막을 기본으로 켬)
async function openPlayTab(url, nearTab) {
  if ((await ksdSettings()).subs) url += '&sub=1';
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

// 끝난 더빙을 새 탭으로. 대화창·영상 탭·지켜보기가 모두 '끝남'을 알릴 수 있으므로 한 결과(작업·입모양·만든 시각)에 한 번만 연다.
// 탭을 실제로 연 뒤에야 '열었음'을 남긴다. 돌려주는 값: 'opened' | 'skipped'(끔·이미 엶·주소 거절) | 'failed'(탭을 못 엶)
async function openDone(st, nearTab) {
  const { autoOpen } = await ksdSettings();
  if (!autoOpen || !(await playUrlOk(st.play_url))) return 'skipped';
  const key = `opened:${st.job_id}:${st.lipsync ? 1 : 0}:${st.finished || 0}`;
  if ((await chrome.storage.session.get(key))[key]) return 'skipped';
  if (!(await openPlayTab(st.play_url, nearTab))) return 'failed';
  await chrome.storage.session.set({ [key]: Date.now() });
  return 'opened';
}

// 지켜보기 목록에서 빼기. 탭을 못 열었으면 남겨 두어 다음 확인 때 다시 연다
async function unwatch(key) {
  const { watch = {} } = await chrome.storage.session.get('watch');
  if (!watch[key]) return;
  delete watch[key];
  await chrome.storage.session.set({ watch });
}

// ------------------------------------------------------------ 끝날 때까지 지켜보기
// 영상 탭이나 대화창이 그 작업을 보고 있을 때는 그쪽이 바로 알린다. 그런데 기다리는 동안 다른 영상으로 넘어가거나
// 대화창을 닫으면 아무도 확인하지 않으므로, 진행 중으로 보인 작업은 여기서 30초마다 직접 확인한다.
const WATCH_ALARM = 'ksd-watch';
const WATCH_MAX_MS = 12 * 3600 * 1000;
const watchKey = (jobId, lipsync) => `${jobId}:${lipsync ? 1 : 0}`;
const validJobId = (id) => typeof id === 'string' && /^[A-Za-z0-9_.-]{1,120}$/.test(id);

async function addWatch(jobId, lipsync) {
  if (!validJobId(jobId)) return;
  const { watch = {} } = await chrome.storage.session.get('watch');
  const key = watchKey(jobId, lipsync);
  if (!watch[key]) {
    watch[key] = { job_id: jobId, lipsync: !!lipsync, since: Date.now() };
    await chrome.storage.session.set({ watch });
  }
  if (!(await chrome.alarms.get(WATCH_ALARM))) await chrome.alarms.create(WATCH_ALARM, { periodInMinutes: 0.5 });
}

// 지켜보던 작업이 진행 중이 아니게 됨: 완료면 새 탭, 아니면(대본 대기·멈춤·취소) 지켜보기만 끝낸다
async function settleWatch(st, nearTab) {
  const { watch = {} } = await chrome.storage.session.get('watch');
  const key = watchKey(st.job_id, st.lipsync);
  if (!watch[key]) return;
  if (st.state === 'done' && !st.play_url) return;  // 결과 주소가 없는 요약 응답(시작 전 대화 목록): 판단을 미룬다
  if (st.state === 'done' && (await openDone(st, nearTab)) === 'failed') return;
  await unwatch(key);
}

async function trackState(d, nearTab) {
  for (const st of Array.isArray(d?.jobs) ? d.jobs : [d]) {
    if (!st || !validJobId(st.job_id) || typeof st.state !== 'string') continue;
    if (st.state === 'running' || st.state === 'queued') await addWatch(st.job_id, st.lipsync);
    else await settleWatch(st, nearTab);
  }
}

async function checkWatched() {
  const { watch = {} } = await chrome.storage.session.get('watch');
  for (const w of Object.values(watch)) {
    if (Date.now() - w.since > WATCH_MAX_MS) {
      await settleWatch({ job_id: w.job_id, lipsync: w.lipsync, state: 'expired' });
      continue;
    }
    const r = await rawApi({ path: `/api/jobs/${w.job_id}?lipsync=${w.lipsync ? 1 : 0}` });
    if (r.ok && r.data?.state && r.data.state !== 'running' && r.data.state !== 'queued') {
      await settleWatch({ ...r.data, job_id: w.job_id, lipsync: w.lipsync });
    }
  }
  const left = (await chrome.storage.session.get('watch')).watch || {};
  if (!Object.keys(left).length) await chrome.alarms.clear(WATCH_ALARM);
}

let checkQueued = false;  // 이미 차례에 있으면 또 넣지 않는다(서버가 늦을 때 30초마다 쌓이지 않게)
chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name !== WATCH_ALARM || checkQueued) return;
  checkQueued = true;
  serial(async () => {
    try { await checkWatched(); } finally { checkQueued = false; }
  });
});

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || typeof msg.type !== 'string') return false;
  const tabId = sender.tab?.id;

  if (msg.type === 'ksd-api') {
    if (typeof msg.path !== 'string' || !msg.path.startsWith('/api/')) return false;
    callApi(msg, sender.tab).then(sendResponse);
    return true; // 비동기 응답
  }

  if (msg.type === 'ksd-done' && validJobId(msg.job_id)) {
    serial(async () => {
      if ((await openDone(msg, sender.tab)) !== 'failed') await unwatch(watchKey(msg.job_id, msg.lipsync));
    });
    return false;
  }

  if (msg.type === 'ksd-watch' && validJobId(msg.job_id)) {  // 사이드 패널이 진행 중인 작업을 봤음(패널은 서버를 직접 부른다)
    serial(() => addWatch(msg.job_id, msg.lipsync));
    return false;
  }

  if (msg.type === 'ksd-open-tab') {  // 사이드 패널의 '새 탭'
    playUrlOk(msg.url).then((ok) => (ok ? openPlayTab(msg.url, sender.tab) : false))
      .then((opened) => sendResponse({ ok: !!opened }))
      .catch((e) => sendResponse({ ok: false, error: String(e) }));
    return true;
  }

  if (msg.type === 'ksd-current' && tabId != null) {
    // 유튜브 탭이 지금 보여 주는 더빙 작업(없으면 null). 사이드 패널이 이걸 보고 대본을 띄운다.
    if (msg.job) {
      const job = { ...msg.job, tabId, at: Date.now() };
      chrome.storage.session.set({ [`tab_${tabId}`]: job, last: job });
    } else {
      // 영상 탭인데 지금 영상에는 더빙 작업이 없음. 이 탭의 옛 작업을 '마지막 작업'으로도 남기지 않는다.
      const key = `tab_${tabId}`;
      // 영상 id·제목은 남겨 둔다: 사이드 패널이 이 영상의 '시작 전 대화'를 연다
      // 유튜브(일반·쇼츠)는 11자 id
      const vid = typeof msg.vid === 'string' && /^[A-Za-z0-9_-]{11}$/.test(msg.vid) ? msg.vid : null;
      chrome.storage.session.set({ [key]: { none: true, tabId, vid, title: String(msg.title || '').slice(0, 200) } })
        .then(() => chrome.storage.session.get(['last', key]))
        .then((all) => {
          // 그사이 이 탭이 새 작업을 보고했으면(탭 항목이 작업으로 바뀜) 지우지 않는다
          if (all[key]?.none && all.last?.tabId === tabId) chrome.storage.session.remove('last');
        });
    }
    return false;
  }

  if (msg.type === 'ksd-open-panel' && tabId != null) {
    // 사용자가 버튼을 누른 흐름 안에서만 열 수 있다
    chrome.sidePanel.open({ tabId })
      .then(() => sendResponse({ ok: true }))
      .catch((e) => sendResponse({ ok: false, error: String(e) }));
    return true;
  }
  return false;
});

chrome.tabs.onRemoved.addListener((tabId) => {
  chrome.storage.session.remove(`tab_${tabId}`);
  // 닫힌 탭의 작업은 대화·반영만 되고 영상 이동은 안 되므로 탭 연결만 끊어 둔다
  chrome.storage.session.get('last').then(({ last }) => {
    if (last?.tabId === tabId) chrome.storage.session.set({ last: { ...last, tabId: null } });
  });
});

// 자막 켬/끔: 이미 열린 결과 탭(서버의 /play/…)의 자막도 바로 바꾼다. 영상 위 재생 화면은 스스로 저장소를 보고 따른다.
async function applySubsToPlayTabs(on) {
  const { server } = await ksdSettings();
  for (const t of await chrome.tabs.query({})) {
    if (!t.url?.startsWith(`${server}/play/`)) continue;  // 서버 주소 권한이 있는 탭만 주소가 보인다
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

// 서버를 바꾸면 이전 서버의 작업 기억(탭별 작업·마지막 작업·지켜보던 작업)은 버린다: 새 서버에는 그 작업이 없다.
// 열려 있는 영상 탭에는 새 서버 기준으로 다시 붙으라고 알린다(우리 확장이 없는 탭은 응답이 없어 그냥 넘어감).
chrome.storage.onChanged.addListener((changes, area) => {
  if (area !== 'local' || !changes.server) return;
  serial(async () => {
    await chrome.storage.session.clear();
    await chrome.alarms.clear(WATCH_ALARM);
    for (const t of await chrome.tabs.query({})) {
      chrome.tabs.sendMessage(t.id, { type: 'ksd-reattach' }).catch(() => {});
    }
  });
});
