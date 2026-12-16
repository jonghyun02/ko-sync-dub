// 유튜브 플레이어 위에 덮는 더빙 결과 재생 화면(확장 페이지).
// 유튜브 메인월드 스크립트가 쿼리 문자열이나 postMessage 로 작업·제목·토큰을 위조하지 못하도록,
// URL 에는 서비스 워커가 발급한 1회용 토큰(?oid=…)만 받고 모든 작업 정보·결과 주소·자막은
// chrome.runtime.sendMessage(ksd-overlay-claim) 로 서비스 워커에서 직접 수령합니다(iframe LNA 우회 겸용).
const params = new URLSearchParams(location.search);
const JOB_ID_RE = /^[A-Za-z0-9_-]{11}_\d{1,7}-(?:\d{1,7}|end)$/;
const OID_RE = /^[a-f0-9]{32}$/;
const TOKEN_RE = /^[A-Za-z0-9_-]+$/;
const PARENT_ORIGIN = 'https://www.youtube.com';

const overlayId = params.get('oid') || '';

const video = document.getElementById('v');
const err = document.getElementById('err');
const nt = document.getElementById('nt');
const track = document.getElementById('sub');

let activeJobId = '';
let activeLipsync = true;
let activeTabId = null;
let playBaseUrl = null;
let lastBlobUrl = null;
let pendingSeek = null;
let earlySeek = null;

function showErr(text) {
  err.hidden = false;
  err.textContent = text;
}

function validMediaUrl(src, server, jobId, lipsync) {
  if (typeof src !== 'string') return null;
  let u;
  try { u = new URL(src); } catch (e) { return null; }
  const expectedPath = `/media/${jobId}/${lipsync ? 'result_ls.mp4' : 'result.mp4'}`;
  if (u.origin !== server || u.hash || u.pathname !== expectedPath) return null;
  const ts = u.searchParams.getAll('t');
  if (ts.length !== 1 || !TOKEN_RE.test(ts[0])) return null;
  for (const k of u.searchParams.keys()) {
    if (k !== 't') return null;
  }
  return u;
}

function updateNewTabHref(subs) {
  if (!playBaseUrl) return;
  const u = new URL(playBaseUrl);
  if (subs) u.searchParams.set('sub', '1');
  else u.searchParams.delete('sub');
  nt.href = u.href;
  nt.hidden = false;
}

function showSubs(on) {
  track.track.mode = on ? 'showing' : 'hidden';
}

function revokeSubs() {
  if (lastBlobUrl) {
    URL.revokeObjectURL(lastBlobUrl);
    lastBlobUrl = null;
  }
}

function attachSubs(vttText, subsOn) {
  track.removeAttribute('src');
  revokeSubs();
  if (typeof vttText !== 'string' || !vttText) return;
  const blobUrl = URL.createObjectURL(new Blob([vttText], { type: 'text/vtt' }));
  lastBlobUrl = blobUrl;
  track.src = blobUrl;
  showSubs(subsOn);
}

async function init() {
  if (!OID_RE.test(overlayId)) {
    showErr('결과 화면 요청 정보가 올바르지 않습니다.');
    return;
  }
  let resp = null;
  try {
    resp = await chrome.runtime.sendMessage({ type: 'ksd-overlay-claim', oid: overlayId });
  } catch (e) {
    showErr('확장 프로그램과 연결하지 못했습니다. 유튜브 페이지를 새로고침하세요.');
    return;
  }
  if (!resp?.ok) {
    showErr(resp?.error || '결과 화면을 열지 못했습니다.');
    return;
  }
  document.getElementById('t').textContent = resp.title || '';
  if (resp.error) {
    showErr(resp.error);
    return;
  }
  if (!JOB_ID_RE.test(String(resp.jobId || ''))) {
    showErr('결과 작업 정보가 올바르지 않습니다.');
    return;
  }
  const ls = Boolean(resp.lipsync);
  const u = validMediaUrl(resp.resultUrl, resp.server, resp.jobId, ls);
  if (!u) {
    showErr('결과 영상 주소가 올바르지 않습니다.');
    return;
  }
  activeJobId = resp.jobId;
  activeLipsync = ls;
  activeTabId = Number.isInteger(resp.tabId) ? resp.tabId : null;
  if (earlySeek) {
    const q = earlySeek;
    earlySeek = null;
    if (
      (activeTabId == null || q.tabId === activeTabId)
      && q.job_id === activeJobId
      && q.oid === overlayId
      && Boolean(q.lipsync) === activeLipsync
    ) {
      pendingSeek = q.t;
    }
  }
  err.hidden = true;
  video.src = u.href;
  const playUrl = new URL(u.href);
  playUrl.pathname = playUrl.pathname.replace(/^\/media\//, '/play/');
  playBaseUrl = playUrl.href;
  // 비동기 claim 도중 사용자가 자막 설정을 바꿨을 수 있으므로 최신 설정을 읽습니다
  const { subs } = await ksdSettings();
  updateNewTabHref(subs);
  attachSubs(resp.subsVtt, subs);
  window.focus();
}

video.addEventListener('loadedmetadata', () => {
  if (pendingSeek != null) {
    const t = pendingSeek;
    pendingSeek = null;
    video.currentTime = t;
    video.play().catch(() => {});
  }
});

chrome.storage.onChanged.addListener((changes, area) => {
  if (area === 'local' && changes.subs) {
    const on = changes.subs.newValue === true;
    showSubs(on);
    updateNewTabHref(on);
  }
});

video.addEventListener('error', () => {
  if (!video.getAttribute('src')) return;
  showErr('결과 영상을 불러오지 못했습니다. 더빙 서버가 켜져 있는지 확인하세요. 서버를 다시 켰다면 이 화면을 닫고 더빙 버튼에서 다시 여세요.');
});

function releaseMedia() {
  video.pause();
  video.removeAttribute('src');
  video.load();
  revokeSubs();
}

function closePlayer() {
  releaseMedia();
  if (window.parent && window.parent !== window) {
    window.parent.postMessage({ type: 'ksd-close' }, PARENT_ORIGIN);
  }
}
document.getElementById('x').addEventListener('click', closePlayer);
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') closePlayer();
});
window.addEventListener('pagehide', releaseMedia);

// 콘텐츠 스크립트가 확장 내부 메시지로 보내는 대본 줄 탐색(유튜브 메인월드 스크립트는 보낼 수 없음)
chrome.runtime.onMessage.addListener((msg, sender) => {
  if (sender.id !== chrome.runtime.id || msg?.type !== 'ksd-overlay-seek') return;
  if (!overlayId || msg.oid !== overlayId || !Number.isFinite(msg.t)) return;
  const target = Math.max(0, msg.t);
  if (!activeJobId) {
    earlySeek = {
      tabId: sender.tab?.id ?? null,
      job_id: msg.job_id,
      lipsync: !!msg.lipsync,
      oid: msg.oid,
      t: target,
    };
    return;
  }
  if (activeTabId != null && sender.tab?.id !== activeTabId) return;
  if (msg.job_id !== activeJobId || Boolean(msg.lipsync) !== activeLipsync) return;
  if (!video.getAttribute('src') || video.readyState < 1) {
    pendingSeek = target;
  } else {
    video.currentTime = target;
    video.play().catch(() => {});
  }
});

init();
