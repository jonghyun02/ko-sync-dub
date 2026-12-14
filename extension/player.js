// 유튜브 플레이어 위에 덮는 더빙 결과 재생 화면(확장 페이지라 더빙 서버 영상을 불러올 수 있다).
// 더빙 서버는 이 PC(127.0.0.1) 또는 Tailscale 로 이어진 데스크톱(settings.js).
// 결과 주소(비밀 값 ?t= 포함)는 이 화면의 주소가 아니라, 뜬 뒤 부모 페이지의 확장 스크립트가 메시지로 보내 준다
// (iframe 주소는 페이지 스크립트가 DOM 에서 읽을 수 있으므로).
// 한국어 자막은 서버가 대본으로 만든 WebVTT 를 받아 붙이고, 사이드 패널의 '자막' 버튼(저장소 subs)을 바로 따른다.
const params = new URLSearchParams(location.search);
const PARENTS = new Set(['https://www.youtube.com']);
const PATH_RE = /^\/media\/[A-Za-z0-9_.-]+\/result(_ls)?\.mp4\?t=[A-Za-z0-9_-]+$/;
const video = document.getElementById('v');
const err = document.getElementById('err');
let gotSrc = false;

document.getElementById('t').textContent = params.get('title') || '';

function showErr(text) {
  err.hidden = false;
  err.textContent = text;
}

async function setSrc(src) {
  const { server } = await ksdSettings();
  if (!src.startsWith(server) || !PATH_RE.test(src.slice(server.length))) {
    showErr('결과 영상 주소가 올바르지 않습니다.');
    return;
  }
  gotSrc = true;
  err.hidden = true;
  video.src = src;
  document.getElementById('nt').href = src.replace('/media/', '/play/');
  loadSubs(src);
}

// ------------------------------------------------------------ 자막
const track = document.getElementById('sub');

function showSubs(on) {
  track.track.mode = on ? 'showing' : 'hidden';
}

// 결과 영상 …/media/<작업>/result(_ls).mp4?t=… → 같은 작업의 자막 …/media/<작업>/subs.vtt?t=…
// 다른 출처의 <track> 은 막히므로 받아서 이 화면 안의 blob 주소로 붙인다.
async function loadSubs(src) {
  try {
    const r = await fetch(src.replace(/\/result(_ls)?\.mp4\?/, '/subs.vtt?'), { cache: 'no-store' });
    if (!r.ok) return;  // 대본이 없으면 자막 없이 재생
    track.src = URL.createObjectURL(new Blob([await r.text()], { type: 'text/vtt' }));
    showSubs((await ksdSettings()).subs);
  } catch (e) { /* 자막 없이 재생 */ }
}

chrome.storage.onChanged.addListener((changes, area) => {
  if (area === 'local' && changes.subs) showSubs(changes.subs.newValue === true);
});

// 주소가 오지 않으면(확장이 다시 로드된 옛 페이지 등) 안내
setTimeout(() => { if (!gotSrc) showErr('결과 영상 주소를 받지 못했습니다. 이 화면을 닫고 페이지를 새로고침한 뒤 다시 여세요.'); }, 5000);

video.addEventListener('error', () => {
  if (!video.getAttribute('src')) return;
  showErr('결과 영상을 불러오지 못했습니다. 더빙 서버가 켜져 있는지 확인하세요. 서버를 다시 켰다면 이 화면을 닫고 더빙 버튼에서 다시 여세요.');
});

function close() {
  video.pause();
  window.parent.postMessage({ type: 'ksd-close' }, '*');
}
document.getElementById('x').addEventListener('click', close);
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') close();
});

// 부모(유튜브 페이지)의 확장 스크립트가 보내는 것: 결과 주소, 사이드 패널에서 누른 대본 줄 위치
window.addEventListener('message', (e) => {
  if (!PARENTS.has(e.origin) || e.source !== window.parent) return;
  if (e.data?.type === 'ksd-src' && typeof e.data.src === 'string') {
    setSrc(e.data.src);
  } else if (e.data?.type === 'ksd-seek' && typeof e.data.t === 'number') {
    video.currentTime = Math.max(0, e.data.t);
    video.play().catch(() => {});
  }
});
