// 유튜브 플레이어 위에 덮는 더빙 결과 재생 화면(확장 페이지라 127.0.0.1 영상을 불러올 수 있다).
const params = new URLSearchParams(location.search);
const src = params.get('src') || '';
const video = document.getElementById('v');
const err = document.getElementById('err');

document.getElementById('t').textContent = params.get('title') || '';

if (/^http:\/\/127\.0\.0\.1:8765\/media\/[A-Za-z0-9_-]+\/result(_ls)?\.mp4\?t=[A-Za-z0-9_-]+$/.test(src)) {
  video.src = src;
  document.getElementById('nt').href = src.replace('/media/', '/play/');
} else {
  err.hidden = false;
  err.textContent = '결과 영상 주소가 올바르지 않습니다.';
}

video.addEventListener('error', () => {
  err.hidden = false;
  err.textContent = '결과 영상을 불러오지 못했습니다. 더빙 서버가 켜져 있는지 확인하세요. 서버를 다시 켰다면 이 화면을 닫고 더빙 버튼에서 다시 여세요.';
});

function close() {
  video.pause();
  window.parent.postMessage({ type: 'ksd-close' }, '*');
}
document.getElementById('x').addEventListener('click', close);
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') close();
});

// 사이드 패널에서 대본 줄을 누르면 그 위치로(부모인 유튜브 페이지가 전달)
window.addEventListener('message', (e) => {
  if (e.origin !== 'https://www.youtube.com' || e.data?.type !== 'ksd-seek' || typeof e.data.t !== 'number') return;
  video.currentTime = Math.max(0, e.data.t);
  video.play().catch(() => {});
});
