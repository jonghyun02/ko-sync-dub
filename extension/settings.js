// 더빙 서버 주소, '끝나면 새 탭으로 열기', 자막 켬/끔(사이드 패널의 '자막' 버튼) 설정.
// 서비스 워커·사이드 패널·결과 재생 화면·설정 화면이 같이 씁니다.
// 서버 주소: 설정 화면에서 바꾼 값 → 이 확장에 들어 있는 server.json(데스크톱 서버의 /extension.zip 으로 받은 경우) → 이 PC.
const KSD_LOCAL_SERVER = 'http://127.0.0.1:8765';

// 'desktop', 'desktop:8765', '100.101.102.103', 'http://desktop.tail1234.ts.net:8765/' → 'http://…:8765' 꼴. 못 알아보면 null.
function ksdNormServer(text) {
  let s = String(text || '').trim();
  if (!s) return null;
  if (/^\d{1,5}$/.test(s)) s = `127.0.0.1:${s}`;
  const hasScheme = /^[a-z][a-z0-9+.-]*:\/\//i.test(s);
  if (!hasScheme) s = `http://${s}`;
  let u;
  try { u = new URL(s); } catch (e) { return null; }
  if (u.protocol !== 'http:' && u.protocol !== 'https:') return null;
  if (u.username || u.password || !u.hostname) return null;
  // 스킴·포트가 모두 생략된 호스트('desktop', '127.0.0.1')는 기본 포트(8765)로 보정.
  // 'http://127.0.0.1' 은 URL.origin 이 80 포트를 생략한 정규 형태이므로 재파싱 시 80 포트를 유지합니다(멱등성 보장).
  const hostPart = s.replace(/^[a-z]+:\/\//i, '').split(/[/?#\\]/)[0];
  if (!hasScheme && !u.port && !/:\d+$/.test(hostPart)) u.port = '8765';
  const port = u.port ? Number(u.port) : (u.protocol === 'https:' ? 443 : 80);
  if (!Number.isInteger(port) || port < 1 || port > 65535) return null;
  return u.origin;
}

const ksdIsLocal = (server) => /^http:\/\/(127\.0\.0\.1|localhost|\[::1\]):\d+$/.test(server);

let ksdPackaged;  // server.json 은 확장 안의 파일이라 한 번만 읽습니다
async function ksdPackagedServer() {
  if (ksdPackaged === undefined) {
    ksdPackaged = null;
    try {
      const r = await fetch(chrome.runtime.getURL('server.json'), { cache: 'no-store' });
      if (r.ok) ksdPackaged = ksdNormServer((await r.json()).server);
    } catch (e) { /* 없으면 이 PC */ }
  }
  return ksdPackaged;
}

async function ksdSettings() {
  const s = await chrome.storage.local.get(['server', 'autoOpen', 'subs']);
  const server = ksdNormServer(s.server) || (await ksdPackagedServer()) || KSD_LOCAL_SERVER;
  return { server, autoOpen: s.autoOpen !== false, subs: s.subs === true };
}
