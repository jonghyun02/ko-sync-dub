// 더빙 서버 주소, '끝나면 새 탭으로 열기', 자막 켬/끔(사이드 패널의 '자막' 버튼) 설정.
// 서비스 워커·사이드 패널·결과 재생 화면·설정 화면이 같이 씁니다.
// 서버는 같은 PC 의 더빙 서버입니다. 주소는 .env 의 DUB_PORT 로 포트를 바꿨을 때만 설정 화면에서 고칩니다.
const KSD_LOCAL_SERVER = 'http://127.0.0.1:8765';

// '8770', '127.0.0.1:8770', 'http://localhost:8770/' → 'http://…:8770' 꼴. 이 PC 주소가 아니거나 못 알아보면 null.
function ksdNormServer(text) {
  let s = String(text || '').trim();
  if (!s) return null;
  if (/^\d{1,5}$/.test(s)) s = `127.0.0.1:${s}`;
  const hasScheme = /^[a-z][a-z0-9+.-]*:\/\//i.test(s);
  if (!hasScheme) s = `http://${s}`;
  let u;
  try { u = new URL(s); } catch (e) { return null; }
  if (u.protocol !== 'http:' || u.username || u.password) return null;
  if (!['127.0.0.1', 'localhost'].includes(u.hostname)) return null;
  // 스킴·포트가 모두 생략된 호스트('127.0.0.1', 'localhost')는 기본 포트(8765)로 보정.
  // 'http://127.0.0.1' 은 URL.origin 이 80 포트를 생략한 정규 형태이므로 재파싱 시 80 포트를 유지합니다(멱등성 보장).
  const hostPart = s.replace(/^[a-z]+:\/\//i, '').split(/[/?#\\]/)[0];
  if (!hasScheme && !u.port && !/:\d+$/.test(hostPart)) u.port = '8765';
  const port = u.port ? Number(u.port) : 80;
  if (!Number.isInteger(port) || port < 1 || port > 65535) return null;
  return u.origin;
}

async function ksdSettings() {
  const s = await chrome.storage.local.get(['server', 'autoOpen', 'subs']);
  const server = ksdNormServer(s.server) || KSD_LOCAL_SERVER;
  return { server, autoOpen: s.autoOpen !== false, subs: s.subs === true };
}
