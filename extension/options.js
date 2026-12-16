// 더빙 서버 주소(이 PC / Tailscale 데스크톱)와 '끝나면 새 탭으로 열기' 설정.
const $ = (id) => document.getElementById(id);

function show(text, ok) {
  const el = $('status');
  el.hidden = false;
  el.className = ok ? 'ok' : 'bad';
  el.textContent = text;
}

async function fallbackServer() {
  return (await ksdPackagedServer()) || KSD_LOCAL_SERVER;
}

async function init() {
  const s = await chrome.storage.local.get(['server', 'autoOpen']);
  $('fallback').textContent = await fallbackServer();
  $('server').value = s.server || '';
  $('autoOpen').checked = s.autoOpen !== false;
}

let activeTestCtrl = null;
let testSeq = 0;

async function test(server) {
  if (activeTestCtrl) activeTestCtrl.abort();
  const seq = ++testSeq;
  const ctrl = new AbortController();
  activeTestCtrl = ctrl;
  show(`${server} 에 연결하는 중…`, true);
  const timer = setTimeout(() => ctrl.abort(), 8000);
  try {
    const r = await fetch(`${server}/api/health`, { cache: 'no-store', signal: ctrl.signal });
    if (seq !== testSeq) return;
    const d = await r.json().catch(() => null);
    if (seq !== testSeq) return;
    if (!r.ok) return show(`연결은 됐지만 서버가 거절했어요 (${r.status}): ${d?.error || ''}`, false);
    if (!d || d.ok !== true || !Array.isArray(d.queue)) {
      return show(`${server} 에서 더빙 서버가 아닌 다른 서버가 응답했어요.\n서버 주소와 포트를 확인해 주세요.`, false);
    }
    const busy = d.current ? `지금 작업 중: ${d.current[0]}` : '지금 돌고 있는 작업 없음';
    const ts = d.tailscale?.running ? `\nTailscale: ${d.tailscale.name || ''} (${d.tailscale.login || ''})` : '';
    show(`연결됐어요: ${d.name || server}\n${busy}, 기다리는 작업 ${d.queue.length}개${ts}`, true);
  } catch (e) {
    if (seq !== testSeq) return;
    if (ksdIsLocal(server)) {
      show(`${server} 에 닿지 않아요.\n저장소 폴더에서 docker compose up -d 로 더빙 서버를 켰는지,\n`
        + '.env 의 DUB_PORT 와 이 주소의 포트가 같은지 확인해 주세요.', false);
    } else {
      show(`${server} 에 닿지 않아요.\n· 데스크톱에서 더빙 서버가 켜져 있는지\n· 두 기기 모두 Tailscale 이 연결돼 있는지(같은 계정)\n`
        + '· 주소가 서버 로그에 나온 Tailscale 이름·주소와 같은지\n확인해 주세요.', false);
    }
  } finally {
    clearTimeout(timer);
    if (activeTestCtrl === ctrl) activeTestCtrl = null;
  }
}

async function ensurePermission(origin) {
  let granted = false;
  try { granted = await chrome.permissions.request({ origins: [`${origin}/*`] }); } catch (e) { /* 아래 안내 */ }
  return granted;
}

let busy = false;
function setBusy(on) {
  busy = on;
  for (const id of ['save', 'test', 'local']) $(id).disabled = on;
}

async function runAction(fn) {
  if (busy) return;
  setBusy(true);
  try {
    await fn();
  } finally {
    setBusy(false);
  }
}

$('save').addEventListener('click', () => runAction(async () => {
  const text = $('server').value.trim();
  const server = text ? ksdNormServer(text) : null;
  if (text && !server) return show('주소를 알아볼 수 없어요. 예: ko-sync-dub, 100.101.102.103, http://ko-sync-dub:8765', false);
  const target = server || (await fallbackServer());
  // 기본 주소(이 PC·server.json)라도 사용자가 크롬 확장 설정에서 권한을 껐을 수 있으므로 항상 확인·요청합니다
  if (!(await ensurePermission(target))) {
    return show(`${target} 를 부를 권한을 받지 못했어요. 크롬이 물을 때 '허용'을 눌러 주세요.`, false);
  }
  await chrome.storage.local.set({ server: server || '', autoOpen: $('autoOpen').checked });
  $('server').value = server || '';
  await test(target);
}));

$('test').addEventListener('click', () => runAction(async () => {
  const text = $('server').value.trim();
  const server = text ? ksdNormServer(text) : await fallbackServer();
  if (!server) return show('주소를 알아볼 수 없어요.', false);
  if (!(await chrome.permissions.contains({ origins: [`${server}/*`] }))) {
    return show(`${server} 를 부를 권한이 아직 없어요. '저장하고 연결 시험'을 누르면 크롬이 허용할지 묻습니다.`, false);
  }
  await test(server);
}));

$('local').addEventListener('click', () => runAction(async () => {
  if (!(await ensurePermission(KSD_LOCAL_SERVER))) {
    return show(`${KSD_LOCAL_SERVER} 를 부를 권한을 받지 못했어요. 크롬이 물을 때 '허용'을 눌러 주세요.`, false);
  }
  // 비워 두면 server.json(데스크톱)으로 가므로 이 PC 주소를 직접 저장합니다
  $('server').value = KSD_LOCAL_SERVER;
  await chrome.storage.local.set({ server: KSD_LOCAL_SERVER });
  await test(KSD_LOCAL_SERVER);
}));

$('server').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') {
    e.preventDefault();
    $('save').click();
  }
});

$('autoOpen').addEventListener('change', () => chrome.storage.local.set({ autoOpen: $('autoOpen').checked }));

init();
