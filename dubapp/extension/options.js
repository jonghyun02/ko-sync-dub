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

async function test(server) {
  show(`${server} 에 연결하는 중…`, true);
  try {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 8000);
    const r = await fetch(`${server}/api/health`, { cache: 'no-store', signal: ctrl.signal });
    clearTimeout(timer);
    const d = await r.json().catch(() => ({}));
    if (!r.ok) return show(`연결은 됐지만 서버가 거절했어요 (${r.status}): ${d.error || ''}`, false);
    const busy = d.current ? `지금 작업 중: ${d.current[0]}` : '지금 돌고 있는 작업 없음';
    const ts = d.tailscale?.running ? `\nTailscale: ${d.tailscale.name || ''} (${d.tailscale.login || ''})` : '';
    show(`연결됐어요: ${d.name || server}\n${busy}, 기다리는 작업 ${(d.queue || []).length}개${ts}`, true);
  } catch (e) {
    show(`${server} 에 닿지 않아요.\n· 데스크톱에서 start_server.cmd 가 켜져 있는지\n· 두 기기 모두 Tailscale 이 연결돼 있는지(같은 계정)\n`
      + '· 데스크톱 방화벽이 막고 있지 않은지(dubapp\\tailscale_firewall.cmd)\n확인해 주세요.', false);
  }
}

$('save').addEventListener('click', async () => {
  const text = $('server').value.trim();
  const server = text ? ksdNormServer(text) : null;
  if (text && !server) return show('주소를 알아볼 수 없어요. 예: desktop, 100.101.102.103, http://desktop:8765', false);
  if (server) {
    // 그 서버를 부를 권한. 버튼을 누른 흐름 안에서만 물을 수 있어서 다른 일보다 먼저 부른다
    // (이미 있는 권한이면 묻지 않고 바로 허용됨. 비워 두면 쓰는 이 PC·server.json 주소는 매니페스트에 있다)
    let granted = false;
    try { granted = await chrome.permissions.request({ origins: [`${server}/*`] }); } catch (e) { /* 아래 안내 */ }
    if (!granted) return show(`${server} 를 부를 권한을 받지 못했어요. 크롬이 물을 때 '허용'을 눌러 주세요.`, false);
  }
  await chrome.storage.local.set({ server: server || '', autoOpen: $('autoOpen').checked });
  $('server').value = server || '';
  await test(server || (await fallbackServer()));
});

$('test').addEventListener('click', async () => {
  const text = $('server').value.trim();
  const server = text ? ksdNormServer(text) : await fallbackServer();
  if (!server) return show('주소를 알아볼 수 없어요.', false);
  if (!(await chrome.permissions.contains({ origins: [`${server}/*`] }))) {
    return show(`${server} 를 부를 권한이 아직 없어요. '저장하고 연결 시험'을 누르면 크롬이 허용할지 묻습니다.`, false);
  }
  await test(server);
});

$('local').addEventListener('click', async () => {
  $('server').value = KSD_LOCAL_SERVER;
  await chrome.storage.local.set({ server: KSD_LOCAL_SERVER });
  await test(KSD_LOCAL_SERVER);
});

$('autoOpen').addEventListener('change', () => chrome.storage.local.set({ autoOpen: $('autoOpen').checked }));

init();
