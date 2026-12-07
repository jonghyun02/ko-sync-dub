// 유튜브·인스타그램 페이지(공개 사이트)에서 바로 127.0.0.1 을 부르면 CORS·로컬 네트워크 접근 제한에 걸린다.
// 확장 서비스 워커가 대신 불러 준다(host_permissions 로 허용된 주소만).
// 그리고 사이드 패널(더빙 에이전트 대화창)을 열고, 탭마다 지금 보고 있는 영상·더빙 작업을 기억해 패널에 알려 준다.
const SERVER = 'http://127.0.0.1:8765';

// 툴바의 확장 아이콘을 눌러도 사이드 패널이 열리게
chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(() => {});

async function callApi(msg) {
  try {
    const r = await fetch(SERVER + msg.path, {
      method: msg.method || 'GET',
      headers: { 'Content-Type': 'application/json', 'X-Dubapp': '1' },
      body: msg.body ? JSON.stringify(msg.body) : undefined,
      cache: 'no-store',
    });
    const data = await r.json().catch(() => ({}));
    return { ok: r.ok, status: r.status, data };
  } catch (e) {
    return { ok: false, status: 0, error: String(e) };
  }
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || typeof msg.type !== 'string') return false;
  const tabId = sender.tab?.id;

  if (msg.type === 'ksd-api') {
    if (typeof msg.path !== 'string' || !msg.path.startsWith('/api/')) return false;
    callApi(msg).then(sendResponse);
    return true; // 비동기 응답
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
      // 유튜브(일반·쇼츠)는 11자 id, 인스타그램 릴스는 'ig.<게시물 코드>'
      const vid = typeof msg.vid === 'string' && /^(?:[A-Za-z0-9_-]{11}|ig\.[A-Za-z0-9_-]{5,64})$/.test(msg.vid) ? msg.vid : null;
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
