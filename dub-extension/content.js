// 유튜브 영상 오른쪽 아래에 '한국어 더빙' 버튼을 붙인다. 누르면 크롬 사이드 패널(더빙 에이전트 대화창)이 열리고,
// 요구사항 받기부터 대본 다듬기, 만들기, 결과 보기까지 그 대화창에서 한다. 버튼은 진행 상태를 보여 준다.
// 유튜브는 Trusted Types 정책이라 innerHTML 을 쓰지 않고 요소를 직접 만든다.
(() => {
  if (window.__ksdLoaded) return;
  window.__ksdLoaded = true;

  const POLL_MS = 1500;
  const S = { vid: null, job: null, timer: null, result: null, overlay: null, tipTimer: null };
  let ui = null;

  // ------------------------------------------------------------ 도우미
  const h = (tag, props = {}, ...kids) => {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
      if (k === 'class') el.className = v;
      else if (k === 'text') el.textContent = v;
      else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
      else if (v === true) el.setAttribute(k, '');
      else if (v !== false && v != null) el.setAttribute(k, v);
    }
    for (const kid of kids.flat()) if (kid != null) el.append(kid);
    return el;
  };

  const micIcon = () => {
    const NS = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('width', '18');
    svg.setAttribute('height', '18');
    const p = document.createElementNS(NS, 'path');
    p.setAttribute('fill', 'currentColor');
    p.setAttribute('d', 'M12 14a3 3 0 0 0 3-3V5a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3zm5-3a5 5 0 0 1-10 0H5a7 7 0 0 0 6 6.92V21h2v-3.08A7 7 0 0 0 19 11h-2z');
    svg.append(p);
    return svg;
  };

  const fmt = (sec) => {
    sec = Math.max(0, Math.floor(sec || 0));
    const hh = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
    const mm = hh ? String(m).padStart(2, '0') : String(m);
    return (hh ? `${hh}:` : '') + `${mm}:${String(s).padStart(2, '0')}`;
  };
  const rangeText = (st) => `${fmt(st.start)}~${st.end ? fmt(st.end) : '끝'}`;

  const currentVid = () => (location.pathname === '/watch' ? new URLSearchParams(location.search).get('v') : null);
  const player = () => document.querySelector('#movie_player');
  const video = () => document.querySelector('#movie_player video');
  const videoTitle = () => (document.querySelector('#title h1')?.textContent || document.title.replace(/ - YouTube$/, '')).trim();

  function api(method, path, body) {
    return new Promise((resolve) => {
      try {
        chrome.runtime.sendMessage({ type: 'ksd-api', method, path, body }, (resp) => {
          if (chrome.runtime.lastError || !resp) {
            resolve({ ok: false, status: 0, error: chrome.runtime.lastError?.message || '응답 없음' });
          } else resolve(resp);
        });
      } catch (e) {
        resolve({ ok: false, status: 0, error: '확장 프로그램이 다시 로드됐습니다. 페이지를 새로고침하세요.' });
      }
    });
  }

  // ------------------------------------------------------------ 버튼
  function buildUI() {
    const u = {};
    u.btnLabel = h('span', { text: '한국어 더빙' });
    u.btn = h('button', { class: 'ksd-btn', title: '더빙 에이전트와 대화하며 이 영상을 한국어로 더빙', onclick: openChatPanel },
      micIcon(), u.btnLabel);
    u.tip = h('div', { class: 'ksd-tip', hidden: true });
    u.root = h('div', { class: 'ksd-root' }, u.tip, u.btn);
    // 버튼 조작이 유튜브 플레이어(재생/정지, 단축키)로 새지 않게
    for (const ev of ['click', 'dblclick', 'mousedown', 'mouseup', 'pointerdown', 'pointerup',
      'keydown', 'keyup', 'keypress', 'wheel', 'contextmenu']) {
      u.root.addEventListener(ev, (e) => e.stopPropagation());
    }
    return u;
  }

  function showTip(text) {
    ui.tip.textContent = text;
    ui.tip.hidden = false;
    clearTimeout(S.tipTimer);
    S.tipTimer = setTimeout(() => { ui.tip.hidden = true; }, 8000);
  }

  function setBtn(st) {
    ui.btn.classList.remove('is-busy', 'is-done', 'is-error', 'is-script');
    const state = st?.state;
    if (state === 'running' || state === 'queued') {
      ui.btn.classList.add('is-busy');
      const pct = state === 'queued' ? null : Math.round(st.percent || 0);
      const making = (st.stages || []).some((s) => s.key === 'tts' && s.status !== 'pending');
      ui.btnLabel.textContent = pct == null ? '더빙 대기 중' : `${making ? '더빙 만드는 중' : '대본 만드는 중'} ${pct}%`;
    } else if (state === 'script') {
      ui.btn.classList.add('is-script');
      ui.btnLabel.textContent = '대본 확인';
    } else if (state === 'done') {
      ui.btn.classList.add('is-done');
      ui.btnLabel.textContent = '더빙 완료';
    } else if (state === 'error') {
      ui.btn.classList.add('is-error');
      ui.btnLabel.textContent = '더빙 멈춤';
    } else {
      ui.btnLabel.textContent = '한국어 더빙';
    }
  }

  // ------------------------------------------------------------ 사이드 패널(대화창)과 연결
  function reportCurrent(job) {
    try {
      chrome.runtime.sendMessage({ type: 'ksd-current', job, vid: S.vid, title: S.vid ? videoTitle() : '' });
    } catch (e) { /* 확장이 다시 로드된 뒤의 옛 페이지 */ }
  }

  function openChatPanel() {
    reportCurrent(S.job ? { ...S.job } : null);
    try {
      // 사용자가 누른 흐름 안에서만 열 수 있으므로 기다리지 않고 바로 보낸다
      chrome.runtime.sendMessage({ type: 'ksd-open-panel' }, (resp) => {
        if (chrome.runtime.lastError || !resp?.ok) {
          showTip('대화창을 열지 못했어요. 크롬 오른쪽 위 확장 아이콘(퍼즐 모양)에서 이 확장을 누르면 열립니다.');
        }
      });
    } catch (e) {
      showTip('확장 프로그램이 다시 로드됐습니다. 페이지를 새로고침하세요.');
    }
  }

  function videoInfo() {
    const v = video();
    const ad = !!player()?.classList.contains('ad-showing');  // 광고는 같은 <video> 에서 재생되므로 시간·길이가 본 영상 것이 아님
    const dur = v?.duration;
    return {
      vid: S.vid,
      title: videoTitle(),
      current_time: ad ? null : Math.floor(v?.currentTime || 0),
      duration: ad || !Number.isFinite(dur) ? null : Math.floor(dur),
      is_live: dur === Infinity,
      ad,
    };
  }

  // ------------------------------------------------------------ 작업 따라가기(버튼 상태)
  function attach(st) {
    // 영상 id 는 작업 id 앞 11자(현재 페이지가 아니라 작업 기준)
    S.job = { id: st.job_id, lipsync: st.lipsync, start: st.start, end: st.end, vid: st.job_id.slice(0, 11) };
    reportCurrent({ ...S.job, title: st.title || '' });
    update(st);
    if (st.state === 'running' || st.state === 'queued') startPoll();
    else stopPoll();
  }

  function update(st) {
    setBtn(st);
    if (st.state === 'done') {
      const head = `${st.title ? st.title + ' · ' : ''}${rangeText(st)} · 입모양 ${st.lipsync ? 'O' : 'X'}`;
      S.result = { url: st.result_url, title: head };
    }
    if (st.state !== 'running' && st.state !== 'queued') stopPoll();
  }

  // 응답을 받은 뒤에 다음 확인을 건다(요청이 겹쳐 늦게 온 '진행 중'이 '완료'를 덮지 않게)
  function startPoll() {
    stopPoll();
    const job = S.job;
    const token = {};
    S.timer = token;
    const tick = async () => {
      if (S.timer !== token || S.job !== job) return;
      const r = await api('GET', `/api/jobs/${job.id}?lipsync=${job.lipsync ? 1 : 0}`);
      if (S.timer !== token || S.job !== job) return;
      if (r.ok) update(r.data);
      if (S.timer === token) token.id = setTimeout(tick, POLL_MS);
    };
    token.id = setTimeout(tick, POLL_MS);
  }

  function stopPoll() {
    if (S.timer?.id) clearTimeout(S.timer.id);
    S.timer = null;
  }

  async function attachById(jobId, lipsync) {
    const r = await api('GET', `/api/jobs/${jobId}?lipsync=${lipsync ? 1 : 0}`);
    if (r.ok && S.vid === jobId.slice(0, 11)) attach(r.data);
    return r.ok ? r.data : null;
  }

  // 사이드 패널이 보내는 요청: 영상 정보, 대본 줄 위치로 가기, 결과 보기, 새로 시작하거나 다시 만든 작업 따라가기
  chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
    if (sender.id !== chrome.runtime.id || !msg) return false;
    if (msg.type === 'ksd-video-info') {
      sendResponse(S.vid && msg.vid === S.vid ? videoInfo() : null);
      return false;
    }
    if (typeof msg.job_id !== 'string') return false;
    // 패널이 보고 있는 작업이 지금 영상의 것이 아니면(다른 영상으로 옮긴 뒤) 무시한다
    if (msg.job_id.slice(0, 11) !== S.vid) return false;
    if (msg.type === 'ksd-seek' && typeof msg.t === 'number') {
      if (S.overlay && S.job?.id === msg.job_id) {
        S.overlay.contentWindow.postMessage({ type: 'ksd-seek', t: msg.t - (S.job?.start || 0) }, '*');
      } else {
        if (S.overlay) closeOverlay();  // 다른 구간의 결과가 떠 있으면 닫고 원본에서 이동
        const v = video();
        if (v) v.currentTime = msg.t;
      }
    } else if (msg.type === 'ksd-close-overlay') {
      closeOverlay();
    } else if (msg.type === 'ksd-open-result') {
      attachById(msg.job_id, msg.lipsync).then((st) => {
        if (st?.state === 'done') openOverlay();
      });
    } else if (msg.type === 'ksd-attach') {
      attachById(msg.job_id, msg.lipsync);
    } else if (msg.type === 'ksd-detach') {  // 패널에서 '새 구간'을 시작: 버튼을 처음 상태로
      if (S.job?.id === msg.job_id) {
        S.job = null;
        stopPoll();
        setBtn(null);
        reportCurrent(null);
      }
    }
    return false;
  });

  // ------------------------------------------------------------ 결과 재생(플레이어 위에 덮기)
  // 결과 주소에는 서버를 켤 때마다 바뀌는 값(?t=)이 붙으므로 열기 전에 새로 받는다.
  async function refreshResult() {
    const job = S.job;
    if (!job) return false;
    const r = await api('GET', `/api/jobs/${job.id}?lipsync=${job.lipsync ? 1 : 0}`);
    if (S.job !== job || !r.ok || r.data.state !== 'done') return false;
    update(r.data);
    return true;
  }

  async function openOverlay() {
    await refreshResult();  // 서버가 꺼져 있으면 옛 주소로 열고, 재생 화면이 안내를 보여 준다
    const p = player();
    if (!p || !S.result?.url) return;
    closeOverlay();
    video()?.pause();
    const q = new URLSearchParams({ src: S.result.url, title: S.result.title });
    S.overlay = h('iframe', {
      class: 'ksd-overlay',
      src: chrome.runtime.getURL('player.html') + '?' + q.toString(),
      allow: 'autoplay; fullscreen',
    });
    p.append(S.overlay);
  }

  function closeOverlay() {
    S.overlay?.remove();
    S.overlay = null;
  }

  window.addEventListener('message', (e) => {
    if (S.overlay && e.source === S.overlay.contentWindow && e.data?.type === 'ksd-close') closeOverlay();
  });

  // ------------------------------------------------------------ 붙이기(유튜브는 페이지 이동 없이 영상이 바뀜)
  async function onVideoChange(vid) {
    S.vid = vid;
    S.job = null;
    S.result = null;
    stopPoll();
    closeOverlay();
    setBtn(null);
    reportCurrent(null);
    // 이 영상에 돌고 있는 작업이 있으면 버튼에 진행률을 보여 주고 대화창도 그 작업으로
    const r = await api('GET', `/api/videos/${vid}`);
    if (!r.ok || S.vid !== vid) return;
    const jobs = r.data.jobs || [];
    const live = jobs.find((j) => j.state === 'running' || j.state === 'queued') || jobs.find((j) => j.state === 'script');
    if (live) attach(live);
  }

  function mount() {
    const vid = currentVid();
    const p = player();
    if (!vid || !p) {
      if (ui?.root.isConnected) ui.root.remove();
      closeOverlay();
      if (!vid && S.vid) {  // 영상이 아닌 페이지(홈 등)로 옮김: 대화창이 옛 작업을 붙들지 않게
        S.vid = null;
        S.job = null;
        stopPoll();
        reportCurrent(null);
      }
      return;
    }
    if (!ui) ui = buildUI();
    if (ui.root.parentElement !== p) p.append(ui.root);
    if (vid !== S.vid) onVideoChange(vid);
  }

  document.addEventListener('yt-navigate-finish', mount);
  setInterval(mount, 1000);
  mount();
})();
