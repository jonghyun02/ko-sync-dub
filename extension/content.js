// 유튜브 영상·쇼츠 오른쪽 아래에 '한국어 더빙' 버튼을 붙입니다. 누르면 크롬 사이드 패널(더빙 창)이 열리고,
// 그 창의 마이크로 더빙을 시작해 대본과 결과(영상 위, 새 탭, 자막)를 봅니다. 버튼은 진행 상태를 보여 줍니다.
// 유튜브는 Trusted Types 정책이라 innerHTML 을 쓰지 않고 요소를 직접 만듭니다.
// 버튼과 결과 화면은 플레이어(일반 #movie_player, 쇼츠 #shorts-player) 안에 넣습니다.
(() => {
  if (window.__ksdLoaded) return;
  window.__ksdLoaded = true;

  const POLL_MS = 1500;
  // kind: 'youtube' | 'shorts'. 영상 id 는 유튜브 11자 id
  const S = {
    vid: null, kind: null, job: null, timer: null, result: null, overlay: null,
    overlayId: '', overlayJobKey: '', pauseGuardVideo: null, pauseGuardFn: null,
    tipTimer: null, title: '', navSeq: 0, attachSeq: 0,
  };
  let mountTimer = null;
  const EXT_ORIGIN = new URL(chrome.runtime.getURL('')).origin;  // 결과 재생 화면(확장 페이지)에만 메시지를 보낼 때
  let ui = null;
  // 작업 id(<영상 id>_<시작>-<끝>)에서 영상 id. 영상 id 에도 '_' 가 들어가므로 앞에서 자르지 않고 뒤의 구간을 뗍니다
  const vidOf = (jobId) => String(jobId).replace(/_\d+-(?:\d+|end)$/, '');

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
    svg.setAttribute('width', '20');
    svg.setAttribute('height', '20');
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

  // 지금 주소의 영상: { vid, kind } 또는 null
  function currentPage() {
    if (location.pathname === '/watch') {
      const v = new URLSearchParams(location.search).get('v');
      return v && /^[A-Za-z0-9_-]{11}$/.test(v) ? { vid: v, kind: 'youtube' } : null;
    }
    const m = location.pathname.match(/^\/shorts\/([A-Za-z0-9_-]{11})(?:\/|$)/);
    return m ? { vid: m[1], kind: 'shorts' } : null;
  }

  // 버튼·결과 화면을 넣을 유튜브 플레이어. 쇼츠 페이지에도 숨은 #movie_player 가 있고 그 반대도 있어서 종류로 고릅니다.
  // 쇼츠는 #shorts-player 하나를 넘길 때마다 다음 영상 자리로 옮겨 씁니다.
  function playerFor(kind) {
    if (kind === 'youtube') return document.querySelector('#movie_player');
    if (kind === 'shorts') return document.querySelector('#shorts-player');
    return null;
  }
  const player = () => playerFor(S.kind);
  const video = () => player()?.querySelector('video');

  function videoTitle() {
    if (S.kind === 'youtube') {
      return (document.querySelector('#title h1')?.textContent || document.title.replace(/ - YouTube$/, '')).trim();
    }
    const shortTitle = document.querySelector('ytd-reel-video-renderer[is-active] h2')?.textContent;
    return (shortTitle || document.title.replace(/ - YouTube$/, '')).trim();  // 쇼츠
  }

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

  // ------------------------------------------------------------ 버튼(글자 없이 마이크만. 상태는 색과 마우스를 올리면 나오는 안내로)
  const OPEN_TIP = '한국어 더빙 창 열기';
  function buildUI() {
    const u = {};
    u.btn = h('button', { class: 'ksd-btn', title: OPEN_TIP, 'aria-label': OPEN_TIP, onclick: openChatPanel }, micIcon());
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
    ui.btn.classList.remove('is-busy', 'is-done', 'is-error');
    const state = st?.state;
    let tip = OPEN_TIP;
    if (state === 'running' || state === 'queued') {
      ui.btn.classList.add('is-busy');
      const pct = state === 'queued' ? null : Math.round(st.percent || 0);
      const making = (st.stages || []).some((s) => s.key === 'tts' && s.status !== 'pending');
      tip = pct == null ? '더빙 대기 중' : `${making ? '더빙 만드는 중' : '대본 만드는 중'} ${pct}%`;
    } else if (state === 'done') {
      ui.btn.classList.add('is-done');
      tip = '더빙 완료';
    } else if (state === 'error') {
      ui.btn.classList.add('is-error');
      tip = '더빙 멈춤';
    }
    ui.btn.title = tip;
    ui.btn.setAttribute('aria-label', tip);
  }

  // ------------------------------------------------------------ 사이드 패널(더빙 창)과 연결
  function reportCurrent(job) {
    S.title = S.vid ? videoTitle() : '';
    try {
      chrome.runtime.sendMessage({ type: 'ksd-current', job, vid: S.vid, title: S.title }).catch(() => {});
    } catch (e) { /* 확장이 다시 로드된 뒤의 옛 페이지 */ }
  }

  function openChatPanel() {
    mount();  // 누른 순간의 영상으로 맞춘 뒤 엽니다
    reportCurrent(S.job ? { ...S.job } : null);
    try {
      // 사용자가 누른 흐름 안에서만 열 수 있으므로 기다리지 않고 바로 보냅니다
      chrome.runtime.sendMessage({ type: 'ksd-open-panel' }, (resp) => {
        if (chrome.runtime.lastError || !resp?.ok) {
          showTip('더빙 창을 열지 못했어요. 크롬 오른쪽 위 확장 아이콘(퍼즐 모양)에서 이 확장을 누르면 열립니다.');
        }
      });
    } catch (e) {
      showTip('확장 프로그램이 다시 로드됐습니다. 페이지를 새로고침하세요.');
    }
  }

  function videoInfo() {
    const p = player();
    const v = video();
    const ad = !!p?.classList.contains('ad-showing');  // 광고는 같은 <video> 에서 재생되므로 시간·길이가 본 영상 것이 아님
    const dur = v?.duration;
    const liveBadge = p?.querySelector('.ytp-live-badge:not([disabled])');
    const liveBadgeVisible = !!liveBadge && liveBadge.offsetParent !== null && getComputedStyle(liveBadge).display !== 'none';
    const dvrLive = !!p?.querySelector('.ytp-time-display.ytp-live') || liveBadgeVisible || !!p?.classList.contains('ytp-live');
    return {
      vid: S.vid,
      platform: S.kind,
      title: videoTitle(),
      current_time: ad ? null : Math.floor(v?.currentTime || 0),
      duration: ad || !Number.isFinite(dur) ? null : Math.floor(dur),
      is_live: dur === Infinity || dvrLive,
      ad,
    };
  }

  // ------------------------------------------------------------ 작업 따라가기(버튼 상태)
  function attach(st) {
    // 영상 id 는 작업 id 에서 구간을 뗀 앞부분(현재 페이지가 아니라 작업 기준)
    S.job = { id: st.job_id, lipsync: st.lipsync, start: st.start, end: st.end, vid: vidOf(st.job_id),
      title: st.title || videoTitle() };
    if (st.state !== 'done') S.result = null;
    reportCurrent({ ...S.job });
    update(st);
    if (st.state === 'running' || st.state === 'queued') startPoll();
    else stopPoll();
  }

  function update(st) {
    setBtn(st);
    // 완료 시 새 탭 열기는 background.js 의 callApi -> trackState -> openDone 이 처리합니다
    if (st.state === 'done') {
      const head = `${st.title ? st.title + ' · ' : ''}${rangeText(st)} · 입모양 ${st.lipsync ? 'O' : 'X'}`;
      S.result = { title: head };
    } else {
      S.result = null;
    }
    if (st.state !== 'running' && st.state !== 'queued') stopPoll();
  }

  // 응답을 받은 뒤에 다음 확인을 겁니다(요청이 겹쳐 늦게 온 '진행 중'이 '완료'를 덮지 않게, 실패 시 지수 백오프)
  function startPoll() {
    stopPoll();
    const job = S.job;
    const token = {};
    S.timer = token;
    let failCount = 0;
    const tick = async () => {
      if (S.timer !== token || S.job !== job) return;
      if (!chrome.runtime?.id) {
        stopPoll();
        return;
      }
      const r = await api('GET', `/api/jobs/${job.id}?lipsync=${job.lipsync ? 1 : 0}`);
      if (S.timer !== token || S.job !== job) return;
      if (r.ok) {
        failCount = 0;
        update(r.data);
      } else {
        failCount = Math.min(failCount + 1, 4);
      }
      if (S.timer === token) {
        const delay = failCount ? Math.min(15000, POLL_MS * (2 ** failCount)) : POLL_MS;
        token.id = setTimeout(tick, delay);
      }
    };
    token.id = setTimeout(tick, POLL_MS);
  }

  function stopPoll() {
    if (S.timer?.id) clearTimeout(S.timer.id);
    S.timer = null;
  }

  async function attachById(jobId, lipsync) {
    const navSeq = S.navSeq;
    const attachSeq = ++S.attachSeq;
    const r = await api('GET', `/api/jobs/${jobId}?lipsync=${lipsync ? 1 : 0}`);
    if (r.ok && r.data?.job_id === jobId && S.navSeq === navSeq && S.attachSeq === attachSeq && S.vid === vidOf(jobId)) {
      attach(r.data);
    }
    return r.ok && r.data?.job_id === jobId ? r.data : null;
  }

  // 사이드 패널이 보내는 요청: 영상 정보, 대본 줄 위치로 가기, 결과 보기(영상 위), 시작하거나 이어서 만든 작업 따라가기
  chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
    if (sender.id !== chrome.runtime.id || !msg) return false;
    if (msg.type === 'ksd-video-info') {
      mount();  // 스크롤한 지 1초가 안 됐어도 지금 영상 기준으로(옛 영상 id 에 새 영상 길이가 실리지 않게)
      // 더빙 창이 보던 영상에서 넘어갔으면 moved: 더빙 창이 '다시 보내 달라'고 안내합니다
      sendResponse(!S.vid ? null : msg.vid === S.vid ? videoInfo() : { moved: true });
      return false;
    }
    if (msg.type === 'ksd-reattach') {  // 확장 설정에서 서버를 바꿈: 새 서버 기준으로 이 영상의 작업을 다시 찾습니다
      if (S.vid) onVideoChange(S.vid, S.kind);
      return false;
    }
    if (typeof msg.job_id !== 'string') return false;
    // 쇼츠 스와이프 직후(<1초)에도 지금 영상 기준으로 비교해 옛 작업 명령이 새 영상에 적용되지 않게 합니다
    mount();
    // 패널이 보고 있는 작업이 지금 영상의 것이 아니면(다른 영상으로 옮긴 뒤) 무시합니다
    if (vidOf(msg.job_id) !== S.vid) return false;
    if (msg.type === 'ksd-seek' && Number.isFinite(msg.t)) {
      const wantKey = `${msg.job_id}:${msg.lipsync ? 1 : 0}`;
      if (S.overlay?.isConnected && S.overlayJobKey === wantKey && S.job?.id === msg.job_id) {
        try {
          chrome.runtime.sendMessage({
            type: 'ksd-overlay-seek',
            job_id: S.job.id,
            lipsync: !!msg.lipsync,
            oid: S.overlayId,
            t: msg.t - (S.job.start || 0),
          }).catch(() => {});
        } catch (e) { /* 확장이 다시 로드된 뒤의 옛 페이지 */ }
      } else {
        if (player()?.classList.contains('ad-showing')) return false;
        if (S.overlay) closeOverlay();  // 다른 구간의 결과가 떠 있으면 닫고 원본에서 이동
        const v = video();
        if (v) v.currentTime = Math.max(0, msg.t);
      }
    } else if (msg.type === 'ksd-open-result') {
      openOverlayFor(msg.job_id, !!msg.lipsync)
        .then((ok) => sendResponse({ ok: !!ok }))
        .catch(() => sendResponse({ ok: false }));
      return true;
    } else if (msg.type === 'ksd-attach') {
      attachById(msg.job_id, msg.lipsync)
        .then((st) => sendResponse({ ok: !!st }))
        .catch(() => sendResponse({ ok: false }));
      return true;
    } else if (msg.type === 'ksd-detach') {
      // 사이드 패널에서 취소함: 이 탭을 작업 없는 상태로 되돌려 패널이 시작 전 화면(구간 선택)으로 가게 합니다
      if (S.job?.id === msg.job_id && !!S.job.lipsync === !!msg.lipsync) {
        S.attachSeq += 1;  // 비행 중인 attachById 가 다시 붙이지 않게
        S.job = null;
        S.result = null;
        stopPoll();
        closeOverlay();
        setBtn(null);
        reportCurrent(null);
      }
      sendResponse({ ok: true });
      return false;
    }
    return false;
  });

  // ------------------------------------------------------------ 결과 재생(플레이어 위에 덮기)
  async function openOverlayFor(jobId, lipsync) {
    const navSeq = S.navSeq;
    const attachSeq = ++S.attachSeq;
    if (!player() || S.vid !== vidOf(jobId)) return false;
    let resp = null;
    try {
      resp = await chrome.runtime.sendMessage({ type: 'ksd-overlay-prepare', job_id: jobId, lipsync: !!lipsync });
    } catch (e) {
      showTip('확장 프로그램이 다시 로드됐습니다. 페이지를 새로고침하세요.');
      return false;
    }
    if (S.navSeq !== navSeq || S.attachSeq !== attachSeq || S.vid !== vidOf(jobId)) return false;
    const p = player();
    if (!p || !resp?.ok || !resp.oid) {
      showTip('결과 화면을 열지 못했어요.');
      return false;
    }
    if (resp.st?.job_id === jobId) attach(resp.st);
    closeOverlay();
    const v = video();
    if (v) {
      v.pause();
      const guard = () => { if (S.overlay?.isConnected) v.pause(); };
      v.addEventListener('play', guard);
      S.pauseGuardVideo = v;
      S.pauseGuardFn = guard;
    }
    let playerUrl;
    try {
      playerUrl = chrome.runtime.getURL('player.html');
    } catch (e) {
      closeOverlay();
      showTip('확장 프로그램이 다시 로드됐습니다. 페이지를 새로고침하세요.');
      return false;
    }
    // 작업 정보·비밀 값(?t=)·자막은 서비스 워커가 1회용 토큰(oid)으로 player.html 에 직접 전달합니다
    const frame = h('iframe', {
      class: 'ksd-overlay',
      src: `${playerUrl}?oid=${encodeURIComponent(resp.oid)}`,
      allow: 'autoplay; fullscreen; local-network-access; loopback-network',
    });
    S.overlay = frame;
    S.overlayId = resp.oid;
    S.overlayJobKey = `${jobId}:${lipsync ? 1 : 0}`;
    p.append(frame);
    return true;
  }

  function closeOverlay() {
    if (S.pauseGuardVideo && S.pauseGuardFn) {
      S.pauseGuardVideo.removeEventListener('play', S.pauseGuardFn);
    }
    S.pauseGuardVideo = null;
    S.pauseGuardFn = null;
    S.overlay?.remove();
    S.overlay = null;
    S.overlayId = '';
    S.overlayJobKey = '';
  }

  window.addEventListener('message', (e) => {
    if (e.origin === EXT_ORIGIN && S.overlay && e.source === S.overlay.contentWindow && e.data?.type === 'ksd-close') {
      closeOverlay();
    }
  });

  // ------------------------------------------------------------ 붙이기(유튜브는 페이지 이동 없이 영상이 바뀜)
  async function onVideoChange(vid, kind) {
    const navSeq = ++S.navSeq;
    S.vid = vid;
    S.kind = kind;
    S.job = null;
    S.result = null;
    stopPoll();
    closeOverlay();
    setBtn(null);
    reportCurrent(null);
    // 이 영상에 돌고 있는 작업이 있으면 버튼에 진행률을 보여 주고 더빙 창도 그 작업으로
    const r = await api('GET', `/api/videos/${vid}`);
    if (!r.ok || S.navSeq !== navSeq || S.vid !== vid || S.kind !== kind || S.job) return;
    const jobs = r.data.jobs || [];
    const live = jobs.find((j) => j.state === 'running' || j.state === 'queued');
    if (live) attach(live);
  }

  function mount() {
    if (!chrome.runtime?.id) {
      stopPoll();
      if (mountTimer) {
        clearInterval(mountTimer);
        mountTimer = null;
      }
      return;
    }
    const page = currentPage();
    const vid = page?.vid || null;
    const p = page && playerFor(page.kind);
    if (S.overlay && !S.overlay.isConnected) {
      closeOverlay();
    }
    if (!vid || !p) {
      if (ui?.root.isConnected) ui.root.remove();
      closeOverlay();
      // 홈 이동이나 SPA 전환 직후 플레이어 DOM 이 아직 안 뜬 순간에도 옛 S.vid/S.job 이 남지 않게 즉시 비웁니다
      if (S.vid && (!vid || vid !== S.vid || page?.kind !== S.kind)) {
        S.navSeq += 1;
        S.vid = null;
        S.kind = null;
        S.job = null;
        S.result = null;
        stopPoll();
        reportCurrent(null);
      }
      return;
    }
    if (!ui) ui = buildUI();
    if (ui.root.parentElement !== p) p.append(ui.root);
    // 같은 id 가 /shorts/<id> 와 /watch?v=<id> 둘 다로 열릴 수 있어서 종류가 바뀌어도 새로 붙입니다
    if (vid !== S.vid || page.kind !== S.kind) onVideoChange(vid, page.kind);
    // 쇼츠는 넘긴 뒤 제목이 늦게 바뀝니다: 작업이 없는 동안 제목이 바뀌면 더빙 창에 다시 알립니다
    else if (!S.job && videoTitle() !== S.title) reportCurrent(null);
  }

  document.addEventListener('yt-navigate-finish', mount);
  window.addEventListener('pageshow', (e) => {
    if (e.persisted) mount();
  });
  window.addEventListener('pagehide', () => {
    stopPoll();
    closeOverlay();
    S.navSeq += 1;
    S.vid = null;
    S.kind = null;
    S.job = null;
    S.result = null;
    // 유튜브 홈(S.vid==null) 등에서도 tab_<id> 의 {none: true} 가 남지 않도록 항상 pagehide 를 알립니다
    try {
      chrome.runtime.sendMessage({ type: 'ksd-pagehide' }).catch(() => {});
    } catch (e) { /* 확장이 다시 로드된 뒤의 옛 페이지 */ }
  });
  mountTimer = setInterval(mount, 1000);
  mount();
})();
