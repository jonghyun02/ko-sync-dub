// 유튜브 영상·쇼츠, 인스타그램 릴스 오른쪽 아래에 '한국어 더빙' 버튼을 붙인다. 누르면 크롬 사이드 패널(더빙 에이전트 대화창)이 열리고,
// 요구사항 받기부터 대본 다듬기, 만들기, 결과 보기까지 그 대화창에서 한다. 버튼은 진행 상태를 보여 준다.
// 유튜브는 Trusted Types 정책이라 innerHTML 을 쓰지 않고 요소를 직접 만든다.
// 유튜브(일반 #movie_player, 쇼츠 #shorts-player)는 플레이어 안에 버튼과 결과 화면을 넣고,
// 인스타그램은 플레이어를 알아볼 표식이 없어서 화면 위에 띄워 지금 보이는 영상 자리를 따라간다.
(() => {
  if (window.__ksdLoaded) return;
  window.__ksdLoaded = true;

  const POLL_MS = 1500;
  const IG = location.hostname === 'www.instagram.com';
  const IG_KINDS = new Set(['reel', 'reels', 'p', 'tv']);
  const IG_ACCOUNT_KINDS = new Set(['reel', 'p', 'tv']);
  const IG_RESERVED = new Set(['stories', 'explore', 'accounts', 'direct', 'about', 'legal', 'developer', 'web', 'api']);
  // kind: 'youtube' | 'shorts' | 'instagram'. 영상 id 는 유튜브 11자, 인스타는 'ig.<게시물 코드>'
  const S = { vid: null, kind: null, job: null, timer: null, result: null, overlay: null, overlayVideo: null, tipTimer: null,
    title: '', lastVideo: null };
  const EXT_ORIGIN = new URL(chrome.runtime.getURL('')).origin;  // 결과 재생 화면(확장 페이지)에만 메시지를 보낼 때
  let ui = null;
  // 작업 id(<영상 id>_<시작>-<끝>)에서 영상 id. 인스타 코드에는 '_' 가 들어가므로 앞에서 자르지 않고 뒤의 구간을 뗀다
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

  // 지금 주소의 영상: { vid, kind } 또는 null
  function currentPage() {
    if (IG) {  // 서버 instagram_code() 와 같은 규칙
      const seg = location.pathname.split('/').filter(Boolean);
      // /<계정>/reel/<코드>/ (단 /stories/… /explore/… 같은 인스타 자체 경로는 계정이 아님)
      const s = seg.length >= 3 && IG_ACCOUNT_KINDS.has(seg[1]) && !IG_RESERVED.has(seg[0]) && !IG_KINDS.has(seg[0])
        ? seg.slice(1) : seg;
      // /reels/audio/<오디오 id>/ 는 게시물이 아니라 그 소리를 쓴 릴스 목록
      if (s.length >= 2 && IG_KINDS.has(s[0]) && s[1] !== 'audio' && /^[A-Za-z0-9_-]{5,64}$/.test(s[1])) {
        return { vid: `ig.${s[1]}`, kind: 'instagram' };
      }
      return null;
    }
    if (location.pathname === '/watch') {
      const v = new URLSearchParams(location.search).get('v');
      return v && /^[A-Za-z0-9_-]{11}$/.test(v) ? { vid: v, kind: 'youtube' } : null;
    }
    const m = location.pathname.match(/^\/shorts\/([A-Za-z0-9_-]{11})(?:\/|$)/);
    return m ? { vid: m[1], kind: 'shorts' } : null;
  }

  // 버튼·결과 화면을 넣을 유튜브 플레이어. 쇼츠 페이지에도 숨은 #movie_player 가 있고 그 반대도 있어서 종류로 고른다.
  // 쇼츠는 #shorts-player 하나를 넘길 때마다 다음 영상 자리로 옮겨 쓴다. 인스타그램은 null(화면 위에 띄움).
  function playerFor(kind) {
    if (kind === 'youtube') return document.querySelector('#movie_player');
    if (kind === 'shorts') return document.querySelector('#shorts-player');
    return null;
  }
  const player = () => playerFor(S.kind);

  // 인스타그램: 화면에 실제로 보이는 영상 중 가장 넓은 것(릴스 목록은 위아래 영상도 미리 불러 둔다). 작은 미리보기는 뺀다.
  // 피드 위에 뜬 게시물 창(모달) 뒤의 영상, 여러 장 게시물에서 옆으로 밀려 가려진 장은 화면에 보이지 않으므로 뺀다:
  // 영상 위 몇 점을 찍어 맨 위 요소가 그 영상의 플레이어 상자 안인지 본다. 인스타는 영상 위에 투명한 막·버튼을 덮으므로
  // 플레이어 상자는 '영상과 크기가 비슷한 조상 중 가장 바깥 것'으로 잡는다(DOM 깊이는 화면마다 달라서 크기로).
  // 화면 전체를 덮는 어두운 막(모달 뒤)이나 다른 게시물은 이 상자 밖이라 가려진 것으로 본다.
  // 우리 버튼·결과 화면에 맞으면 그 아래는 알 수 없으므로 보이는 것으로 친다.
  const PROBE = [[0.5, 0.5], [0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]];
  function playerBox(v, r) {
    const limit = Math.max(1, r.width * r.height) * 2.5;
    let box = v;
    while (box.parentElement && box.parentElement !== document.body) {
      const pr = box.parentElement.getBoundingClientRect();
      if (pr.width * pr.height > limit) break;
      box = box.parentElement;
    }
    return box;
  }
  // 화면 안에 보이는 넓이(가려졌는지는 보지 않음). 작은 미리보기는 0.
  function inView(v, W, H) {
    const r = v.getBoundingClientRect();
    const w = Math.min(r.right, W) - Math.max(r.left, 0), hh = Math.min(r.bottom, H) - Math.max(r.top, 0);
    return w > 0 && hh > 0 && w * hh >= 150 * 150 ? w * hh : 0;
  }
  function igShown(v, W, H) {
    if (!inView(v, W, H)) return 0;
    const r = v.getBoundingClientRect();
    const L = Math.max(r.left, 0), T = Math.max(r.top, 0);
    const w = Math.min(r.right, W) - L, hh = Math.min(r.bottom, H) - T;
    const box = playerBox(v, r);
    for (const [fx, fy] of PROBE) {
      const el = document.elementFromPoint(L + w * fx, T + hh * fy);
      if (el && (box.contains(el) || el === S.overlay || ui?.root.contains(el))) return w * hh;
    }
    return 0;
  }
  const largest = (vids, area) => vids.reduce((a, v) => { const s = area(v); return s > a[1] ? [v, s] : a; }, [null, 0])[0];
  // 지금 화면에 보이는 인스타 영상. 가려짐 검사를 통과한 것 중 가장 넓은 것.
  // 다 걸러졌을 때: 창(모달)이 없으면 화면 안의 가장 넓은 영상(로그인 화면의 투명 막 구조가 위 상자 기준과 다를 때를 대비),
  // 창이 있으면 그 창 안의 영상만(창 뒤의 피드 영상은 쓰지 않음).
  function igVideo() {
    const W = document.documentElement.clientWidth, H = document.documentElement.clientHeight;
    const vids = [...document.querySelectorAll('video')];
    const shown = largest(vids, (v) => igShown(v, W, H));
    if (shown) return shown;
    const dialogs = [...document.querySelectorAll('[role="dialog"]')].filter((d) => {  // 닫힌 채 남은 빈 창은 빼고
      const r = d.getBoundingClientRect();
      return r.width * r.height > 0 && getComputedStyle(d).visibility !== 'hidden';
    });
    const pool = dialogs.length ? vids.filter((v) => dialogs.some((d) => d.contains(v))) : vids;
    return largest(pool, (v) => inView(v, W, H));
  }
  // 영상 정보·위치 이동·결과 보기에 쓰는 영상. 인스타는 이 게시물에서 처음 잡은 영상 요소(S.lastVideo)를 계속 쓴다:
  // 그 영상이 잠깐 화면 밖에 있어도, 아래 '다른 게시물' 미리보기 같은 영상이 보여도 바뀌지 않게.
  // S.lastVideo 는 place() 가 비어 있거나 요소가 사라졌을 때만 채우고, 영상(주소)이 바뀌면 onVideoChange 가 비운다.
  const video = () => (S.kind === 'instagram'
    ? (S.lastVideo?.isConnected ? S.lastVideo : igVideo())
    : player()?.querySelector('video'));

  function videoTitle() {
    if (S.kind === 'youtube') {
      return (document.querySelector('#title h1')?.textContent || document.title.replace(/ - YouTube$/, '')).trim();
    }
    if (S.kind === 'shorts') return document.title.replace(/ - YouTube$/, '').trim();
    // 인스타그램: 로그인하면 제목에 계정·글이 나오고, 아니면 'Instagram' 뿐이라 첫 화면의 og 정보(같은 게시물일 때만)를 쓴다
    const t = document.title.trim();
    if (t && t !== 'Instagram') return t;
    const code = (S.vid || '').slice(3);
    const ogUrl = document.querySelector('meta[property="og:url"]')?.content || '';
    const og = document.querySelector('meta[property="og:title"]')?.content || '';
    return og && code && ogUrl.includes(code) ? og.trim() : `인스타그램 릴스 ${code}`;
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
    S.title = S.vid ? videoTitle() : '';
    try {
      chrome.runtime.sendMessage({ type: 'ksd-current', job, vid: S.vid, title: S.title });
    } catch (e) { /* 확장이 다시 로드된 뒤의 옛 페이지 */ }
  }

  function openChatPanel() {
    mount();  // 인스타 릴스 목록은 버튼이 먼저 다음 릴스로 옮겨 가므로, 누른 순간의 영상으로 맞춘 뒤 연다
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
      platform: S.kind,
      title: videoTitle(),
      current_time: ad ? null : Math.floor(v?.currentTime || 0),
      duration: ad || !Number.isFinite(dur) ? null : Math.floor(dur),
      is_live: dur === Infinity,
      ad,
    };
  }

  // ------------------------------------------------------------ 작업 따라가기(버튼 상태)
  function attach(st) {
    // 영상 id 는 작업 id 에서 구간을 뗀 앞부분(현재 페이지가 아니라 작업 기준)
    S.job = { id: st.job_id, lipsync: st.lipsync, start: st.start, end: st.end, vid: vidOf(st.job_id) };
    reportCurrent({ ...S.job, title: st.title || '' });
    update(st);
    if (st.state === 'running' || st.state === 'queued') startPoll();
    else stopPoll();
  }

  function update(st) {
    setBtn(st);
    // 진행 중이던 작업이 끝나면 서비스 워커가 결과 재생 화면을 새 탭으로 연다(대화창도 같은 걸 알리므로 한 번만 열림)
    const prev = S.seen?.key === `${st.job_id}:${st.lipsync}` ? S.seen.state : null;
    S.seen = { key: `${st.job_id}:${st.lipsync}`, state: st.state };
    if ((prev === 'running' || prev === 'queued') && st.state === 'done' && st.play_url) {
      try {
        chrome.runtime.sendMessage({ type: 'ksd-done', job_id: st.job_id, lipsync: !!st.lipsync,
          finished: st.finished || 0, play_url: st.play_url });
      } catch (e) { /* 확장이 다시 로드된 뒤의 옛 페이지 */ }
    }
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
    if (r.ok && S.vid === vidOf(jobId)) attach(r.data);
    return r.ok ? r.data : null;
  }

  // 사이드 패널이 보내는 요청: 영상 정보, 대본 줄 위치로 가기, 결과 보기, 새로 시작하거나 다시 만든 작업 따라가기
  chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
    if (sender.id !== chrome.runtime.id || !msg) return false;
    if (msg.type === 'ksd-video-info') {
      mount();  // 스크롤한 지 1초가 안 됐어도 지금 영상 기준으로(옛 영상 id 에 새 영상 길이가 실리지 않게)
      // 대화창이 보던 영상에서 넘어갔으면 moved: 대화창이 '다시 보내 달라'고 안내한다
      sendResponse(!S.vid ? null : msg.vid === S.vid ? videoInfo() : { moved: true });
      return false;
    }
    if (msg.type === 'ksd-reattach') {  // 확장 설정에서 서버를 바꿈: 새 서버 기준으로 이 영상의 작업을 다시 찾는다
      if (S.vid) onVideoChange(S.vid, S.kind);
      return false;
    }
    if (typeof msg.job_id !== 'string') return false;
    // 패널이 보고 있는 작업이 지금 영상의 것이 아니면(다른 영상으로 옮긴 뒤) 무시한다
    if (vidOf(msg.job_id) !== S.vid) return false;
    if (msg.type === 'ksd-seek' && typeof msg.t === 'number') {
      if (S.overlay && S.job?.id === msg.job_id) {
        S.overlay.contentWindow.postMessage({ type: 'ksd-seek', t: msg.t - (S.job?.start || 0) }, EXT_ORIGIN);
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
    const fixed = S.kind === 'instagram';
    const p = fixed ? document.body : player();
    const v = video();
    if (!p || !S.result?.url || (fixed && !v)) return;
    closeOverlay();
    v?.pause();
    // 결과 주소(비밀 값 ?t= 포함)는 iframe 주소에 넣지 않는다: 페이지 스크립트가 DOM 에서 읽을 수 있으므로
    // 재생 화면이 뜬 뒤 그 창에만 보낸다(확장 주소로 보낸 메시지는 페이지가 엿볼 수 없음).
    const q = new URLSearchParams({ title: S.result.title });
    const frame = h('iframe', {
      class: fixed ? 'ksd-overlay ksd-fixed' : 'ksd-overlay',
      src: chrome.runtime.getURL('player.html') + '?' + q.toString(),
      allow: 'autoplay; fullscreen',
    });
    const src = S.result.url;
    frame.addEventListener('load', () => frame.contentWindow?.postMessage({ type: 'ksd-src', src }, EXT_ORIGIN));
    S.overlay = frame;
    S.overlayVideo = fixed ? v : null;  // 인스타: 덮은 영상(스크롤하면 따라가고, 저절로 다시 재생되면 멈춤)
    p.append(frame);
    place();
  }

  function closeOverlay() {
    S.overlay?.remove();
    S.overlay = null;
    S.overlayVideo = null;
  }

  // 인스타그램: 버튼과 결과 화면을 지금 영상 자리에 맞춘다(화면에 떠 있으므로 스크롤·크기 바뀜마다)
  function place() {
    if (S.kind !== 'instagram' || !ui) return;
    const W = document.documentElement.clientWidth, H = document.documentElement.clientHeight;
    const seen = igVideo();  // 지금 화면에 보이는 영상
    if (seen && !S.lastVideo?.isConnected) S.lastVideo = seen;
    const target = S.lastVideo?.isConnected ? S.lastVideo : seen;  // 이 게시물의 영상
    // 버튼은 이 게시물의 영상이 화면에 보일 때만 그 자리에(다른 영상 위로 옮겨 가지 않게)
    const v = target && (target === seen || igShown(target, W, H) > 0) ? target : null;
    if (S.overlay) {
      // 인스타가 같은 게시물의 영상 요소를 새로 만들면 새 요소를 따라간다(게시물이 바뀌면 mount 가 결과 화면을 닫음)
      if (!S.overlayVideo?.isConnected) S.overlayVideo = target;
      const ov = S.overlayVideo;
      if (!ov) {
        // 따라갈 영상이 없으면 숨기고 더빙 소리도 멈춘다(숨긴 채 소리만 나고 끌 수 없게 되지 않게)
        if (S.overlay.style.display !== 'none') {
          S.overlay.style.display = 'none';
          S.overlay.contentWindow?.postMessage({ type: 'ksd-pause' }, EXT_ORIGIN);
        }
      } else {
        S.overlay.style.display = '';
        const r = ov.getBoundingClientRect();
        Object.assign(S.overlay.style, { left: `${r.left}px`, top: `${r.top}px`, width: `${r.width}px`, height: `${r.height}px` });
        if (!ov.paused) ov.pause();  // 인스타는 보이는 영상을 다시 틀기도 한다
      }
    }
    if (!v || !ui.root.isConnected) { if (ui.root.isConnected) ui.root.style.display = 'none'; return; }
    const r = v.getBoundingClientRect();
    // 보이는 부분의 오른쪽 아래(인스타 자체 소리 버튼 위)
    const right = Math.max(8, W - Math.min(r.right, W) + 12);
    const bottom = Math.max(8, H - Math.min(r.bottom, H) + 56);
    Object.assign(ui.root.style, { display: '', right: `${right}px`, bottom: `${bottom}px` });
  }
  let placeQueued = false;
  const queuePlace = () => {
    if (placeQueued || S.kind !== 'instagram') return;
    placeQueued = true;
    requestAnimationFrame(() => { placeQueued = false; place(); });
  };
  if (IG) {
    window.addEventListener('scroll', queuePlace, { capture: true, passive: true });  // 릴스 목록은 안쪽 상자가 스크롤된다
    window.addEventListener('resize', queuePlace);
    setInterval(place, 300);  // 댓글 창 열기처럼 스크롤 없이 자리가 바뀌는 경우
  }

  window.addEventListener('message', (e) => {
    if (S.overlay && e.source === S.overlay.contentWindow && e.data?.type === 'ksd-close') closeOverlay();
  });

  // ------------------------------------------------------------ 붙이기(유튜브·인스타 모두 페이지 이동 없이 영상이 바뀜)
  async function onVideoChange(vid, kind) {
    S.vid = vid;
    S.kind = kind;
    S.job = null;
    S.result = null;
    S.lastVideo = null;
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
    let page = currentPage();
    // 인스타그램 게시물은 사진일 수도 있으므로 새 게시물은 영상이 보일 때부터 더빙할 영상으로 친다.
    // 같은 게시물에서 스크롤로 영상이 잠깐 화면을 벗어난 것은 그대로 둔다(버튼만 숨기고 작업·결과 화면은 유지).
    if (page?.kind === 'instagram' && page.vid !== S.vid && !igVideo()) page = null;
    const vid = page?.vid || null;
    const fixed = page?.kind === 'instagram';
    const p = fixed ? document.body : page && playerFor(page.kind);
    if (!vid || !p) {
      if (ui?.root.isConnected) ui.root.remove();
      closeOverlay();
      if (!vid && S.vid) {  // 영상이 아닌 페이지(홈 등)로 옮김: 대화창이 옛 작업을 붙들지 않게
        S.vid = null;
        S.kind = null;
        S.job = null;
        stopPoll();
        reportCurrent(null);
      }
      return;
    }
    if (!ui) ui = buildUI();
    ui.root.classList.toggle('ksd-fixed', fixed);
    if (ui.root.parentElement !== p) p.append(ui.root);
    // 같은 id 가 /shorts/<id> 와 /watch?v=<id> 둘 다로 열릴 수 있어서 종류가 바뀌어도 새로 붙인다
    if (vid !== S.vid || page.kind !== S.kind) onVideoChange(vid, page.kind);
    // 쇼츠는 넘긴 뒤 제목이 늦게 바뀐다: 작업이 없는 동안 제목이 바뀌면 대화창에 다시 알린다
    else if (!S.job && videoTitle() !== S.title) reportCurrent(null);
    place();
  }

  if (!IG) document.addEventListener('yt-navigate-finish', mount);
  setInterval(mount, 1000);
  mount();
})();
