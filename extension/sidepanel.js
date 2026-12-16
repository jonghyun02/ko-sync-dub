// 사이드 패널(더빙 창). 대본 보여 주기와 결과 버튼 셋만 합니다(요구사항 대화·입력칸 없음).
// 1) 시작 전: 가운데 마이크와 선택(구간: 영상 전체 또는 일부분의 시작·끝, 입모양 맞추기)이 있습니다.
//    마이크를 누르면 고른 대로 지금 영상을 더빙합니다. 멈추지 않고 끝까지 갑니다.
// 2) 진행: 받기·분리·받아쓰기·번역 진행률을 보여 주다가 번역이 끝나면 대본을 보여 줍니다(보기만, 줄을 누르면 영상이 그 위치로).
// 3) 끝: 아래 버튼(영상 위, 새 탭, 자막)이 켜집니다. 다 만들기 전에는 꺼져 있습니다.
// 서버는 이 PC 의 더빙 서버(settings.js). 끝나면 결과 재생 화면을 새 탭으로도 엽니다(설정 화면에서 끌 수 있음).
const START_HINT = 'docker compose up -d';
const CLIP_SEC = 30;    // '일부분'을 고르면 지금 위치부터 이만큼을 미리 채워 둡니다
const START_WAIT_MS = 15000;  // 시작을 보낸 뒤 영상 탭이 작업을 붙여 올 때까지 마이크를 '시작하는 중'으로 둡니다
const $ = (id) => document.getElementById(id);
const JOB_ID_RE = /^[A-Za-z0-9_-]{11}_\d{1,7}-(?:\d{1,7}|end)$/;
// 작업 id(<영상 id>_<시작>-<끝>)에서 영상 id. 영상 id 에도 '_' 가 들어가므로 앞에서 자르지 않고 뒤의 구간을 뗍니다
const vidOf = (jobId) => String(jobId).replace(/_\d+-(?:\d+|end)$/, '');

const P = {
  mode: null,          // null(영상이 아님) | 'idle'(시작 전, 마이크) | 'job'(작업)
  video: null,         // 시작 전: { vid, title, tabId }
  job: null,           // 작업: { id, lipsync, tabId, title, ... }
  view: null,          // GET /api/jobs/<id>/chat 응답(대본·상태)
  timer: null,
  loadCtrl: null,      // 직전 load() fetch 취소용 AbortController
  seq: 0,
  lastKey: '',
  scriptKey: '',
  startingKeys: new Set(),  // 시작 요청을 보내는 중인 대상 키 집합(다른 탭 조작을 막지 않음)
  cancelingKeys: new Set(), // 취소 요청을 보내는 중인 작업 키 집합
  openingTabKeys: new Set(), // 새 탭 열기 중복 클릭 방지(작업 키별)
  sent: null,          // 시작을 보낸 영상 { vid, at }: 작업으로 넘어갈 때까지 마이크를 돌립니다
  err: '',             // 시작·이어서 만들기·액션 실패
  errAt: 0,            // P.err 설정 시각(완료/멈춤 상태에서 정상 폴링 시 자동 해제용)
  netErr: '',          // 작업 상태를 못 읽음(서버 꺼짐 등)
  followed: '',        // 진행 중인 작업을 유튜브 버튼에도 붙였는지
  server: KSD_LOCAL_SERVER,
  subs: false,
  restore: null,       // 방금 취소한 작업 { vid, start, end, lipsync }: 시작 전 화면 선택칸에 다시 채웁니다
  lastState: {},       // 작업·입모양별 마지막으로 본 상태: 진행 중 → 완료로 바뀌는 순간 새 탭을 엽니다
};

const currentKey = () => (P.mode === 'job' && P.job
  ? `job:${P.job.id}:${P.job.lipsync ? 1 : 0}`
  : P.mode === 'idle' && P.video ? `idle:${P.video.vid}` : '');
const isStartingHere = () => P.startingKeys.has(currentKey());
const isCancelingHere = () => P.cancelingKeys.has(currentKey());
const isOpeningTabHere = () => P.openingTabKeys.has(currentKey());
function setErr(msg) {
  P.err = msg || '';
  P.errAt = P.err ? Date.now() : 0;
}
function cancelPendingLoad() {
  clearTimeout(P.timer);
  if (P.loadCtrl) P.loadCtrl.abort();
  P.seq += 1;
}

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

const fmt = (sec) => {
  sec = Math.max(0, Math.floor(sec || 0));
  const hh = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  return (hh ? `${hh}:${String(m).padStart(2, '0')}` : String(m)) + `:${String(s).padStart(2, '0')}`;
};
const rangeText = (start, end) => `${fmt(start)}~${end != null ? fmt(end) : '끝'}`;

async function api(method, path, body, signal = null) {
  const timeoutSignal = AbortSignal.timeout(15000);
  const reqSignal = signal
    ? (typeof AbortSignal.any === 'function' ? AbortSignal.any([signal, timeoutSignal]) : signal)
    : timeoutSignal;
  try {
    const r = await fetch(P.server + path, {
      method,
      headers: { 'Content-Type': 'application/json', 'X-Dubapp': '1' },
      body: body ? JSON.stringify(body) : undefined,
      cache: 'no-store',
      signal: reqSignal,
    });
    return { ok: r.ok, status: r.status, data: await r.json().catch(() => ({})) };
  } catch (e) {
    return { ok: false, status: 0, data: {}, aborted: e?.name === 'AbortError' };
  }
}
const errText = (r) => {
  if (r.status !== 0) return r.data?.error || `서버 오류 (${r.status})`;
  if (ksdIsLocal(P.server)) return `더빙 서버(${P.server})가 꺼져 있어요. 저장소 폴더에서 ${START_HINT} 로 켜 주세요.`;
  return `데스크톱 더빙 서버(${P.server})에 닿지 않아요. 데스크톱에서 더빙 서버가 켜져 있는지, `
    + '두 기기 모두 Tailscale 이 연결돼 있는지 확인해 주세요. 주소는 오른쪽 위 ⚙ 에서 바꿀 수 있어요.';
};

// 진행 중이던 작업이 완료로 바뀌면 서비스 워커에 알립니다(결과 재생 화면을 새 탭으로 엽니다. 영상 탭도 같은 걸 알리므로 한 번만 열림).
// 진행 중인 작업은 서비스 워커에도 알려 둡니다: 이 창이 다른 영상으로 넘어가도 서비스 워커가 끝날 때까지 지켜봅니다.
function noteState(st, { resetWatch = false, allowUnwatch = false } = {}) {
  if (!st?.job_id) return;
  const key = `${st.job_id}:${st.lipsync ? 1 : 0}`;
  const last = P.lastState[key];
  // 한참 전에 본 '진행 중'은 쓰지 않습니다(그사이 끝났으면 서비스 워커가 이미 열었습니다)
  const prev = last && Date.now() - last.at < 60000 ? last.state : null;
  P.lastState[key] = { state: st.state, at: Date.now() };
  if (st.state === 'running' || st.state === 'queued') {
    chrome.runtime.sendMessage({
      type: 'ksd-watch', job_id: st.job_id, lipsync: !!st.lipsync, reset: !!resetWatch,
    }).catch(() => {});
  } else if (st.state !== 'done' && (allowUnwatch || prev === 'running' || prev === 'queued')) {
    chrome.runtime.sendMessage({ type: 'ksd-unwatch', job_id: st.job_id, lipsync: !!st.lipsync }).catch(() => {});
  }
  if ((prev === 'running' || prev === 'queued') && st.state === 'done' && st.play_url) {
    chrome.runtime.sendMessage({ type: 'ksd-done', job_id: st.job_id, lipsync: !!st.lipsync,
      finished: st.finished || 0, play_url: st.play_url, nearTabId: P.job?.tabId ?? null }).catch(() => {});
  }
}

function sendTo(tabId, msg) {
  if (tabId == null) return Promise.resolve(null);
  return chrome.tabs.sendMessage(tabId, msg).catch(() => null);
}
// 작업 id 를 같이 보내 유튜브 쪽이 지금 영상의 작업인지 확인하게 합니다
const toTab = (msg) => (P.job ? sendTo(P.job.tabId, { ...msg, job_id: P.job.id, lipsync: P.job.lipsync }) : Promise.resolve(null));

// ------------------------------------------------------------ 무엇을 보여 줄지
async function pick() {
  const all = await chrome.storage.session.get(null);
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const here = tab && all[`tab_${tab.id}`];
  if (here?.none) return here.vid ? { mode: 'idle', video: { vid: here.vid, title: here.title || '', tabId: tab.id } } : null;
  if (here) return { mode: 'job', job: here };
  return all.last ? { mode: 'job', job: all.last } : null;  // 영상 탭이 아니면(결과 탭 등) 마지막으로 본 작업
}

// ------------------------------------------------------------ 불러오기
async function load() {
  clearTimeout(P.timer);
  if (P.loadCtrl) P.loadCtrl.abort();
  const ctrl = new AbortController();
  P.loadCtrl = ctrl;
  const seq = ++P.seq;  // 겹친 불러오기에서 늦게 온 옛 응답은 버립니다
  const [what, s] = await Promise.all([pick(), ksdSettings()]);
  if (seq !== P.seq) return;
  P.server = s.server;
  P.subs = s.subs;
  const key = !what ? '' : what.mode === 'job' ? `job:${what.job.id}:${what.job.lipsync ? 1 : 0}` : `idle:${what.video.vid}`;
  const switched = key !== P.lastKey;
  if (switched) {
    P.lastKey = key;
    P.scriptKey = '';
    setErr('');
    P.netErr = '';
    P.view = null;
    $('startIn').value = $('endIn').value = '';  // 다른 영상의 시각을 끌고 가지 않게
    if (what?.mode === 'idle') {
      const back = P.restore?.vid === what.video.vid ? P.restore : null;  // 방금 취소한 작업의 구간
      const part = !!back && (back.start > 0 || back.end != null);
      $('opts').elements.range.value = part ? 'part' : 'all';
      $('partRow').hidden = !part;
      if (part) {
        $('startIn').value = fmt(back.start);
        $('endIn').value = back.end != null ? fmt(back.end) : '';
      }
      if (back) $('lipsyncIn').checked = back.lipsync;
    }
    if (what?.mode !== 'job' || P.restore?.vid !== vidOf(what.job.id)) P.restore = null;
  }
  if (!what || what.mode === 'idle') {
    P.mode = what ? 'idle' : null;
    P.video = what ? what.video : null;
    P.job = null;
    renderIdle();
    // 시작을 보내고 작업으로 넘어가길 기다리는 중이면, 기다림이 끝날 때 마이크를 다시 켭니다
    if (P.sent) P.timer = setTimeout(load, Math.max(500, START_WAIT_MS - (Date.now() - P.sent.at)));
    return;
  }
  if (!JOB_ID_RE.test(String(what.job?.id || ''))) {
    P.mode = null;
    P.video = null;
    P.job = null;
    renderIdle();
    return;
  }
  P.mode = 'job';
  P.video = null;
  P.sent = null;
  P.job = { ...what.job };
  if (switched) renderJob();  // 다른 작업으로 바뀐 직후 옛 대본·버튼이 남지 않게 먼저 로딩 화면으로 전환
  const r = await api('GET', `/api/jobs/${P.job.id}/chat?lipsync=${P.job.lipsync ? 1 : 0}`, null, ctrl.signal);
  if (seq !== P.seq || r.aborted) return;
  if (r.ok && r.data.job_id !== P.job.id) {
    P.netErr = `더빙 서버(${P.server}) 응답 형식이 맞지 않아요. 확장 설정의 포트를 확인해 주세요.`;
    renderJob();
    P.timer = setTimeout(load, 5000);
    return;
  }
  if (!r.ok) {  // 서버가 꺼졌어도 보던 대본은 그대로 두고 알리기만 합니다
    P.netErr = errText(r);
    renderJob();
    P.timer = setTimeout(load, 5000);
    return;
  }
  P.netErr = '';
  const prevState = P.view?.job?.state;
  P.view = r.data;
  if (P.err && ((prevState !== undefined && prevState !== P.view?.job?.state) || isActive(P.view) || (P.errAt && Date.now() - P.errAt >= 8000))) {
    setErr('');
  }
  noteState(P.view.job);
  // 서버가 이 작업을 돌리는 중이면 유튜브 버튼에도 진행률이 나오게 붙입니다(응답 확인 후 followed 기록)
  const runKey = `${P.job.id}:${P.job.lipsync}`;
  if (P.view.in_use && P.followed !== runKey) {
    toTab({ type: 'ksd-attach' }).then((ack) => {
      if (ack?.ok && P.job && `${P.job.id}:${P.job.lipsync}` === runKey) P.followed = runKey;
    });
  }
  if (!P.view.in_use && P.followed === runKey) P.followed = '';
  renderJob();
  P.timer = setTimeout(load, isActive(P.view) ? 1500 : 8000);
}

const isActive = (v) => !!v && (v.in_use || v.job?.state === 'running' || v.job?.state === 'queued');

// ------------------------------------------------------------ 시작 전: 마이크만
function renderIdle() {
  $('head').hidden = true;
  $('scriptWrap').hidden = true;
  $('actions').hidden = true;
  $('stage').hidden = false;
  $('stageBar').hidden = true;
  $('stageCancel').hidden = true;
  if (P.sent && Date.now() - P.sent.at >= START_WAIT_MS) P.sent = null;
  const waiting = isStartingHere() || (!!P.sent && P.sent.vid === P.video?.vid);
  const mic = $('mic');
  mic.disabled = !P.video || waiting;
  mic.classList.toggle('busy', waiting);
  const micTip = P.video ? '누르면 이 영상을 한국어로 더빙합니다' : '유튜브 영상·쇼츠에서 쓸 수 있어요';
  mic.title = micTip;
  mic.setAttribute('aria-label', P.video ? (waiting ? '더빙 시작하는 중' : '더빙 시작') : '유튜브 영상에서 사용 가능');
  $('opts').hidden = !P.video;
  for (const el of $('opts').elements) el.disabled = waiting;
  setCaption(waiting ? '시작하는 중…' : P.err || (P.video ? '' : '유튜브 영상·쇼츠를 열면 더빙할 수 있어요.'), P.err && !waiting ? 'err' : '');
}

function setCaption(text, cls = '') {
  $('caption').textContent = text;
  $('caption').className = `caption${cls ? ` ${cls}` : ''}`;
}

// ------------------------------------------------------------ 작업: 진행률 → 대본 → 버튼
function progressOf(v) {
  const st = v.job || {};
  if (st.state === 'queued') return { text: '앞 작업이 끝나길 기다리는 중', pct: null };
  const making = (st.stages || []).some((s) => s.key === 'tts' && s.status !== 'pending');
  const pct = Math.round(st.percent || 0);
  return {
    text: `${making ? '더빙 만드는 중' : '대본 만드는 중'} · ${st.stage_label || '준비'} ${pct}%${st.detail ? ` · ${st.detail}` : ''}`,
    pct,
  };
}

function renderJob() {
  const v = P.view;
  const st = v?.job || {};
  const startingHere = isStartingHere();
  const cancelingHere = isCancelingHere();
  const serverActive = isActive(v);
  const active = serverActive || startingHere;
  const liveActive = active && !P.netErr;
  const done = !!v && !active && st.state === 'done';
  const stopped = !!v && !active && !done;  // 멈춤·취소
  $('head').hidden = false;
  $('opts').hidden = true;
  $('title').textContent = v?.title || P.job.title || P.job.id;
  $('meta').textContent = v ? `${rangeText(v.start, v.end)} · 입모양 ${P.job.lipsync ? 'O' : 'X'}` : '';

  let text = '', cls = '', pct = null;
  if (v && serverActive && !startingHere) ({ pct } = progressOf(v));
  if (P.netErr) [text, cls] = [P.netErr, 'err'];
  else if (P.err) [text, cls] = [P.err, 'err'];
  else if (cancelingHere) text = '취소하는 중…';
  else if (startingHere) text = '이어서 만드는 중…';
  else if (!v) text = '불러오는 중…';
  else if (active) ({ text, pct } = progressOf(v));
  else if (done) {
    const warns = Array.isArray(st.warnings) ? st.warnings : [];
    [text, cls] = warns.length ? [`더빙을 다 만들었어요. 주의: ${warns.join(' / ')}`, 'warn'] : ['더빙을 다 만들었어요.', ''];
  }
  else if (st.state === 'canceled') [text, cls] = [st.error || '취소했습니다.', 'warn'];
  else if (st.state === 'new') [text, cls] = ['저장된 작업 기록이 없어요. 다시 시작할 수 있어요.', 'warn'];
  else [text, cls] = [st.error || '만들다 멈췄어요.', 'err'];

  const hasScript = Array.isArray(v?.script) && v.script.length > 0;
  $('stage').hidden = hasScript;
  $('scriptWrap').hidden = !hasScript;
  const canCancel = !!v && liveActive && !startingHere;
  if (hasScript) {
    $('statusText').textContent = text;
    $('statusText').className = `status-text${cls ? ` ${cls}` : ''}`;
    $('cancel').hidden = !canCancel;
    $('cancel').disabled = cancelingHere;
    $('retry').hidden = !stopped;
    $('statusBar').hidden = pct == null;
    $('statusBar').setAttribute('aria-valuenow', String(pct || 0));
    $('statusFill').style.width = `${pct || 0}%`;
    renderScript(v);
  } else {
    // 대본 전에는 마이크가 진행 표시를 겸합니다. 멈췄으면 마이크를 다시 눌러 이어서 합니다(끝난 단계는 건너뜀)
    const mic = $('mic');
    mic.disabled = !stopped;
    mic.classList.toggle('busy', liveActive);
    mic.title = stopped ? '누르면 끝난 단계는 건너뛰고 이어서 만듭니다' : '';
    mic.setAttribute('aria-label', stopped ? '더빙 이어서 만들기' : liveActive ? '더빙 만드는 중' : '더빙 대기');
    setCaption(stopped && !P.err ? `${text}\n마이크를 누르면 이어서 해요.` : text, cls);
    $('stageBar').hidden = pct == null;
    $('stageBar').setAttribute('aria-valuenow', String(pct || 0));
    $('stageFill').style.width = `${pct || 0}%`;
    $('stageCancel').hidden = !canCancel;
    $('stageCancel').disabled = cancelingHere;
  }

  $('actions').hidden = false;
  const noTab = P.job.tabId == null;
  $('overlayBtn').disabled = !done || noTab;
  $('overlayBtn').title = noTab ? '원래 영상 탭이 닫혀 있어요' : '원래 영상 탭의 플레이어 위에서 재생합니다';
  $('tabBtn').disabled = !done || isOpeningTabHere();
  $('subBtn').disabled = !done;
  $('subBtn').textContent = `자막 ${P.subs ? 'ON' : 'OFF'}`;
  $('subBtn').classList.toggle('on', P.subs);
  $('subBtn').setAttribute('aria-pressed', String(P.subs));
}

function renderScript(v) {
  const noTab = P.job?.tabId == null;
  const key = `${noTab ? '0' : '1'}:${JSON.stringify(v.script)}`;
  if (key === P.scriptKey) return;  // 그대로면 다시 그리지 않음(스크롤 유지)
  P.scriptKey = key;
  $('script').replaceChildren(...v.script.map((line) => {
    const far = line.target && (line.syllables < line.target * 0.5 || line.syllables > line.target * 1.5);
    const seek = () => { if (!noTab) toTab({ type: 'ksd-seek', t: line.t }); };
    const props = {
      class: noTab ? 'no-tab' : '',
      title: noTab
        ? `${line.syllables}음절 (알맞은 길이 ${line.target ?? '?'}음절) · 원래 영상 탭이 닫혀 있어요`
        : `${line.syllables}음절 (알맞은 길이 ${line.target ?? '?'}음절) · 누르면 영상이 이 위치로 갑니다`,
    };
    if (!noTab) {
      props.tabindex = '0';
      props.role = 'button';
      props.onclick = seek;
      props.onkeydown = (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          seek();
        }
      };
    }
    return h('li', props,
      h('span', { class: 'n', text: String(line.n) }),
      h('div', { class: 'en' }, h('span', { class: 't', text: fmt(line.t) }), line.en),
      h('div', { class: 'ko' }, line.ko, h('span', { class: `syl${far ? ' far' : ''}`, text: `${line.syllables}/${line.target ?? '?'}` })));
  }));
}

// ------------------------------------------------------------ 시작 전 선택: 구간·입모양
// 시각 글자 → 초. '1:23', '1:02:03', '83' 을 받습니다. 비었으면 '' , 잘못 쓰면 null
function parseTime(text) {
  const t = String(text || '').trim();
  if (!t) return '';
  if (!/^\d+(?::\d{1,2}){0,2}$/.test(t)) return null;
  const parts = t.split(':').map(Number);
  if (parts.slice(1).some((n) => n >= 60)) return null;
  return parts.reduce((acc, n) => acc * 60 + n, 0);
}

const isPart = () => $('opts').elements.range.value === 'part';

// '일부분'으로 바꾸면 두 칸이 비어 있을 때 지금 보는 위치부터 30초를 채워 둡니다(고쳐 쓸 수 있음)
async function onRangeChange() {
  $('partRow').hidden = !isPart();
  setErr('');
  if (!isPart() || $('startIn').value || $('endIn').value || !P.video) { render(); return; }
  const { vid, tabId } = P.video;
  const info = await sendTo(tabId, { type: 'ksd-video-info', vid });
  if (P.mode !== 'idle' || P.video?.vid !== vid || !isPart()) return;
  if (info && !info.moved && !info.ad && !$('startIn').value && !$('endIn').value) {
    const dur = info.duration;
    let start = Math.max(0, Math.floor(info.current_time || 0));
    if (dur && start > dur - CLIP_SEC) start = Math.max(0, Math.floor(dur) - CLIP_SEC);
    const end = start + CLIP_SEC;
    $('startIn').value = fmt(start);
    $('endIn').value = dur && end >= dur ? '' : fmt(end);
  }
  render();
}

// '현재 위치를 시작으로': 영상에서 지금 보는 위치를 시작 칸에 넣습니다. 끝이 그보다 앞이면 끝을 그 뒤 30초로 옮깁니다
async function useCurrentAsStart() {
  if (!P.video) return;
  const { vid, tabId } = P.video;
  const info = await sendTo(tabId, { type: 'ksd-video-info', vid });
  if (P.mode !== 'idle' || P.video?.vid !== vid) return;
  setErr('');
  if (!info) setErr('영상 위치를 읽지 못했어요. 영상 페이지를 새로고침한 뒤 다시 눌러 주세요.');
  else if (info.moved) setErr('다른 영상으로 넘어갔어요.');
  else if (info.ad) setErr('광고가 끝난 뒤 다시 눌러 주세요.');
  else {
    const start = Math.max(0, Math.floor(info.current_time || 0));
    $('startIn').value = fmt(start);
    const end = parseTime($('endIn').value);
    if (typeof end === 'number' && end <= start) {
      const next = start + CLIP_SEC;
      $('endIn').value = info.duration && next >= info.duration ? '' : fmt(next);
    }
  }
  render();
}

// 고른 구간: { start, end } 또는 { error }. end 가 null 이면 끝까지
function pickRange(info, snap) {
  if (!snap.part) return { start: 0, end: null };
  const start = parseTime(snap.startRaw);
  const end = parseTime(snap.endRaw);
  if (start === null || end === null) return { error: '시각은 1:23 이나 83(초)처럼 적어 주세요.' };
  const s = start === '' ? 0 : start;
  const e = end === '' ? null : end;
  const dur = info.duration;  // 모르면 null
  if (dur && s >= dur) return { error: `시작이 영상 길이(${fmt(dur)})보다 뒤예요.` };
  if (e != null && e <= s) return { error: '끝은 시작보다 뒤여야 해요.' };
  return { start: s, end: e != null && dur && e >= dur ? null : e };
}

// ------------------------------------------------------------ 시작·이어서 만들기

async function startDub() {
  if (!P.mode) return;
  const targetKey = currentKey();
  if (!targetKey || P.startingKeys.has(targetKey)) return;
  const idle = P.mode === 'idle';  // 기다리는 사이 다른 탭으로 옮겨도 누른 때의 영상·작업으로 합니다
  const tabId = idle ? P.video.tabId : P.job.tabId;
  // 비동기 대기 중 load() 가 입력칸을 비워도 사용자가 누른 시점의 선택값을 보존합니다
  const snap = {
    part: isPart(),
    startRaw: $('startIn').value,
    endRaw: $('endIn').value,
    lipsync: $('lipsyncIn').checked,
  };
  const jobSnapshot = idle ? null : { ...P.job };
  const vidSnapshot = idle ? P.video.vid : null;
  // 비행 중이던 옛 load() 응답이 새 시작·재시도의 watch 등록을 덮어쓰지 못하게 선제 취소합니다
  cancelPendingLoad();
  P.startingKeys.add(targetKey);
  setErr('');
  render();
  let req = null, err = '';
  try {
    if (idle) {
      const info = await sendTo(tabId, { type: 'ksd-video-info', vid: vidSnapshot });
      if (!info) err = '영상 위치를 읽지 못했어요. 영상 페이지를 새로고침한 뒤 다시 눌러 주세요.';
      else if (info.moved) err = '다른 영상으로 넘어갔어요. 지금 영상에서 다시 눌러 주세요.';
      else if (info.ad) err = '광고가 끝난 뒤 다시 눌러 주세요.';
      else if (info.is_live) err = '라이브 방송은 더빙할 수 없어요.';
      else {
        const range = pickRange(info, snap);
        if (range.error) err = range.error;
        else req = { vid: vidSnapshot, lipsync: snap.lipsync, start: range.start, end: range.end };
      }
    } else {
      // 멈춘 작업을 같은 구간·설정으로 다시 넣습니다(서버가 끝난 단계는 건너뜀). 구간은 작업 id(<영상>_<시작>-<끝|end>)에서 읽습니다
      const m = /_(\d+)-(\d+|end)$/.exec(jobSnapshot.id);
      if (m) req = { vid: vidOf(jobSnapshot.id), lipsync: !!jobSnapshot.lipsync, start: +m[1], end: m[2] === 'end' ? null : +m[2] };
    }
    if (req) {
      const r = await api('POST', '/api/jobs', {
        url: `https://www.youtube.com/watch?v=${req.vid}`, start: req.start, end: req.end, lipsync: req.lipsync,
      });
      if (r.ok && r.data.job_id) {
        // 명시적 시작·이어서 재시도 시 새 감시 세대 토큰으로 갱신해 이전 오류 응답과의 레이스를 차단합니다
        noteState(r.data, { resetWatch: true });
        sendTo(tabId, { type: 'ksd-attach', job_id: r.data.job_id, lipsync: req.lipsync });
        if (idle && currentKey() === targetKey) P.sent = { vid: req.vid, at: Date.now() };
      } else {
        err = errText(r);
      }
    }
  } finally {
    P.startingKeys.delete(targetKey);
  }
  if (currentKey() === targetKey) setErr(err);
  load();
}

async function cancelDub() {
  if (!P.job || !JOB_ID_RE.test(P.job.id)) return;
  const targetKey = currentKey();
  if (!targetKey || P.cancelingKeys.has(targetKey)) return;
  const job = { ...P.job };
  cancelPendingLoad();
  P.cancelingKeys.add(targetKey);
  setErr('');
  render();
  let r;
  try {
    r = await api('POST', `/api/jobs/${job.id}/cancel`, { lipsync: !!job.lipsync });
  } finally {
    P.cancelingKeys.delete(targetKey);
  }
  if (!r.ok) {
    if (currentKey() === targetKey) setErr(errText(r));
    render();
    P.timer = setTimeout(load, 2500);
    return;
  }
  // 취소 직전에 이미 완료(state==='done')된 응답이면 noteState 로 새 탭 열기까지 처리하고, 그 외만 감시 해제
  if (r.data?.job_id) {
    noteState(r.data, { allowUnwatch: true });
  } else {
    chrome.runtime.sendMessage({ type: 'ksd-unwatch', job_id: job.id, lipsync: !!job.lipsync }).catch(() => {});
  }
  if (r.data?.state === 'done') {
    sendTo(job.tabId, { type: 'ksd-attach', job_id: job.id, lipsync: !!job.lipsync });
    load();
    return;
  }
  // 취소됐으면 시작 전 화면(영상 전체·일부분 선택)으로 돌아갑니다. 취소한 구간·입모양은 선택칸에 그대로 채워 둡니다
  const m = /_(\d+)-(\d+|end)$/.exec(job.id);
  if (m) P.restore = { vid: vidOf(job.id), start: +m[1], end: m[2] === 'end' ? null : +m[2], lipsync: !!job.lipsync };
  if (job.tabId != null) await sendTo(job.tabId, { type: 'ksd-detach', job_id: job.id, lipsync: !!job.lipsync });
  load();
}

const render = () => (P.mode === 'job' ? renderJob() : renderIdle());

// ------------------------------------------------------------ 결과 버튼
async function openResultTab() {
  if (!P.job || !JOB_ID_RE.test(P.job.id)) return;
  const targetKey = currentKey();
  if (!targetKey || P.openingTabKeys.has(targetKey)) return;
  const job = { ...P.job };
  P.openingTabKeys.add(targetKey);
  setErr('');
  render();
  try {
    // 주소의 ?t= 값은 서버를 켤 때마다 바뀌므로 열기 직전에 최신 완료 상태를 확인하고 받습니다
    const r = await api('GET', `/api/jobs/${job.id}?lipsync=${job.lipsync ? 1 : 0}`);
    const url = r.ok && r.data.state === 'done' ? r.data.play_url : null;
    if (!url) {
      if (currentKey() === targetKey) { setErr(r.ok ? '결과 영상이 아직 없어요.' : errText(r)); }
      return;
    }
    // 자막을 켜 두었으면 서비스 워커가 자막을 켠 화면으로 엽니다(영상 탭 바로 옆)
    const resp = await chrome.runtime.sendMessage({ type: 'ksd-open-tab', url, nearTabId: job.tabId }).catch(() => null);
    if (!resp?.ok && currentKey() === targetKey) { setErr('새 탭을 열지 못했어요.'); }
  } finally {
    P.openingTabKeys.delete(targetKey);
    render();
  }
}

function openOverlay() {
  if (!P.job || P.job.tabId == null) return;
  chrome.tabs.update(P.job.tabId, { active: true })
    .then((tab) => {
      if (tab?.windowId != null) chrome.windows.update(tab.windowId, { focused: true }).catch(() => {});
    })
    .catch(() => {});  // 결과 탭 등 다른 탭·창에서 눌렀으면 영상 탭으로
  toTab({ type: 'ksd-open-result' });
}

// 켬/끔은 저장소(subs)에 둡니다: 영상 위 재생 화면은 바로 따르고, 열린 결과 탭은 서비스 워커가 바꾸고, 새 탭은 그 값으로 열립니다
function toggleSubs() {
  chrome.storage.local.set({ subs: !P.subs });
}

$('mic').addEventListener('click', startDub);
$('retry').addEventListener('click', startDub);
$('cancel').addEventListener('click', cancelDub);
$('stageCancel').addEventListener('click', cancelDub);
$('opts').addEventListener('change', (e) => { if (e.target.name === 'range') onRangeChange(); });
$('opts').addEventListener('submit', (e) => e.preventDefault());
$('nowBtn').addEventListener('click', useCurrentAsStart);
$('partRow').addEventListener('keydown', (e) => {  // 시각 칸에서 Enter
  if (e.key === 'Enter' && e.target.tagName === 'INPUT') { e.preventDefault(); startDub(); }
});
$('overlayBtn').addEventListener('click', openOverlay);
$('tabBtn').addEventListener('click', openResultTab);
$('subBtn').addEventListener('click', toggleSubs);
chrome.storage.onChanged.addListener((changes, area) => {
  if (area === 'local') {
    if (changes.server) {
      P.lastState = {};
      P.followed = '';
      P.sent = null;
      P.lastKey = '';
      load();
      return;
    }
    if (changes.subs) { P.subs = changes.subs.newValue === true; render(); }
    return;
  }
  if (area === 'session') {
    // watch·opened:* 같은 백그라운드 추적 항목은 패널 리로드를 유발하지 않게 무시합니다
    if (Object.keys(changes).some((k) => k === 'last' || k.startsWith('tab_'))) load();
  }
});
chrome.tabs.onActivated.addListener(() => load());
window.addEventListener('focus', () => load());
$('settingsBtn').addEventListener('click', () => chrome.runtime.openOptionsPage());  // 시연판: 서버 주소(이 PC / Tailscale 데스크톱)
load();
