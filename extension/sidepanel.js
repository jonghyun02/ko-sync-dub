// 사이드 패널(더빙 에이전트 대화창).
// 1) 시작 전: 유튜브 영상·쇼츠나 인스타그램 릴스를 보며 요구사항(구간·말투·용어·입모양)을 말하면 에이전트가 더빙을 시작한다.
// 2) 대본: 받기·분리·받아쓰기·번역까지 하고 멈추면, 대본을 보며 대화로 다듬는다.
// 3) 만들기: '이대로 만들어'(또는 버튼)로 목소리·입모양을 만들고, 결과를 본 뒤에도 계속 고칠 수 있다.
// 서버는 이 PC(127.0.0.1) 또는 Tailscale 로 이어진 데스크톱(settings.js). 끝나면 결과 재생 화면을 새 탭으로 연다.
const START_HINT = 'docker compose up -d';
const $ = (id) => document.getElementById(id);
// 작업 id(<영상 id>_<시작>-<끝>)에서 영상 id. 인스타 영상 id('ig.<코드>')는 길이가 다르고 '_' 도 들어간다
const vidOf = (jobId) => String(jobId).replace(/_\d+-(?:\d+|end)$/, '');

const P = {
  mode: null,          // 'intake' | 'job'
  job: null,           // 작업 모드: { id, lipsync, tabId, ... }
  intake: null,        // 시작 전 모드: { vid, title, tabId }
  view: null,
  timer: null,
  scriptKey: '',
  chatKey: '',
  sending: false,
  rendering: false,
  err: '',
  seq: 0,
  awaitStart: null,    // 시작 전 대화를 보낸 { vid, sentAt(초) }: 그 뒤에 시작된 작업으로 넘어간다
  seenStarted: new Set(),  // 이미 따라갔거나 따라가지 않기로 한 시작 기록(started.time)
  skipStarted: null,   // '＋새 구간'으로 돌아온 영상: 남아 있는 시작 기록을 따라가지 않는다
  lipsync: {},         // 작업별 '입모양까지' 선택(패널에서 바꾼 것)
  followed: '',        // 진행 중인 작업을 유튜브 버튼에도 붙였는지
  server: KSD_LOCAL_SERVER,
  lastState: {},       // 작업·입모양별 마지막으로 본 상태: 진행 중 → 완료로 바뀌는 순간 새 탭을 연다
  audio: null,         // 지금 재생 중인 줄 미리듣기
};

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

async function api(method, path, body) {
  P.server = (await ksdSettings()).server;
  try {
    const r = await fetch(P.server + path, {
      method,
      headers: { 'Content-Type': 'application/json', 'X-Dubapp': '1' },
      body: body ? JSON.stringify(body) : undefined,
      cache: 'no-store',
    });
    return { ok: r.ok, status: r.status, data: await r.json().catch(() => ({})) };
  } catch (e) {
    return { ok: false, status: 0, data: {} };
  }
}
const errText = (r) => {
  if (r.status !== 0) return r.data?.error || `서버 오류 (${r.status})`;
  if (ksdIsLocal(P.server)) return `더빙 서버가 꺼져 있어요. 저장소 폴더에서 ${START_HINT} 로 켜 주세요.`;
  return `데스크톱 더빙 서버(${P.server})에 닿지 않아요. 데스크톱에서 더빙 서버가 켜져 있는지, `
    + '두 기기 모두 Tailscale 이 연결돼 있는지 확인해 주세요. 주소는 오른쪽 위 ⚙ 에서 바꿀 수 있어요.';
};

// 진행 중이던 작업이 완료로 바뀌면 서비스 워커에 알린다(결과 재생 화면을 새 탭으로 연다. 영상 탭도 같은 걸 알리므로 한 번만 열림).
// 진행 중인 작업은 서비스 워커에도 알려 둔다: 이 대화창이 다른 영상으로 넘어가도 서비스 워커가 끝날 때까지 지켜본다.
function noteState(st) {
  if (!st?.job_id) return;
  const key = `${st.job_id}:${st.lipsync ? 1 : 0}`;
  const last = P.lastState[key];
  // 한참 전에 본 '진행 중'은 쓰지 않는다(그사이 끝났으면 서비스 워커가 이미 열었다)
  const prev = last && Date.now() - last.at < 60000 ? last.state : null;
  P.lastState[key] = { state: st.state, at: Date.now() };
  if (st.state === 'running' || st.state === 'queued') {
    chrome.runtime.sendMessage({ type: 'ksd-watch', job_id: st.job_id, lipsync: !!st.lipsync }).catch(() => {});
  }
  if ((prev === 'running' || prev === 'queued') && st.state === 'done' && st.play_url) {
    chrome.runtime.sendMessage({ type: 'ksd-done', job_id: st.job_id, lipsync: !!st.lipsync,
      finished: st.finished || 0, play_url: st.play_url }).catch(() => {});
  }
}

function sendTo(tabId, msg) {
  if (tabId == null) return Promise.resolve(null);
  return chrome.tabs.sendMessage(tabId, msg).catch(() => null);
}
// 작업 id 를 같이 보내 유튜브 쪽이 지금 영상의 작업인지 확인하게 한다
const toTab = (msg) => sendTo(P.job?.tabId, { ...msg, job_id: P.job.id, lipsync: P.job.lipsync });

// ------------------------------------------------------------ 무엇을 보여 줄지
async function pick() {
  const all = await chrome.storage.session.get(null);
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const here = tab && all[`tab_${tab.id}`];
  if (here?.none) return here.vid ? { mode: 'intake', intake: { vid: here.vid, title: here.title || '', tabId: tab.id } } : null;
  if (here) return { mode: 'job', job: here };
  return all.last ? { mode: 'job', job: all.last } : null;  // 영상 탭이 아니면 마지막으로 본 작업
}

// ------------------------------------------------------------ 불러오기
async function load() {
  clearTimeout(P.timer);
  const seq = ++P.seq;  // 겹친 불러오기에서 늦게 온 옛 응답은 버린다
  const what = await pick();
  if (seq !== P.seq) return;
  if (!what) {
    P.mode = null;
    showEmpty('유튜브 영상·쇼츠나 인스타그램 릴스를 열고 오른쪽 아래 "한국어 더빙" 버튼을 누르세요.\n여기서 구간과 말투 같은 요구사항을 말하면 대본까지 만들어 드리고, 대본을 함께 다듬은 뒤 더빙을 만듭니다.');
    return;
  }
  const key = what.mode === 'job' ? `job:${what.job.id}` : `intake:${what.intake.vid}`;
  if (key !== P.lastKey) {
    P.lastKey = key;
    P.scriptKey = P.chatKey = '';
    P.err = '';
  }
  P.mode = what.mode;
  if (what.mode === 'intake') {
    // 다른 영상(또는 작업 화면)으로 옮겼으면 앞 영상에서 기다리던 것은 놓는다(입력창이 잠긴 채 남지 않게)
    if (P.awaitStart && P.awaitStart.vid !== what.intake.vid) P.awaitStart = null;
    P.intake = what.intake;
    P.job = null;
    const r = await api('GET', `/api/videos/${P.intake.vid}/chat`);
    if (seq !== P.seq) return;
    if (!r.ok) { showEmpty(errText(r)); P.timer = setTimeout(load, 5000); return; }
    P.view = r.data;
    followStarted(r.data);
    renderIntake();
    P.timer = setTimeout(load, P.view.busy || waiting() ? 1500 : 8000);
    return;
  }
  P.awaitStart = null;
  const job = { ...what.job };
  if (job.id in P.lipsync) job.lipsync = P.lipsync[job.id];
  P.job = job;
  P.intake = null;
  const r = await api('GET', `/api/jobs/${job.id}/chat?lipsync=${job.lipsync ? 1 : 0}`);
  if (seq !== P.seq || (r.ok && r.data.job_id !== P.job.id)) return;
  if (!r.ok) { showEmpty(errText(r)); P.timer = setTimeout(load, 5000); return; }
  P.view = r.data;
  noteState(P.view.job);
  // 대화로 '만들어'라고 해서 서버가 작업을 돌리기 시작하면 유튜브 버튼에도 진행률이 나오게 붙인다
  const runKey = `${job.id}:${job.lipsync}`;
  if (P.view.in_use && P.followed !== runKey) { P.followed = runKey; toTab({ type: 'ksd-attach' }); }
  if (!P.view.in_use && P.followed === runKey) P.followed = '';
  renderJob();
  const st = P.view.job?.state;
  const active = P.view.busy || P.view.in_use || st === 'running' || st === 'queued' || P.view.preview?.status === 'running'
    || (P.view.preview?.waiting || []).length > 0;
  P.timer = setTimeout(load, active ? 1500 : 8000);
}

function showEmpty(text) {
  $('main').hidden = true;
  $('empty').hidden = false;
  $('empty').textContent = text;
  $('jobTitle').textContent = '';
  $('jobMeta').textContent = '';
  $('newBtn').hidden = true;
}

function showMain() {
  $('empty').hidden = true;
  $('main').hidden = false;
}

// ------------------------------------------------------------ 시작 전(요구사항 받기)
const waiting = () => !!P.awaitStart && P.awaitStart.vid === P.intake?.vid;

function followStarted(v) {
  const s = v.started;
  const vid = P.intake.vid;
  if (P.skipStarted === vid) {  // '＋새 구간'으로 왔으면 남아 있는 시작 기록은 따라가지 않는다
    P.skipStarted = null;
    if (s?.time) P.seenStarted.add(s.time);
  }
  let go = false;
  if (waiting() && !v.busy) {
    // 이번 말의 처리가 끝남: 보낸 뒤에 시작된 작업이면 따라간다(답만 했으면 기다림만 푼다)
    go = !!(s?.job_id && s.time >= P.awaitStart.sentAt - 2);
    P.awaitStart = null;
  } else if (!P.awaitStart && s?.job_id && !P.seenStarted.has(s.time) && Date.now() / 1000 - s.time < 60) {
    go = true;  // 처리 중에 패널을 닫았다 열었음: 방금 시작된 작업으로 한 번 따라간다
  }
  if (s?.time) P.seenStarted.add(s.time);
  if (go) {  // 유튜브 버튼을 그 작업에 붙이면 저장소가 바뀌고 이 패널도 작업 모드로 넘어간다
    P.lipsync[s.job_id] = !!s.lipsync;
    sendTo(P.intake.tabId, { type: 'ksd-attach', job_id: s.job_id, lipsync: !!s.lipsync });
  }
}

function renderIntake() {
  const v = P.view;
  showMain();
  $('newBtn').hidden = true;
  $('jobTitle').textContent = P.intake.title || P.intake.vid;
  $('jobMeta').textContent = '새 더빙 · 요구사항을 말해 주세요';
  $('guide').hidden = true;
  $('scriptWrap').hidden = true;
  $('undo').hidden = true;
  const key = JSON.stringify(['intake', P.intake.vid, v.messages?.length, v.busy, v.detail, P.err, (v.jobs || []).length, waiting()]);
  if (key !== P.chatKey) {
    P.chatKey = key;
    const nodes = [];
    nodes.push(h('div', { class: 'chat-intro', text: '어떻게 더빙할지 말해 주세요. 구간, 말투, 용어, 입모양 여부를 한 번에 말해도 돼요. 대본이 나오면 같이 다듬은 뒤에 목소리를 만들어요.' }));
    nodes.push(h('div', { class: 'chips' }, [
      '지금부터 30초, 친근한 반말로 더빙해줘',
      '처음부터 1분, 차분한 다큐 내레이션처럼',
      '지금부터 1분, 전문 용어는 영어 그대로, 입모양은 빼고',
    ].map((t) => h('button', { class: 'chip', text: t, onclick: () => { $('input').value = t; $('input').focus(); } }))));
    const jobs = (v.jobs || []).filter((j) => j.state && j.state !== 'new');
    if (jobs.length) {
      const label = { done: '완료', script: '대본 확인 중', running: '진행 중', queued: '대기', error: '멈춤', canceled: '취소' };
      nodes.push(h('div', { class: 'chat-intro', text: '이 영상에서 만든 더빙' }));
      nodes.push(h('div', { class: 'jobs' }, jobs.map((j) => h('button', {
        class: 'chip',
        text: `${rangeText(j.start, j.end)} · 입모양 ${j.lipsync ? 'O' : 'X'} · ${label[j.state] || j.state}`,
        onclick: () => { P.lipsync[j.job_id] = !!j.lipsync; sendTo(P.intake.tabId, { type: 'ksd-attach', job_id: j.job_id, lipsync: !!j.lipsync }); },
      }))));
    }
    nodes.push(...(v.messages || []).map(msgNode));
    if (v.busy) nodes.push(h('div', { class: 'msg agent busy', text: `${v.detail || '생각하는 중'}…` }));
    else if (waiting()) nodes.push(h('div', { class: 'msg agent busy', text: '더빙을 시작하는 중…' }));
    if (P.err) nodes.push(h('div', { class: 'msg agent error', text: P.err }));
    $('chat').replaceChildren(...nodes);
    $('chat').scrollTop = $('chat').scrollHeight;
  }
  $('renderText').textContent = '';
  $('renderText').className = 'render-text';
  for (const id of ['renderBtn', 'cancelBtn', 'lsWrap']) $(id).hidden = true;
  const locked = v.busy || P.sending || waiting();
  $('input').disabled = locked;
  $('send').disabled = locked;
  $('input').placeholder = '예: 지금부터 30초, 반말로, action 은 작용으로';
}

// ------------------------------------------------------------ 작업(대본 다듬기·만들기)
function renderJob() {
  const v = P.view;
  showMain();
  $('newBtn').hidden = false;
  $('jobTitle').textContent = v.title || P.job.title || P.job.id;
  $('jobMeta').textContent = `${rangeText(v.start, v.end)} · 입모양 ${P.job.lipsync ? 'O' : 'X'}`;
  $('scriptWrap').hidden = false;
  $('undo').hidden = false;
  renderGuide(v.guide);
  renderScript(v);
  renderChat(v);
  renderBar(v);
  const locked = v.busy || P.sending || !v.script || !v.ready || v.in_use;
  $('input').disabled = locked;
  $('send').disabled = locked;
  $('undo').disabled = locked || !v.can_undo;
  $('input').placeholder = !v.script || !v.ready ? '대본이 나오면 대화할 수 있어요'
    : v.in_use ? '더빙을 만드는 동안은 기다려 주세요'
      : "예: 3번 줄 더 짧게 / action 은 '작용'으로 / 전체를 반말로 / 이대로 만들어";
}

function renderGuide(g) {
  const el = $('guide');
  if (!g) { el.hidden = true; return; }
  const terms = Object.entries(g.glossary || {});
  el.replaceChildren(
    g.speech_level ? h('span', {}, h('b', { text: '말투 ' }), g.speech_level) : null,
    terms.length ? h('span', {}, g.speech_level ? ' · ' : '', h('b', { text: '용어 ' }),
      terms.slice(0, 8).map(([en, ko]) => `${en}=${ko}`).join(', ') + (terms.length > 8 ? ` 외 ${terms.length - 8}개` : '')) : null,
  );
  el.title = (g.rules || []).map((r) => `· ${r}`).join('\n');
  el.hidden = !g.speech_level && !terms.length;
}

function lastChangedIds(v) {
  const last = [...(v.messages || [])].reverse().find((m) => m.role === 'agent' && m.action !== 'status');
  return new Set((last?.changes || []).map((c) => c.id));
}

function renderScript(v) {
  const el = $('script');
  const recent = lastChangedIds(v);
  const pv = v.preview || {};
  const key = JSON.stringify([v.script, [...recent], v.job?.stage_label, pv.status, pv.ids, pv.waiting, v.in_use,
    v.preview_available]);
  if (key === P.scriptKey) return;  // 그대로면 다시 그리지 않음(스크롤 유지)
  P.scriptKey = key;
  if (!v.script) {
    const st = v.job || {};
    const doing = st.state === 'running' ? ` 지금: ${st.stage_label || '준비'}` : '';
    el.replaceChildren(h('li', { class: 'chat-intro', text: `번역이 끝나면 대본이 여기에 나와요.${doing}` }));
    return;
  }
  const making = new Set(pv.status === 'running' ? pv.ids || [] : []);
  const waiting = new Set(pv.waiting || []);
  const stopped = new Set(pv.status === 'failed' ? pv.ids || [] : []);
  const canMake = v.preview_available !== false && !v.in_use;
  el.replaceChildren(...v.script.map((line) => {
    const far = line.target && (line.syllables < line.target * 0.5 || line.syllables > line.target * 1.5);
    return h('li', {
      class: [line.pending && v.rendered ? 'pending' : '', recent.has(line.n) ? 'recent' : ''].join(' ').trim(),
      title: `${line.syllables}음절 (알맞은 길이 ${line.target ?? '?'}음절)`,
      onclick: () => toTab({ type: 'ksd-seek', t: line.t }),
    },
    h('span', { class: 'n', text: String(line.n) }),
    h('div', { class: 'en' }, h('span', { class: 't', text: fmt(line.t) }), line.en),
    h('div', { class: 'ko' }, line.ko, h('span', { class: `syl${far ? ' far' : ''}`, text: `${line.syllables}/${line.target ?? '?'}` }),
      voiceBtn(line, { making, waiting, stopped, canMake })));
  }));
}

// 줄 미리듣기: 고친 줄은 서버가 그 줄만 MOSS-TTS 로 합성해 둔다(▶). 없으면 ♪ 로 만들어 달라고 한다(모델을 올리느라 1분쯤).
function voiceBtn(line, st) {
  const stop = (fn) => (e) => { e.stopPropagation(); fn(); };
  if (line.audio) return h('button', { class: 'say', title: '이 줄 목소리 듣기', text: '▶', onclick: stop(() => playLine(line.audio)) });
  if (st.making.has(line.n)) return h('span', { class: 'say busy', text: '목소리 만드는 중…' });
  if (st.waiting.has(line.n)) return h('span', { class: 'say busy', title: '그래픽카드가 비면 만들어요', text: '목소리 기다리는 중' });
  if (line.audio_failed) {
    return h('span', { class: 'say fail', title: '이 대사로는 목소리가 나오지 않았어요. 대사를 조금 바꿔 달라고 말해 주세요.', text: '목소리 실패' });
  }
  if (!st.canMake) return null;
  const again = st.stopped.has(line.n);
  return h('button', { class: `say${again ? ' fail' : ''}`, title: again ? '목소리를 만들다 멈췄어요. 다시 만들기' : '이 줄 목소리 만들어 듣기(1분쯤)',
    text: again ? '♪ 다시' : '♪', onclick: stop(() => previewLine(line.n)) });
}

// 노트북(Tailscale)에서는 서버가 http 라 확장 페이지의 <audio> 가 막힐 수 있어서, 받아서 Blob 으로 재생한다
async function playLine(url) {
  if (P.audio) { P.audio.pause(); URL.revokeObjectURL(P.audio.src); }
  try {
    const r = await fetch(url, { cache: 'no-store' });
    if (!r.ok) throw new Error(String(r.status));
    P.audio = new Audio(URL.createObjectURL(await r.blob()));
    await P.audio.play();
  } catch (e) {
    P.err = '소리를 재생하지 못했어요.'; P.chatKey = ''; load();
  }
}

async function previewLine(n) {
  if (!P.job) return;
  const r = await api('POST', `/api/jobs/${P.job.id}/preview`, { ids: [n] });
  if (!r.ok) { P.err = errText(r); P.chatKey = ''; }
  P.scriptKey = '';
  load();
}

function msgNode(m) {
  if (m.role === 'user') return h('div', { class: 'msg user', text: m.text });
  if (m.action === 'status') {
    return h('div', { class: `msg agent status${m.state === 'error' ? ' err' : ''}`, text: m.text });
  }
  const changes = m.changes || [];
  const req = m.request;
  return h('div', { class: `msg agent${m.action === 'error' ? ' error' : ''}` },
    m.text,
    req ? h('div', { class: 'req', text: `구간 ${rangeText(req.start, req.end)} · 입모양 ${req.lipsync ? 'O' : 'X'}${req.style ? ` · 번역: ${req.style}` : ''}` }) : null,
    changes.length ? h('ul', { class: 'changes' },
      changes.slice(0, 8).map((c) => h('li', {},
        h('span', { class: 'no', text: `${c.id}번` }),
        h('span', { class: 'before', text: c.before }), ' → ',
        h('span', { class: 'after', text: c.after }))),
      (m.changed_total || changes.length) > 8 ? h('li', { text: `외 ${(m.changed_total || changes.length) - 8}줄` }) : null) : null,
    m.note ? h('div', { class: 'note', text: m.note }) : null);
}

function renderChat(v) {
  const el = $('chat');
  const msgs = v.messages || [];
  const st = v.job || {};
  const progress = v.in_use || st.state === 'running' || st.state === 'queued'
    ? (st.state === 'queued' ? '앞 작업이 끝나길 기다리는 중' : `${st.stage_label || '준비'} ${Math.round(st.percent || 0)}%${st.detail ? ` · ${st.detail}` : ''}`)
    : '';
  const key = JSON.stringify([msgs.length, v.busy, v.detail, P.err, progress]);
  if (key === P.chatKey) return;
  P.chatKey = key;
  const nodes = msgs.map(msgNode);
  if (!msgs.length && v.script) {
    nodes.push(h('div', { class: 'chat-intro', text: '대본을 보면서 고치고 싶은 걸 말해 주세요. 괜찮으면 "이대로 만들어"라고 하면 돼요.' }));
  }
  if (progress) nodes.push(h('div', { class: 'msg agent busy', text: progress }));
  if (v.busy) nodes.push(h('div', { class: 'msg agent busy', text: `${v.detail || '생각하는 중'}…` }));
  if (P.err) nodes.push(h('div', { class: 'msg agent error', text: P.err }));
  el.replaceChildren(...nodes);
  el.scrollTop = el.scrollHeight;
}

function renderBar(v) {
  const text = $('renderText');
  const btn = $('renderBtn');
  const st = v.job || {};
  text.className = 'render-text';
  text.textContent = '';
  btn.hidden = true;
  btn.onclick = null;
  btn.title = '';
  $('cancelBtn').hidden = true;
  $('lsWrap').hidden = true;
  $('overlayBtn').hidden = true;
  if (v.in_use || st.state === 'running' || st.state === 'queued') {
    const making = (st.stages || []).some((s) => s.key === 'tts' && s.status !== 'pending');
    text.textContent = st.state === 'queued' ? '차례를 기다리는 중' : making ? '더빙 만드는 중' : '대본 만드는 중';
    $('cancelBtn').hidden = false;
    return;
  }
  const show = (label, onclick, cls = 'render-text') => {
    text.className = cls;
    btn.hidden = false;
    btn.textContent = label;
    btn.disabled = v.busy || P.rendering;
    btn.onclick = onclick;
  };
  if (!v.script || !v.ready) {  // 대본 전에 멈춤(받기 실패 등)
    if (st.state === 'error' || st.state === 'canceled') {
      text.textContent = st.error || '대본을 만들다 멈췄어요.';
      show('다시 시도', renderJob_, 'render-text err');
    }
    return;
  }
  const n = (v.script || []).filter((l) => l.pending).length;
  const lsBox = () => {
    $('lsWrap').hidden = false;
    $('ls').checked = !!P.job.lipsync;
    $('ls').disabled = v.busy || P.rendering;
  };
  if (!v.rendered && st.state !== 'done') {  // 대본만 나온 상태: 확인하고 만들기
    lsBox();
    if (st.state === 'error' || st.state === 'canceled') {
      text.textContent = st.error || '만들다 멈췄어요.';
      show('다시 만들기', renderJob_, 'render-text err');
    } else {
      text.textContent = '대본을 확인하고 만들어 주세요.';
      show('이대로 만들기', renderJob_);
    }
    return;
  }
  if (st.state === 'error' || st.state === 'canceled') {
    lsBox();
    text.textContent = `${st.error || '만들다 멈췄어요.'}${n ? ` (고친 ${n}줄도 함께 반영해요)` : ''}`;
    show(n ? '더빙에 반영' : '이어서 만들기', renderJob_, 'render-text err');
    return;
  }
  if (v.script_dirty) {
    lsBox();
    text.textContent = n ? `고친 ${n}줄이 아직 소리에 반영되지 않았어요.` : '이 설정으로는 아직 만들지 않았어요.';
    show(n ? '더빙에 반영' : '만들기', renderJob_, 'render-text warn');
    return;
  }
  if (st.state === 'done') {
    text.textContent = '더빙이 지금 대본과 같아요.';
    btn.hidden = false;
    btn.textContent = '▶ 결과 보기';
    btn.title = '더빙 서버의 결과 화면을 새 탭으로 엽니다';
    btn.disabled = false;
    btn.onclick = openResultTab;
    // 원래 영상 탭이 열려 있으면 그 플레이어 위에서도 볼 수 있다
    $('overlayBtn').hidden = P.job?.tabId == null;
  }
}

async function openResultTab() {
  // 주소의 ?t= 값은 서버를 켤 때마다 바뀌므로 열기 직전에 새로 받는다
  const r = await api('GET', `/api/jobs/${P.job.id}?lipsync=${P.job.lipsync ? 1 : 0}`);
  const url = r.ok && r.data.state === 'done' ? r.data.play_url : P.view?.job?.play_url;
  if (!url) { P.err = r.ok ? '결과 영상이 아직 없어요.' : errText(r); P.chatKey = ''; load(); return; }
  const resp = await chrome.runtime.sendMessage({ type: 'ksd-open-tab', url }).catch(() => null);
  if (!resp?.ok) { P.err = '새 탭을 열지 못했어요.'; P.chatKey = ''; load(); }
}

// ------------------------------------------------------------ 보내기·만들기
async function send() {
  const text = $('input').value.trim();
  if (!text || P.sending) return;
  P.sending = true;
  P.err = '';
  $('send').disabled = true;
  let r;
  if (P.mode === 'intake' && P.intake) {
    const info = await sendTo(P.intake.tabId, { type: 'ksd-video-info', vid: P.intake.vid });
    if (!info) {
      r = { ok: false, status: 409, data: { error: '영상 위치를 읽지 못했어요. 영상 페이지를 새로고침한 뒤 다시 말해 주세요.' } };
    } else if (info.moved) {  // 쓰는 사이 쇼츠·릴스를 넘김: 대화창이 곧 새 영상으로 바뀐다
      r = { ok: false, status: 409, data: { error: '다른 영상으로 넘어갔어요. 지금 영상에서 다시 보내 주세요.' } };
    } else if (info.ad) {
      r = { ok: false, status: 409, data: { error: '광고가 끝난 뒤 다시 말해 주세요(지금 위치를 알 수 없어요).' } };
    } else {
      const vid = P.intake.vid;
      const sentAt = Date.now() / 1000;
      r = await api('POST', `/api/videos/${vid}/chat`, {
        message: text, title: info.title || P.intake.title, current_time: info.current_time,
        duration: info.duration, is_live: !!info.is_live, platform: info.platform || 'youtube',
      });
      if (r.ok) P.awaitStart = { vid, sentAt };
    }
  } else if (P.mode === 'job' && P.job) {
    r = await api('POST', `/api/jobs/${P.job.id}/chat`, { message: text, lipsync: P.job.lipsync });
  }
  P.sending = false;
  if (r?.ok) $('input').value = '';
  else if (r) P.err = errText(r);
  P.chatKey = '';
  load();
}

async function renderJob_() {
  if (!P.job || P.rendering) return;
  P.rendering = true;
  $('renderBtn').disabled = true;
  await toTab({ type: 'ksd-close-overlay' });  // 결과를 재생 중이면 파일을 바꿀 수 없다
  await new Promise((res) => setTimeout(res, 400));
  const r = await api('POST', `/api/jobs/${P.job.id}/render`, { lipsync: P.job.lipsync });
  P.rendering = false;
  if (r.ok) toTab({ type: 'ksd-attach' });  // 유튜브 버튼도 진행률 표시
  else { P.err = errText(r); P.chatKey = ''; }
  load();
}

async function cancelJob() {
  if (!P.job) return;
  $('cancelBtn').disabled = true;
  const r = await api('POST', `/api/jobs/${P.job.id}/cancel`, { lipsync: P.job.lipsync });
  $('cancelBtn').disabled = false;
  if (!r.ok) { P.err = errText(r); P.chatKey = ''; }
  load();
}

async function undo() {
  if (!P.job || P.sending) return;
  P.sending = true;
  P.err = '';
  $('undo').disabled = true;
  const r = await api('POST', `/api/jobs/${P.job.id}/undo`, {});
  P.sending = false;
  if (!r.ok) P.err = errText(r);
  P.chatKey = '';
  load();
}

function newRange() {
  // 이 영상의 다른 구간을 새로: 유튜브 쪽 작업 연결을 풀면 저장소가 바뀌고 시작 전 대화로 넘어간다
  if (!P.job) return;
  P.skipStarted = vidOf(P.job.id);
  toTab({ type: 'ksd-detach' });
}

$('send').addEventListener('click', send);
$('undo').addEventListener('click', undo);
$('overlayBtn').addEventListener('click', () => { if (P.job) toTab({ type: 'ksd-open-result' }); });
$('settingsBtn').addEventListener('click', () => chrome.runtime.openOptionsPage());
$('cancelBtn').addEventListener('click', cancelJob);
$('newBtn').addEventListener('click', newRange);
$('ls').addEventListener('change', () => {
  if (!P.job) return;
  P.lipsync[P.job.id] = $('ls').checked;
  P.scriptKey = P.chatKey = '';
  load();
});
$('input').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {  // 한글 조합 중 Enter 는 글자 확정
    e.preventDefault();
    send();
  }
});
chrome.storage.onChanged.addListener((_changes, area) => { if (area === 'session' || area === 'local') load(); });
chrome.tabs.onActivated.addListener(() => load());
window.addEventListener('focus', () => load());
load();
