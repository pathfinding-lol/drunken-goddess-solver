/* Reflux Solver UI. Vanilla JS, no build step, talks only to the local server. */
(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);

  const CARDS = [
    { key: 'check', name: 'Check', req: 'needs 1 / 13 / 25 / 37', desc: 'Reveal a glass. Lv.2+ can reveal a second glass.' },
    { key: 'doubleFist', name: 'Double-Fist', req: 'needs 2 / 14 / 26 / 38', desc: 'Drink two glasses. Lv.2+ may halve the alcohol gain.' },
    { key: 'coolOff', name: 'Cool Off', req: 'needs 2 / 14 / 26 / 38', desc: '-8 alcohol (-10 at MAX); max -3 / -2 / -1 / -1. Self-destruct at max 0.' },
    { key: 'demonsBlessing', name: "Demon's Blessing", req: 'needs 10 / 22 / 34 / 46', desc: 'Multiply one glass: x2 / x3 / x4 / x5, and reveal it.' },
    { key: 'bell', name: 'Bell of Confusion', req: 'needs 10 / 22 / 34 / 46', desc: 'Femme drinks two glasses: 50 / 70 / 90 / 100%.' },
    { key: 'breakthrough', name: 'Breakthrough', req: 'needs 2 / 14 / 26 / 38', desc: 'Smash a glass of your choice and skip your pick.' },
    { key: 'doping', name: 'Doping', req: 'needs 1 / 13 / 25 / 37', desc: "No effect this turn (future Demon's Liver cards)." },
    { key: 'heavenOrHell', name: 'Heaven or Hell', req: 'needs 2 / 14 / 26 / 38', desc: 'Turn one glass into Water (-3) or Hellspirytus (+9). Hit chance 50 / 70 / 100 / 100%.' },
    { key: 'pukeyKiss', name: 'Pukey Kiss', req: 'needs max -4 / -3 / -2 / -1', desc: "Moves this turn's gain to Femme; your hand is wiped after the turn." },
    { key: 'resettingShot', name: 'Resetting Shot', req: 'needs 2 / 14 / 26 / 38', desc: 'Randomises your hand (not part of the turn search).' },
  ];

  const SHELF_DRINKS = [
    { key: 'hellmouth', label: 'Hellmouth  +1' },
    { key: 'hellquila', label: 'Hellquila  +5' },
    { key: 'water', label: 'Water  -3' },
    { key: 'hellspirytus', label: 'Hellspirytus  +9' },
    { key: 'astaquila', label: "Astaquila  (Femme's ABV)" },
  ];

  const REVEAL_DRINKS = [
    { key: '', label: 'Unknown' },
    { key: 'hellmouth', label: '+1 (Hellmouth)' },
    { key: 'hellquila', label: '+5 (Hellquila)' },
    { key: 'water', label: 'Water -3' },
    { key: 'hellspirytus', label: 'Hellspirytus +9' },
    { key: 'astaquila', label: 'Astaquila' },
  ];

  const DRINK_ALIASES = {
    hellmouth: 'hellmouth', m: 'hellmouth', '+1': 'hellmouth', '1': 'hellmouth',
    hellquila: 'hellquila', q: 'hellquila', '+5': 'hellquila', '5': 'hellquila',
    water: 'water', w: 'water', '-3': 'water',
    hellspirytus: 'hellspirytus', h: 'hellspirytus', '+9': 'hellspirytus', '9': 'hellspirytus',
    astaquila: 'astaquila', a: 'astaquila',
    lucifabsinthe: 'hellmouth', belphemead: 'hellmouth', asmoretto: 'hellmouth',
    satavodka: 'hellquila', mammotreau: 'hellquila', leviavit: 'hellquila', beelzebourbon: 'hellquila',
  };

  const TRICK_ALIASES = {
    check: 'check', doublefist: 'doubleFist', cooloff: 'coolOff', demonsblessing: 'demonsBlessing',
    bell: 'bell', bellofconfusion: 'bell', breakthrough: 'breakthrough', doping: 'doping',
    heavenorhell: 'heavenOrHell', hoh: 'heavenOrHell', pukeykiss: 'pukeyKiss', resettingshot: 'resettingShot',
  };

  const RULE_KEYS = ['demonsDecree', 'lastCall', 'femmesBlessing', 'brainFog', 'trickTax', 'waterChaser', 'hellspirytus', 'astaquila', 'suddenDeath', 'armageddon'];
  const RULE_SNAKE = {
    demonsDecree: 'demons_decree', lastCall: 'last_call', femmesBlessing: 'femmes_blessing',
    brainFog: 'brain_fog', trickTax: 'trick_tax', waterChaser: 'water_chaser',
    hellspirytus: 'hellspirytus_rule', astaquila: 'astaquila_rule', suddenDeath: 'sudden_death', armageddon: 'armageddon',
  };

  const EXAMPLE = {
    you: { alcohol: 19, max: 23 },
    femme: { alcohol: 41, max: 45 },
    shelf: ['hellquila', 'hellmouth', 'hellmouth'],
    revealed: [null, null, null],
    hand: { check: 1 },
    ranks: {},
    passive: { liver: 0, buzz: 0 },
    rules: {},
    unlocked: [],
    change: { free: 1, paid: 0, base: 10, coins: 100, include: true },
  };

  const BLANK = {
    you: { alcohol: 0, max: 15 },
    femme: { alcohol: 0, max: 12 },
    shelf: ['hellquila', 'hellmouth', 'hellmouth'],
    revealed: [null, null, null],
    hand: {},
    ranks: {},
    passive: { liver: 0, buzz: 0 },
    rules: {},
    unlocked: [],
    change: { free: 1, paid: 0, base: 10, coins: 100, include: true },
  };

  const app = {
    reqSeq: 0,
    freeTouched: false,
    liveBusy: false,
    liveTimer: null,
    lastLiveKey: '',
  };

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function pct(x) {
    if (typeof x !== 'number' || !Number.isFinite(x)) return 'n/a';
    const v = x * 100;
    if (v <= 0) return '0%';
    if (v < 0.05) return '<0.1%';
    return v.toFixed(1) + '%';
  }

  function optsNum(x, fallback) {
    const n = Number(x);
    return Number.isFinite(n) ? Math.trunc(n) : fallback;
  }

  function clampInt(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function normalizeDrink(raw) {
    if (typeof raw !== 'string') return null;
    const s = raw.trim().toLowerCase().replace(/[\s_]/g, '');
    return DRINK_ALIASES[s] || null;
  }

  function normalizeTrick(raw) {
    if (typeof raw !== 'string') return null;
    const s = raw.trim().toLowerCase().replace(/[\s_-]/g, '');
    return TRICK_ALIASES[s] || null;
  }

  function pickRule(rules, key) {
    if (!rules) return false;
    if (typeof rules[key] === 'boolean') return rules[key];
    const snake = RULE_SNAKE[key];
    if (snake && typeof rules[snake] === 'boolean') return rules[snake];
    return false;
  }

  /* ---------- Build form controls ---------- */

  function buildShelfSelects() {
    const wrap = $('shelf-selects');
    wrap.textContent = '';
    const names = ['Glass 1', 'Glass 2', 'Glass 3'];
    for (let i = 0; i < 3; i++) {
      const label = el('label', 'field shelf-field');
      label.append(el('span', '', names[i]));
      const sel = document.createElement('select');
      sel.id = 'shelf-' + i;
      sel.className = 'field-select';
      sel.setAttribute('aria-label', names[i]);
      for (const d of SHELF_DRINKS) {
        const o = document.createElement('option');
        o.value = d.key;
        o.textContent = d.label;
        sel.append(o);
      }
      label.append(sel);
      wrap.append(label);
    }
  }

  function buildRevealedSelects() {
    const wrap = $('revealed-selects');
    wrap.textContent = '';
    const names = ['Left', 'Center', 'Right'];
    for (let i = 0; i < 3; i++) {
      const label = el('label', 'field');
      label.append(el('span', '', names[i]));
      const sel = document.createElement('select');
      sel.id = 'rev-' + i;
      sel.className = 'field-select';
      sel.setAttribute('aria-label', names[i] + ' revealed glass');
      for (const d of REVEAL_DRINKS) {
        const o = document.createElement('option');
        o.value = d.key;
        o.textContent = d.label;
        sel.append(o);
      }
      label.append(sel);
      wrap.append(label);
    }
  }

  function buildHandList() {
    const wrap = $('hand-list');
    wrap.textContent = '';
    for (const card of CARDS) {
      const row = el('div', 'hand-row');
      row.dataset.card = card.key;

      const info = el('div', 'hand-info');
      const name = el('div', 'hand-name');
      name.append(el('span', '', card.name), el('span', 'hand-req', card.req));
      info.append(name, el('div', 'hand-desc', card.desc));

      const ctl = el('div', 'hand-ctl');
      const stepper = el('span', 'stepper');
      const minus = el('button', 'step', '\u2212');
      minus.type = 'button';
      minus.dataset.act = 'dec';
      minus.setAttribute('aria-label', 'Fewer ' + card.name);
      const count = el('span', 'count', '0');
      const plus = el('button', 'step', '+');
      plus.type = 'button';
      plus.dataset.act = 'inc';
      plus.setAttribute('aria-label', 'More ' + card.name);
      stepper.append(minus, count, plus);

      const lvl = el('label', 'lvl');
      const sel = document.createElement('select');
      sel.className = 'lvl-sel field-select';
      sel.setAttribute('aria-label', card.name + ' level');
      ['Lv.1', 'Lv.2', 'Lv.3', 'Lv.MAX'].forEach((lab, i) => {
        const o = document.createElement('option');
        o.value = String(i);
        o.textContent = lab;
        sel.append(o);
      });
      lvl.append(sel);

      ctl.append(stepper, lvl);
      row.append(info, ctl);
      wrap.append(row);
    }
  }

  function handRow(key) {
    return document.querySelector('.hand-row[data-card="' + key + '"]');
  }

  function setRowCount(key, count) {
    const row = handRow(key);
    if (!row) return;
    const c = clampInt(count, 0, 9);
    row.querySelector('.count').textContent = String(c);
    row.classList.toggle('has-cards', c > 0);
  }

  function getRowCount(key) {
    const row = handRow(key);
    if (!row) return 0;
    return parseInt(row.querySelector('.count').textContent, 10) || 0;
  }

  /* ---------- Form fill / read ---------- */

  function fillForm(state) {
    const s = state || {};
    const you = s.you || {};
    const femme = s.femme || {};

    $('you-alc').value = String(optsNum(you.alcohol, 0));
    $('you-max').value = String(optsNum(you.max, 15));
    $('fem-alc').value = String(optsNum(femme.alcohol, 0));
    $('fem-max').value = String(optsNum(femme.max, 12));

    const shelf = Array.isArray(s.shelf) ? s.shelf : [];
    for (let i = 0; i < 3; i++) {
      const k = normalizeDrink(shelf[i]) || (i === 0 ? 'hellquila' : 'hellmouth');
      $('shelf-' + i).value = k;
    }

    const revealed = Array.isArray(s.revealed) ? s.revealed : [null, null, null];
    for (let i = 0; i < 3; i++) {
      const k = revealed[i] ? normalizeDrink(revealed[i]) : '';
      $('rev-' + i).value = k || '';
    }

    const counts = {};
    if (s.hand && typeof s.hand === 'object') {
      for (const [rawKey, rawCount] of Object.entries(s.hand)) {
        const k = normalizeTrick(rawKey);
        if (!k) continue;
        counts[k] = (counts[k] || 0) + Math.max(0, optsNum(rawCount, 0));
      }
    }
    const ranks = {};
    if (s.ranks && typeof s.ranks === 'object') {
      for (const [rawKey, rawRank] of Object.entries(s.ranks)) {
        const k = normalizeTrick(rawKey);
        if (!k) continue;
        ranks[k] = clampInt(optsNum(rawRank, 0), 0, 3);
      }
    }
    for (const card of CARDS) {
      setRowCount(card.key, counts[card.key] || 0);
      const row = handRow(card.key);
      if (row) row.querySelector('.lvl-sel').value = String(ranks[card.key] || 0);
    }

    const passive = s.passive || {};
    $('passive-liver').value = String(Math.max(0, optsNum(passive.liver, 0)));
    $('passive-buzz').value = String(Math.max(0, optsNum(passive.buzz, 0)));

    const rules = s.rules || {};
    $('rule-mult').value = rules.triple ? 'triple' : rules.double ? 'double' : 'none';
    for (const cb of document.querySelectorAll('input[data-rule]')) {
      cb.checked = pickRule(rules, cb.dataset.rule);
    }

    const unlocked = new Set((Array.isArray(s.unlocked) ? s.unlocked : []).map((x) => String(x).trim().toLowerCase()));
    for (const cb of document.querySelectorAll('input[data-unlocked]')) {
      cb.checked = unlocked.has(cb.dataset.unlocked);
    }

    app.freeTouched = false;
    if (s.change && typeof s.change === 'object') {
      $('ch-free').value = String(Math.max(0, optsNum(s.change.free, 1)));
      $('ch-paid').value = String(Math.max(0, optsNum(s.change.paid, 0)));
      $('ch-base').value = String(Math.max(1, optsNum(s.change.base, 10)));
      $('ch-coins').value = String(Math.max(0, optsNum(s.change.coins, 0)));
      $('ch-include').checked = s.change.include !== false;
    } else {
      updateFreeSuggestion();
    }

    syncRanges();
    hideError();
  }

  const RANGE_PAIRS = [
    ['you-alc-r', 'you-alc'],
    ['you-max-r', 'you-max'],
    ['fem-alc-r', 'fem-alc'],
    ['fem-max-r', 'fem-max'],
  ];

  function setRangeFill(r) {
    const min = Number(r.min) || 0;
    const max = Number(r.max) || 1;
    const v = Number(r.value);
    const pctVal = Number.isFinite(v) ? ((v - min) / (max - min || 1)) * 100 : 0;
    r.style.setProperty('--fill', Math.max(0, Math.min(100, pctVal)).toFixed(2) + '%');
  }

  function clampRange(r) {
    const min = Number(r.min) || 0;
    const max = Number(r.max) || 1;
    const v = Number(r.value);
    if (Number.isFinite(v)) {
      if (v > max) r.value = String(max);
      if (v < min) r.value = String(min);
    }
    setRangeFill(r);
  }

  function syncRanges() {
    for (const [rangeId, numId] of RANGE_PAIRS) {
      const r = $(rangeId);
      const n = $(numId);
      if (!r || !n) continue;
      const num = parseInt(n.value, 10);
      const max = Number(r.max) || 60;
      if (Number.isFinite(num)) {
        r.value = String(Math.max(Number(r.min) || 0, Math.min(max, num)));
      }
      clampRange(r);
    }
    const pairs = { 'you-max': 'you-alc-r', 'fem-max': 'fem-alc-r' };
    const maxPairs = { 'you-max': 'you-max-r', 'fem-max': 'fem-max-r' };
    for (const numId of Object.keys(maxPairs)) {
      const n = $(numId);
      const r = $(maxPairs[numId]);
      if (!n || !r) continue;
      const num = parseInt(n.value, 10);
      if (Number.isFinite(num) && num > 1) r.max = String(Math.max(60, num));
      clampRange(r);
    }
    for (const numId of Object.keys(pairs)) {
      const n = $(numId);
      const r = $(pairs[numId]);
      if (!n || !r) continue;
      const num = parseInt(n.value, 10);
      r.max = String(Number.isFinite(num) && num > 1 ? num : Math.max(1, Number(r.value) || 1));
      clampRange(r);
    }
  }

  function readForm() {
    const intVal = (id, fallback) => {
      const raw = $(id).value.trim();
      if (raw === '') return fallback;
      const n = Number(raw);
      return Number.isFinite(n) ? Math.trunc(n) : fallback;
    };

    const hand = {};
    const ranks = {};
    for (const card of CARDS) {
      const c = getRowCount(card.key);
      if (c > 0) hand[card.key] = c;
      const row = handRow(card.key);
      const lvl = row ? parseInt(row.querySelector('.lvl-sel').value, 10) || 0 : 0;
      if (lvl > 0) ranks[card.key] = lvl;
    }

    const rules = {
      double: $('rule-mult').value === 'double',
      triple: $('rule-mult').value === 'triple',
    };
    for (const cb of document.querySelectorAll('input[data-rule]')) {
      rules[cb.dataset.rule] = cb.checked;
    }

    const unlocked = [];
    for (const cb of document.querySelectorAll('input[data-unlocked]')) {
      if (cb.checked) unlocked.push(cb.dataset.unlocked);
    }

    const shelf = [0, 1, 2].map((i) => $('shelf-' + i).value);
    const revealed = [0, 1, 2].map((i) => $('rev-' + i).value || null);

    return {
      you: { alcohol: intVal('you-alc', 0), max: intVal('you-max', 1) },
      femme: { alcohol: intVal('fem-alc', 0), max: intVal('fem-max', 1) },
      shelf,
      revealed,
      hand,
      ranks,
      passive: {
        liver: Math.max(0, intVal('passive-liver', 0)),
        buzz: Math.max(0, intVal('passive-buzz', 0)),
      },
      rules,
      unlocked,
      change: {
        free: Math.max(0, intVal('ch-free', 1)),
        paid: Math.max(0, intVal('ch-paid', 0)),
        base: Math.max(1, intVal('ch-base', 10)),
        coins: Math.max(0, intVal('ch-coins', 0)),
        include: $('ch-include').checked,
      },
    };
  }

  function anyRuleActive() {
    if ($('rule-mult').value !== 'none') return true;
    return Array.from(document.querySelectorAll('input[data-rule]')).some((cb) => cb.checked);
  }

  function updateFreeSuggestion() {
    if (app.freeTouched) return;
    $('ch-free').value = anyRuleActive() ? '2' : '1';
  }

  /* ---------- Solve ---------- */

  function showError(message) {
    const box = $('form-error');
    box.textContent = message;
    box.hidden = false;
  }

  function hideError() {
    $('form-error').hidden = true;
  }

  function setBusy(busy) {
    const btn = $('btn-solve');
    btn.disabled = busy;
    const label = $('btn-solve-label');
    if (label) label.textContent = busy ? 'Solving\u2026' : 'Solve turn';
  }

  async function solve() {
    const input = readForm();
    const seq = ++app.reqSeq;
    setBusy(true);
    hideError();
    try {
      const res = await fetch('/api/solve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(input),
      });
      let data = null;
      try {
        data = await res.json();
      } catch (_err) {
        data = null;
      }
      if (seq !== app.reqSeq) return;
      if (!res.ok || !data || !data.ok) {
        showError((data && data.error) || ('Request failed (HTTP ' + res.status + ')'));
        return;
      }
      renderResult(data);
    } catch (err) {
      if (seq === app.reqSeq) showError('Cannot reach the local solver server: ' + (err && err.message ? err.message : String(err)));
    } finally {
      if (seq === app.reqSeq) setBusy(false);
    }
  }

  /* ---------- Render result ---------- */

  function outcomeChip(cls, label, value, sub) {
    const box = el('div', 'oc ' + cls);
    box.append(el('div', 'oc-label', label), el('div', 'oc-val', pct(value)), el('div', 'oc-sub', sub));
    return box;
  }

  function outcomesLine(o) {
    const wrap = document.createDocumentFragment();
    const parts = [
      ['po-win', 'Win now ' + pct(o.win_now)],
      ['po-bust', 'Bust ' + pct(o.bust)],
      ['po-draw', 'Draw ' + pct(o.draw)],
      ['po-cont', 'Continue ' + pct(o.cont)],
    ];
    parts.forEach(([cls, text], i) => {
      if (i > 0) wrap.append(document.createTextNode(' \u00b7 '));
      wrap.append(el('span', cls, text));
    });
    if (o.overkill > 0) {
      wrap.append(document.createTextNode(' \u00b7 '));
      wrap.append(el('span', '', 'Overkill ' + pct(o.overkill)));
    }
    return wrap;
  }

  function renderActions(actions) {
    const wrap = $('res-actions');
    wrap.textContent = '';
    if (!actions || !actions.length) {
      wrap.append(el('p', 'micro', 'No legal actions.'));
      return;
    }
    actions.slice(0, 10).forEach((a, i) => {
      const row = el('div', 'action-row' + (i === 0 ? ' best' : ''));
      row.append(el('div', 'action-rank', '#' + (i + 1)));

      const main = el('div', 'action-main');
      const top = el('div', 'action-top');
      top.append(el('span', 'action-label', a.label || a.kind || 'Action'));
      if (a.kind) top.append(el('span', 'kind-badge', String(a.kind).replace(/([A-Z])/g, ' $1').trim()));
      if (a.detail) top.append(el('span', 'action-detail', a.detail));
      main.append(top);
      row.append(main);

      const bar = el('div', 'action-bar');
      const fill = el('div', 'action-fill');
      fill.style.width = clampInt((Number(a.ev) || 0) * 100, 0, 100).toFixed(2) + '%';
      bar.append(fill);
      row.append(bar);

      row.append(el('div', 'action-ev', pct(a.ev)));
      wrap.append(row);
    });
  }

  function buildPlanNode(node) {
    const kind = node.kind || 'action';
    const wrap = el('div', 'plan-node kind-' + kind);

    const line = el('div', 'plan-line e79' + (kind === 'pick' || kind === 'action' ? ' active' : ''));
    line.append(el('span', 'plan-kind-dot'));
    line.append(el('span', 'plan-label', node.label || ''));
    if (typeof node.prob === 'number' && node.prob > 0 && node.prob < 0.999) {
      line.append(el('span', 'plan-prob', 'p ' + pct(node.prob)));
    }
    line.append(el('span', 'plan-ev', pct(node.ev)));
    wrap.append(line);

    if (node.outcomes) {
      const oo = el('div', 'plan-outcomes');
      oo.append(outcomesLine(node.outcomes));
      wrap.append(oo);
    }

    if (Array.isArray(node.children) && node.children.length) {
      const kids = el('div', 'plan-children');
      for (const child of node.children) kids.append(buildPlanNode(child));
      wrap.append(kids);
    }
    return wrap;
  }

  function renderPlan(plan) {
    const wrap = $('res-plan');
    wrap.textContent = '';
    if (!plan) {
      wrap.append(el('p', 'micro', 'No plan returned.'));
      return;
    }
    wrap.append(buildPlanNode(plan));
  }

  function renderChange(change) {
    const wrap = $('res-change-wrap');
    const body = $('res-change-body');
    if (!change) {
      wrap.hidden = true;
      return;
    }
    wrap.hidden = false;

    const badge = $('res-change-verdict');
    if (change.verdict === 'change') {
      badge.className = 'badge badge-change';
      badge.textContent = 'Change';
    } else if (change.verdict === 'lock') {
      badge.className = 'badge badge-lock';
      badge.textContent = 'Lock in';
    } else {
      badge.className = 'badge badge-none';
      badge.textContent = 'No Change';
    }

    body.textContent = '';

    const costText = change.next_cost === 0 ? 'free' : change.next_cost + ' coins';
    const line = el('div', 'change-summary');
    line.append(
      el('span', 'change-item', 'Lock in '), el('strong', '', pct(change.lock_ev)),
      el('span', 'sep', '\u00b7'),
      el('span', 'change-item', 'Change '), el('strong', '', change.change_ev === null || change.change_ev === undefined ? 'not affordable' : pct(change.change_ev)),
      el('span', 'sep', '\u00b7'),
      el('span', 'change-item', 'Next '), el('strong', '', costText),
      el('span', 'sep', '\u00b7'),
      el('span', 'change-item', 'Free left '), el('strong', '', String(change.free_left))
    );
    body.append(line);

    if (Array.isArray(change.shelves) && change.shelves.length) {
      const details = el('details', 'change-shelves');
      const summary = el('summary', '', 'Shelves after a Change (' + change.shelves.length + ')');
      const table = el('table', 'shelf-table');
      const thead = document.createElement('thead');
      const hr = document.createElement('tr');
      const th1 = el('th', '', 'Shelf after Change');
      const th2 = el('th', 'num', 'Odds');
      const th3 = el('th', 'num', 'Lock EV');
      hr.append(th1, th2, th3);
      thead.append(hr);
      table.append(thead);

      const tbody = document.createElement('tbody');
      const maxLock = Math.max.apply(null, change.shelves.map((s) => Number(s.lock_ev) || 0));
      for (const s of change.shelves) {
        const tr = document.createElement('tr');
        const shelf = Array.isArray(s.shelf) ? s.shelf.join('  ') : String(s.shelf || '');
        tr.append(el('td', '', shelf));
        tr.append(el('td', 'num', pct(s.prob)));
        const evCell = el('td', 'num' + (maxLock > 0 && s.lock_ev === maxLock ? ' s-best' : ''), pct(s.lock_ev));
        tr.append(evCell);
        tbody.append(tr);
      }
      table.append(tbody);
      details.append(summary, table);
      if (change.note) details.append(el('p', 'note', change.note));
      body.append(details);
    } else if (change.note) {
      body.append(el('p', 'note', change.note));
    }
  }

  function renderResult(out) {
    $('result-empty').hidden = true;
    $('result').hidden = false;

    $('result-meta').textContent = (out.solver || 'reflux-solver') + ' v' + (out.version || '?');
    $('footer-version').textContent = (out.solver || 'reflux-solver') + ' v' + (out.version || '?');
    const sideVer = $('sidebar-version');
    if (sideVer) sideVer.textContent = 'v' + (out.version || '0.1.0');

    const ev = Number(out.ev) || 0;
    const evText = pct(ev);
    $('res-ev').textContent = evText;
    const glow = $('res-ev-glow');
    if (glow) glow.textContent = evText;
    $('res-meter').style.width = clampInt(ev * 100, 0, 100).toFixed(2) + '%';
    const heroLine = $('res-hero-line');
    if (heroLine) {
      heroLine.setAttribute('aria-label', 'Round win chance ' + evText);
      heroLine.classList.remove('sweep');
      void heroLine.offsetWidth;
      heroLine.classList.add('sweep');
    }

    const side = $('res-hero-side');
    side.textContent = '';
    if (out.actions && out.actions.length) {
      side.append('Best first move: ', el('strong', '', out.actions[0].label || out.actions[0].kind));
    }

    const o = out.outcomes || {};
    const odds = $('res-odds');
    if (odds) {
      odds.textContent = '';
      odds.append(
        outcomeChip('oc-win', 'Win now', o.win_now || 0, 'Femme busts'),
        outcomeChip('oc-bust', 'Bust', o.bust || 0, 'You bust')
      );
    }
    const chips = $('res-outcomes');
    chips.textContent = '';
    chips.append(
      outcomeChip('oc-over', 'Overkill', o.overkill || 0, ''),
      outcomeChip('oc-draw', 'Draw', o.draw || 0, ''),
      outcomeChip('oc-cont', 'Continue', o.cont || 0, '')
    );

    const warn = $('res-warnings');
    warn.textContent = '';
    if (Array.isArray(out.warnings) && out.warnings.length) {
      const ul = document.createElement('ul');
      for (const w of out.warnings) ul.append(el('li', '', w));
      warn.append(ul);
      warn.hidden = false;
    } else {
      warn.hidden = true;
    }

    renderActions(out.actions || []);
    renderPlan(out.plan);
    renderChange(out.change);

    $('res-model-note').textContent =
      'Round win chance = win now + draw \u00d7 rematch value + continue \u00d7 next-turn value. Continuation assumes no cards in hand on later turns, no future Femme rules, and one free Change each turn.';
  }

  /* ---------- Live state ---------- */

  function setLivePill(text, kind) {
    const pill = $('live-status');
    pill.className = 'badge badge-outline live-status ' + (kind === 'live' ? 'is-live' : kind === 'warn' || kind === 'err' ? 'is-warn' : 'is-idle');
    const label = $('live-status-text');
    if (label) {
      label.textContent = text;
      return;
    }
    pill.textContent = '';
    pill.append(el('span', 'live-dot'), el('span', 'live-text', text));
  }

  function showLiveStrip(notes, kind) {
    const strip = $('live-strip');
    strip.textContent = '';
    if (!Array.isArray(notes) || !notes.length) {
      strip.hidden = true;
      return;
    }
    strip.hidden = false;
    const inner = el('div', 'strip-inner' + (kind === 'live' ? ' is-live' : kind === 'warn' ? ' is-warn' : ''), notes.slice(0, 3).join('  \u00b7  '));
    strip.append(inner);
  }

  function stopAutoFollow() {
    if (app.liveTimer) {
      clearInterval(app.liveTimer);
      app.liveTimer = null;
    }
    $('live-auto').checked = false;
  }

  async function readLive(manual) {
    if (app.liveBusy) return;
    app.liveBusy = true;
    if (manual) setLivePill('Reading game\u2026', 'idle');
    try {
      const res = await fetch('/api/live', { cache: 'no-store' });
      const snap = await res.json();
      if (snap && snap.attached) {
        setLivePill('Live: ' + (snap.phase || 'in game') + ' \u00b7 PID ' + (snap.pid !== null && snap.pid !== undefined ? snap.pid : '?'), 'live');
        showLiveStrip(snap.notes || [], 'live');
        if (snap.state) {
          const key = JSON.stringify(snap.state);
          if (key !== app.lastLiveKey) {
            app.lastLiveKey = key;
            fillForm(snap.state);
            await solve();
          }
        }
      } else {
        app.lastLiveKey = '';
        setLivePill('Game: not attached', 'idle');
        if (manual) {
          const notes = snap && Array.isArray(snap.notes) && snap.notes.length
            ? snap.notes
            : ['Game not found. Start Drunken Goddess Reflux, enter a match, then press Read from game again.'];
          showLiveStrip(notes, 'warn');
        }
      }
    } catch (err) {
      setLivePill('Game: not attached', 'idle');
      if (manual) showLiveStrip(['Cannot reach the local solver server: ' + (err && err.message ? err.message : String(err))], 'warn');
      stopAutoFollow();
    } finally {
      app.liveBusy = false;
    }
  }

  function startAutoFollow() {
    if (app.liveTimer) clearInterval(app.liveTimer);
    app.liveTimer = setInterval(() => {
      if (!app.liveTimer) return;
      readLive(false);
    }, 1500);
    readLive(false);
  }

  /* ---------- Events ---------- */

  function bindEvents() {
    $('state-form').addEventListener('submit', (e) => {
      e.preventDefault();
      solve();
    });

    $('btn-example').addEventListener('click', () => {
      app.lastLiveKey = '';
      fillForm(EXAMPLE);
      solve();
    });

    const exampleStart = $('btn-example-start');
    if (exampleStart) {
      exampleStart.addEventListener('click', () => {
        app.lastLiveKey = '';
        fillForm(EXAMPLE);
        setTab('solve');
        solve();
      });
    }

    for (const btn of document.querySelectorAll('[data-action="example"]')) {
      btn.addEventListener('click', () => {
        app.lastLiveKey = '';
        fillForm(EXAMPLE);
        setTab('solve');
        solve();
      });
    }

    for (const [rangeId, numId] of RANGE_PAIRS) {
      const r = $(rangeId);
      const n = $(numId);
      if (!r || !n) continue;
      r.addEventListener('input', () => {
        n.value = r.value;
        setRangeFill(r);
      });
      n.addEventListener('input', () => {
        const v = parseInt(n.value, 10);
        if (Number.isFinite(v)) r.value = String(v);
        clampRange(r);
      });
      n.addEventListener('change', syncRanges);
    }
    syncRanges();

    const paneScroll = $('pane-scroll');
    const header = document.querySelector('.header');
    if (paneScroll && header) {
      const setScrolled = () => {
        header.toggleAttribute('data-scrolled', paneScroll.scrollTop > 4);
      };
      paneScroll.addEventListener('scroll', setScrolled, { passive: true });
      setScrolled();
    }

    const search = $('control-search');
    const searchClear = $('control-search-clear');
    if (search) search.addEventListener('input', () => applySearch(search.value));
    if (searchClear && search) {
      searchClear.addEventListener('click', () => {
        search.value = '';
        applySearch('');
        search.focus();
      });
    }

    for (const tab of document.querySelectorAll('.tab')) {
      tab.addEventListener('click', () => setTab(tab.dataset.tab));
      tab.addEventListener('keydown', (e) => {
        if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
        e.preventDefault();
        const tabs = Array.from(document.querySelectorAll('.tab[data-tab]'));
        const i = tabs.indexOf(tab);
        const next = tabs[(i + (e.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length];
        next.focus();
        setTab(next.dataset.tab);
      });
    }
    window.addEventListener('resize', positionMarker);

    for (const btn of document.querySelectorAll('[data-copy]')) {
      btn.addEventListener('click', () => copyText(btn));
    }

    $('btn-reset').addEventListener('click', () => {
      app.lastLiveKey = '';
      fillForm(BLANK);
      setTab('solve');
      solve();
    });

    $('hand-list').addEventListener('click', (e) => {
      const btn = e.target.closest('button.step');
      if (!btn) return;
      const row = btn.closest('.hand-row');
      if (!row) return;
      const key = row.dataset.card;
      const cur = getRowCount(key);
      setRowCount(key, btn.dataset.act === 'inc' ? cur + 1 : cur - 1);
    });

    $('ch-free').addEventListener('input', () => {
      app.freeTouched = true;
    });

    $('rule-mult').addEventListener('change', updateFreeSuggestion);
    for (const cb of document.querySelectorAll('input[data-rule]')) {
      cb.addEventListener('change', updateFreeSuggestion);
    }

    $('btn-live').addEventListener('click', () => readLive(true));

    const menuBtn = $('btn-menu');
    const overlay = $('sidebar-overlay');
    const closeBtn = $('sidebar-close');
    const openSidebar = () => document.body.classList.add('sidebar-open');
    const closeSidebar = () => document.body.classList.remove('sidebar-open');
    if (menuBtn) menuBtn.addEventListener('click', openSidebar);
    if (overlay) overlay.addEventListener('click', closeSidebar);
    if (closeBtn) closeBtn.addEventListener('click', closeSidebar);
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') closeSidebar();
    });

    $('live-auto').addEventListener('change', () => {
      if ($('live-auto').checked) {
        app.lastLiveKey = '';
        startAutoFollow();
      } else {
        stopAutoFollow();
      }
    });
  }

  /* ---------- Tabs, marker, copy ---------- */

  function positionMarker() {
    const marker = $('tab-marker');
    const active = document.querySelector('.tab.is-active');
    if (!marker || !active) return;
    marker.style.width = active.offsetWidth + 'px';
    marker.style.transform = 'translateX(' + active.offsetLeft + 'px)';
  }

  function setTab(name) {
    if (!document.getElementById('tab-' + name)) return;
    for (const tab of document.querySelectorAll('.tab')) {
      const on = tab.dataset.tab === name;
      tab.classList.toggle('is-active', on);
      tab.setAttribute('aria-selected', on ? 'true' : 'false');
    }
    for (const pane of document.querySelectorAll('.tab-pane')) {
      pane.hidden = pane.id !== 'tab-' + name;
    }
    const title = $('pane-title');
    if (title) title.textContent = name === 'campaign' ? 'Campaign' : name === 'start' ? 'Start' : 'Solve';
    document.body.classList.remove('sidebar-open');
    const scroll = $('pane-scroll');
    if (scroll) scroll.scrollTop = 0;
    positionMarker();
  }

  /* ---------- Control search (Spicy sidebar search) ---------- */

  function applySearch(raw) {
    const term = (raw || '').trim().toLowerCase();
    const solve = document.getElementById('tab-solve');
    const clear = $('control-search-clear');
    if (clear) clear.hidden = !term;
    if (!solve) return;
    let any = false;
    for (const group of solve.querySelectorAll('.controls-col .section')) {
      const rows = group.querySelectorAll('.mrow, .hand-row, .cmd-row');
      let visible = 0;
      if (rows.length) {
        for (const row of rows) {
          const hit = !term || row.textContent.toLowerCase().includes(term);
          row.hidden = !hit;
          if (hit) visible++;
        }
      } else {
        const hit = !term || group.textContent.toLowerCase().includes(term);
        visible = hit ? 1 : 0;
      }
      group.hidden = visible === 0;
      if (visible > 0) any = true;
    }
    const empty = $('search-empty');
    if (empty) empty.hidden = any || !term;
  }

  function copyText(btn) {
    const text = btn.dataset.copy || '';
    const done = () => {
      btn.textContent = 'Copied';
      btn.classList.add('did-copy');
      setTimeout(() => {
        btn.textContent = 'Copy';
        btn.classList.remove('did-copy');
      }, 1400);
    };
    const fallback = () => {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.append(ta);
      ta.select();
      try {
        document.execCommand('copy');
        done();
      } catch (_err) {
        /* copy not available: leave the text selectable */
      }
      ta.remove();
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done, fallback);
    } else {
      fallback();
    }
  }

  function init() {
    buildShelfSelects();
    buildRevealedSelects();
    buildHandList();
    bindEvents();
    setTab('solve');
    fillForm(EXAMPLE);
    solve();
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(positionMarker);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
