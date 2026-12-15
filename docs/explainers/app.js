(function () {
  'use strict';
  const D = window.DATA;
  const METHODS = [
    { id: 'cosine', name: 'Cosine', c: 'var(--m-cos)' },
    { id: 'cross_encoder', name: 'Cross-encoder', c: 'var(--m-ce)' },
    { id: 'gnn', name: 'GNN', c: 'var(--m-gnn)' },
    { id: 'hybrid', name: 'Hybrid', c: 'var(--m-hyb)' },
  ];
  const L = i => String.fromCharCode(65 + i);
  const pct = v => (v * 100).toFixed(1) + '%';

  /* ---------- pure logic (mirrors the Python code) ---------- */
  // eval.ranking: best first, ties keep passage order
  // scores are compared at 4 decimals so exact ties in the model break by passage order in the browser too
  const ranking = s0 => { const s = s0.map(v => Math.round(v * 1e4)); return s.map((v, i) => i).sort((a, b) => s[b] - s[a] || a - b); };
  function topK(ex, scores, k) {
    const order = ranking(scores), gold = ex.passages.map(p => p.gold);
    const nGold = gold.filter(Boolean).length, found = order.slice(0, k).filter(j => gold[j]).length;
    return { order, nGold, found, all: found === nGold, top: new Set(order.slice(0, k)) };
  }
  // graph.knn_edges: each passage picks its k most similar; union of both directions
  function picks(ex, i, k) {
    const n = ex.passages.length;
    return Array.from({ length: n }, (_, j) => j).filter(j => j !== i)
      .sort((a, b) => ex.sim[i][b] - ex.sim[i][a] || a - b).slice(0, Math.min(k, n - 1));
  }
  function knn(ex, k) {
    const set = new Set();
    for (let i = 0; i < ex.passages.length; i++) for (const j of picks(ex, i, k)) set.add(Math.min(i, j) + '-' + Math.max(i, j));
    return [...set].map(s => s.split('-').map(Number)).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  }
  // two GATConv layers, evaluated from the trained weights. h = first layer's linear map of the node features.
  function gat(name, ex, pairs) {
    const M = D.models[name], H = ex.h[name], n = H.length, heads = M.heads, C = M.C;
    const nb = Array.from({ length: n }, (_, i) => [i]);
    for (const [a, b] of pairs) { nb[a].push(b); nb[b].push(a); }
    const lrelu = v => (v > 0 ? v : 0.2 * v);
    const soft = e => { const m = Math.max(...e), x = e.map(v => Math.exp(v - m)), t = x.reduce((a, b) => a + b, 0); return x.map(v => v / t); };
    const s = [], d = [];
    for (let i = 0; i < n; i++) {
      s.push([]); d.push([]);
      for (let h = 0; h < heads; h++) {
        let a = 0, b = 0;
        for (let c = 0; c < C; c++) { const v = H[i][h * C + c]; a += v * M.as1[h][c]; b += v * M.ad1[h][c]; }
        s[i].push(a); d[i].push(b);
      }
    }
    const z = [], att = [];
    for (let i = 0; i < n; i++) {
      const mean = nb[i].map(() => 0); let zi = 0;
      for (let h = 0; h < heads; h++) {
        const a = soft(nb[i].map(j => lrelu(s[j][h] + d[i][h])));
        a.forEach((w, t) => { mean[t] += w / heads; });
        for (let c = 0; c < C; c++) {
          let o = M.b1[h * C + c];
          for (let t = 0; t < a.length; t++) o += a[t] * H[nb[i][t]][h * C + c];
          if (o > 0) zi += o * M.w2[h * C + c];
        }
      }
      z.push(zi); att.push(nb[i].map((j, t) => ({ j, w: mean[t] })));
    }
    const scores = z.map((_, i) => {
      const a = soft(nb[i].map(j => lrelu(z[j] * M.as2 + z[i] * M.ad2)));
      return a.reduce((acc, w, t) => acc + w * z[nb[i][t]], M.b2);
    });
    return { scores, att };
  }
  function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function sample(arr, m, rand) { const a = arr.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a.slice(0, m); }
  function corrupt(pairs, n, mode, rate, seed) {
    const rand = rng(seed), m = Math.round(rate * pairs.length), key = p => p[0] + '-' + p[1];
    if (mode === 'delete') {
      const del = sample(pairs, m, rand), gone = new Set(del.map(key));
      return { pairs: pairs.filter(p => !gone.has(key(p))), del, add: [] };
    }
    const have = new Set(pairs.map(key)), non = [];
    for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) if (!have.has(a + '-' + b)) non.push([a, b]);
    const add = sample(non, Math.min(m, non.length), rand);
    return { pairs: pairs.concat(add), del: [], add };
  }
  function connClass(ex, pairs) {
    const gold = ex.passages.map((p, i) => (p.gold ? i : -1)).filter(i => i >= 0), par = {};
    gold.forEach(g => { par[g] = g; });
    const find = a => { while (par[a] !== a) a = par[a]; return a; };
    let gg = 0;
    for (const [a, b] of pairs) if (a in par && b in par) { gg++; par[find(a)] = find(b); }
    const c = new Set(gold.map(find)).size;
    return { gg, cls: c === 1 ? 'connected' : c === gold.length ? 'disconnected' : 'partial' };
  }
  const sameGraph = (e, pairs) => pairs.length === e.k3.length && pairs.every((p, i) => p[0] === e.k3[i][0] && p[1] === e.k3[i][1]);
  const scoresOn = (m, e, pairs) => (sameGraph(e, pairs) ? e.scores[m] : gat(m, e, pairs).scores);
  window.RR = { ranking, knn, gat, corrupt, connClass, topK };
  if (typeof document === 'undefined') return;

  /* ---------- page ---------- */
  const $ = (s, r) => (r || document).querySelector(s);
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const state = { ex: 0, k: 5, showGold: true, sel: null, knnK: 3, buildFocus: null, attNode: null, noiseMode: 'delete', noiseRate: 30, noiseSeed: 1 };
  const ex = () => D.examples[state.ex];
  const chip = (e, j, small) => `<span class="chip${e.passages[j].gold ? ' gold' : ''}"${small ? ' style="width:1.3rem;height:1.3rem;font-size:.7rem"' : ''}>${L(j)}</span>`;
  const verdict = t => `<span class="verdict${t.all ? ' yes' : ''}">${t.all ? '✓ all gold in top 5' : `✗ ${t.found} of ${t.nGold} gold in top 5`}</span>`;
  const tipFor = (e, j) => `<b>${L(j)} · ${esc(e.passages[j].title)}</b>${e.passages[j].gold ? ' · gold' : ''}`;

  /* tooltip */
  const tip = $('#tip');
  document.addEventListener('mouseover', ev => {
    const t = ev.target.closest && ev.target.closest('[data-tip]');
    if (!t) { tip.hidden = true; return; }
    tip.innerHTML = t.getAttribute('data-tip'); tip.hidden = false;
  });
  document.addEventListener('mousemove', ev => {
    if (tip.hidden) return;
    const w = tip.offsetWidth, x = Math.min(ev.clientX + 14, window.innerWidth - w - 8);
    tip.style.left = Math.max(8, x) + 'px'; tip.style.top = (ev.clientY + 16) + 'px';
  });

  /* shared graph drawing */
  function drawGraph(el, e, o) {
    const W = 420, Hh = 330, pad = o.mini ? 16 : 26, r = o.mini ? 7.5 : 13;
    const X = i => pad + e.xy[i][0] * (W - 2 * pad), Y = i => pad + e.xy[i][1] * (Hh - 2 * pad);
    const line = (p, cls, w) => `<line class="edge ${cls}" data-a="${p[0]}" data-b="${p[1]}" x1="${X(p[0]).toFixed(1)}" y1="${Y(p[0]).toFixed(1)}" x2="${X(p[1]).toFixed(1)}" y2="${Y(p[1]).toFixed(1)}"${w ? ` style="stroke-width:${w.toFixed(1)}"` : ''}/>`;
    let s = `<svg viewBox="0 0 ${W} ${Hh}" role="img" aria-label="${esc(o.label || 'Passage graph')}">`;
    for (const p of o.del || []) s += line(p, 'del');
    for (const p of o.pairs) {
      const isAdd = (o.add || []).some(q => q[0] === p[0] && q[1] === p[1]);
      const gg = e.passages[p[0]].gold && e.passages[p[1]].gold;
      let cls = isAdd ? 'add' : gg ? 'gg' : '', w = 0;
      if (o.focus != null) {
        const other = p[0] === o.focus ? p[1] : p[1] === o.focus ? p[0] : -1;
        if (other < 0) cls += ' dim'; else { cls += ' hot'; if (o.weights) w = 1 + 10 * (o.weights[other] || 0); }
      }
      s += line(p, cls, w);
    }
    e.passages.forEach((p, i) => {
      const cls = 'node' + (p.gold ? ' gold' : '');
      s += `<g class="${cls}" data-i="${i}" data-tip="${esc(tipFor(e, i))}"${o.mini ? '' : ` tabindex="0" role="button" aria-label="Passage ${L(i)}: ${esc(p.title)}${p.gold ? ', gold' : ''}"`}>`;
      if ((o.ring && o.ring.has(i)) || o.focus === i) s += `<circle class="ring" cx="${X(i).toFixed(1)}" cy="${Y(i).toFixed(1)}" r="${r + 3.5}"/>`;
      s += `<circle cx="${X(i).toFixed(1)}" cy="${Y(i).toFixed(1)}" r="${r}"/>`;
      if (!o.mini) s += `<text x="${X(i).toFixed(1)}" y="${(Y(i) + 4).toFixed(1)}">${L(i)}</text>`;
      s += '</g>';
    });
    el.innerHTML = s + '</svg>';
    if (o.onPick) {
      const pick = ev => { const g = ev.target.closest('.node'); if (g) o.onPick(+g.dataset.i); };
      el.onclick = pick;
      el.onkeydown = ev => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); pick(ev); } };
    }
  }

  /* ---------- the worked example bar ---------- */
  function renderExampleBar() {
    const e = ex(), n = e.passages.length, g = e.passages.filter(p => p.gold).length;
    $('#ex-q').textContent = e.question;
    $('#ex-meta').innerHTML = `Answer: <strong>${esc(e.answer)}</strong> · ${e.hops} hops · ${n} candidates, ${g} gold · gold passages ${e.cls} in the graph`;
  }

  /* ---------- view: the problem ---------- */
  function renderRanking() {
    const e = ex(), s = e.scores.cosine, t = topK(e, s, state.k), order = t.order;
    const lo = Math.min(...s), hi = Math.max(...s), span = hi - lo || 1;
    if (state.sel == null) state.sel = order.slice().reverse().find(j => e.passages[j].gold);
    let h = '';
    order.forEach((j, r) => {
      const p = e.passages[j], gold = state.showGold && p.gold;
      h += `<button type="button" class="row${gold ? ' gold' : ''}${r >= state.k ? ' out' : ''}${state.sel === j ? ' sel' : ''}" data-j="${j}">
        <span class="rk">${r + 1}</span><span class="chip${gold ? ' gold' : ''}">${L(j)}</span><span class="ttl">${esc(p.title)}</span>
        <span class="bar"><i style="width:${(12 + 88 * (s[j] - lo) / span).toFixed(0)}%"></i>${s[j].toFixed(2)}</span></button>`;
      if (r === state.k - 1) h += `<div class="cut">top ${state.k} goes to the reader</div>`;
    });
    $('#rank-list').innerHTML = h;
    $('#rank-readout').innerHTML = state.showGold
      ? `<span>recall@${state.k} <b>${t.found}/${t.nGold}</b></span><span>all_gold@${state.k} <b>${t.all ? 1 : 0}</b></span><span class="verdict${t.all ? ' yes' : ''}">${t.all ? '✓ the reader sees every hop' : '✗ the reader is missing a hop'}</span>`
      : '<span>Gold labels hidden. This is all a reranker sees at test time.</span>';
    const j = state.sel, p = e.passages[j];
    $('#reader').innerHTML = `<h4><span class="chip${state.showGold && p.gold ? ' gold' : ''}">${L(j)}</span>${esc(p.title)}<span class="cap">· rank ${order.indexOf(j) + 1} of ${order.length}</span></h4><p>${esc(p.text)}</p>`;
  }
  function renderChain() {
    const e = ex(), order = ranking(e.scores.cosine);
    let h = '', worst = null;
    e.steps.forEach((st, i) => {
      const rk = st.p == null ? null : order.indexOf(st.p) + 1;
      if (rk && (!worst || rk > worst.rk)) worst = { rk, i, p: st.p };
      h += `<div class="hop">${st.p == null ? '<span class="chip">?</span>' : chip(e, st.p)}
        <div><div class="sq">Step ${i + 1}. ${esc(st.q.includes(" >> ") ? st.q.replace(" >> ", ": ") + "?" : st.q)}</div><div class="an">→ <b>${esc(st.a)}</b></div></div>
        ${rk ? `<div class="where">Answered by passage <b>${L(st.p)}</b> (${esc(e.passages[st.p].title)}) · cosine rank <b>${rk}</b> of ${order.length}${rk > 5 ? ' · outside the top 5' : ''}</div>` : ''}</div>`;
    });
    $('#chain').innerHTML = h;
    $('#chain-cap').textContent = worst && worst.rk > 5
      ? `Cosine ranks the passage for step ${worst.i + 1} at ${worst.rk}. With a cutoff of 5 the reader never sees it.`
      : 'On this question cosine keeps every step inside the top 5.';
  }

  /* ---------- view: four rerankers ---------- */
  function renderBump() {
    const e = ex(), n = e.passages.length, W = 660, y0 = 46, rh = 19, colX = [118, 276, 434, 592];
    const Hh = y0 + n * rh + 40, y = r => y0 + (r + 0.5) * rh;
    const orders = METHODS.map(m => ranking(e.scores[m.id])), rankOf = orders.map(o => { const a = []; o.forEach((j, r) => { a[j] = r; }); return a; });
    let s = `<svg class="bump" viewBox="0 0 ${W} ${Hh}" role="img" aria-label="Rank of every candidate passage under the four rerankers">`;
    METHODS.forEach((m, c) => { s += `<rect x="${colX[c] - 46}" y="10" width="10" height="10" rx="2" fill="${m.c}"/><text x="${colX[c] - 31}" y="19.5" class="t-strong">${m.name}</text>`; });
    for (let r = 0; r < n; r++) s += `<text x="26" y="${y(r) + 4}" text-anchor="end" class="t-mono t-small">${r + 1}</text>`;
    s += `<line x1="38" x2="${W - 8}" y1="${y0 + 5 * rh}" y2="${y0 + 5 * rh}" class="s-ink" stroke-width="2"/><text x="40" y="${y0 + 5 * rh - 5}" class="t-mono t-small">top 5 ↑</text>`;
    const idx = e.passages.map((p, j) => j).sort((a, b) => e.passages[a].gold - e.passages[b].gold);
    for (const j of idx) {
      let d = '';
      for (let c = 0; c < 3; c++) { const x1 = colX[c] + 9, x2 = colX[c + 1] - 9, y1 = y(rankOf[c][j]), y2 = y(rankOf[c + 1][j]); d += `M${x1} ${y1}C${x1 + 55} ${y1} ${x2 - 55} ${y2} ${x2} ${y2}`; }
      s += `<path class="bl${e.passages[j].gold ? ' gold' : ''}" data-p="${j}" d="${d}"/>`;
    }
    for (const j of idx) METHODS.forEach((m, c) => {
      const ranks = METHODS.map((mm, cc) => `${mm.name} ${rankOf[cc][j] + 1}`).join(' · ');
      s += `<g class="bc${e.passages[j].gold ? ' gold' : ''}" data-p="${j}" data-tip="${esc(tipFor(e, j) + '<br>' + ranks)}"><circle cx="${colX[c]}" cy="${y(rankOf[c][j])}" r="8.5"/><text x="${colX[c]}" y="${y(rankOf[c][j]) + 3.5}">${L(j)}</text></g>`;
    });
    const res = METHODS.map(m => topK(e, e.scores[m.id], 5));
    res.forEach((t, c) => { s += `<text x="${colX[c]}" y="${Hh - 12}" text-anchor="middle" class="t-mono${t.all ? ' t-strong' : ''}">${t.all ? '✓ all gold' : `✗ ${t.found} of ${t.nGold} gold`}</text>`; });
    const el = $('#bump'); el.innerHTML = s + '</svg>';
    const svg = $('svg', el);
    svg.onmouseover = ev => { const g = ev.target.closest('[data-p]'); svg.classList.toggle('focus', !!g); svg.querySelectorAll('.on').forEach(x => x.classList.remove('on')); if (g) svg.querySelectorAll(`[data-p="${g.dataset.p}"]`).forEach(x => x.classList.add('on')); };
    svg.onmouseleave = () => { svg.classList.remove('focus'); };
    const join = a => (a.length > 1 ? a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1] : a[0]);
    const win = METHODS.filter((m, c) => res[c].all).map(m => m.name), lose = METHODS.filter((m, c) => !res[c].all).map(m => m.name);
    $('#bump-cap').textContent = (win.length === 4 ? 'All four rerankers get every gold passage into the top 5 here.'
      : win.length === 0 ? 'None of the four gets every gold passage into the top 5 here.'
      : `On this question ${join(win)} ${win.length > 1 ? 'get' : 'gets'} every gold passage into the top 5. ${join(lose)} ${lose.length > 1 ? 'do' : 'does'} not.`) + ' Hover a passage to trace it.';
  }

  /* ---------- view: graph and GNN ---------- */
  function renderBuild() {
    const e = ex(), k = state.knnK, pairs = knn(e, k), t = topK(e, scoresOn('gnn', e, pairs), 5), cc = connClass(e, pairs);
    const f = state.buildFocus, mine = f == null ? null : new Set(picks(e, f, k));
    drawGraph($('#g-build'), e, { pairs, ring: t.top, focus: f, label: `Similarity graph with k = ${k}`, onPick: i => { state.buildFocus = state.buildFocus === i ? null : i; renderBuild(); } });
    let h = `<h4>GNN top 5 on this graph ${verdict(t)}</h4>`;
    t.order.slice(0, 5).forEach(j => { h += `<div class="it">${chip(e, j, true)}<span>${esc(e.passages[j].title)}</span></div>`; });
    if (f != null) h += `<h4 style="margin-top:.7rem">Passage ${L(f)} picked</h4>` + ([...mine].map(j => `<div class="it">${chip(e, j, true)}<span>${esc(e.passages[j].title)} <span class="cap">· ${e.sim[f][j].toFixed(2)}</span></span></div>`).join('') || '<div class="cap">nothing at k = 0</div>');
    else h += '<div class="cap" style="margin-top:.5rem">Select a passage to list the neighbours it picked.</div>';
    $('#g-build-list').innerHTML = h;
    $('#g-build-readout').innerHTML = `<span>edges <b>${pairs.length}</b></span><span>edges joining two gold passages <b>${cc.gg}</b></span><span>gold passages are <b>${k === 0 ? 'isolated' : cc.cls}</b></span>`;
  }
  function renderAtt() {
    const e = ex(), pairs = e.k3, out = gat('gnn', e, pairs);
    if (state.attNode == null) { const o = ranking(e.scores.cosine); state.attNode = o.slice().reverse().find(j => e.passages[j].gold); }
    const i = state.attNode, w = {}; out.att[i].forEach(a => { w[a.j] = a.w; });
    drawGraph($('#g-att'), e, { pairs, focus: i, weights: w, label: `Attention paid by passage ${L(i)}`, onPick: j => { state.attNode = j; renderAtt(); } });
    const rows = out.att[i].slice().sort((a, b) => b.w - a.w);
    let h = `<h4>Passage ${L(i)} listens to</h4>`;
    rows.forEach(a => {
      h += `<div class="it">${chip(e, a.j, true)}<span>${a.j === i ? '<em>itself</em>' : esc(e.passages[a.j].title)}</span></div>
        <div class="row" style="grid-template-columns:minmax(0,1fr);cursor:default;padding:0 0 .25rem 1.75rem"><span class="bar"><i style="width:${(a.w * 100).toFixed(0)}%;background:var(--m-gnn)"></i>${(a.w * 100).toFixed(0)}%</span></div>`;
    });
    $('#g-att-list').innerHTML = h + '<div class="cap">Select another passage in the graph.</div>';
  }

  /* ---------- view: experiments (full-data + Luke's RQ2/RQ3) ---------- */
  const FULL_RQ1 = {
    musique: {
      label: 'MuSiQue-Ans', n_train: '18,012', n_val: '1,926', n_dev: '2,417',
      note: 'Grouped val split (0% train–dev gold overlap). Cleanest generalization benchmark. *Hybrid trained on in-sample CE scores.',
      rows: {
        random:        { r5: 0.250, ag5: 0.025, agg: 0.001, mrr: 0.324 },
        cosine:        { r5: 0.704, ag5: 0.395, agg: 0.171, mrr: 0.876 },
        ce_pretrained: { r5: 0.649, ag5: 0.305, agg: 0.142, mrr: 0.873 },
        cross_encoder: { r5: 0.852, ag5: 0.662, agg: 0.374, mrr: 0.945 },
        gnn_k0:        { r5: 0.700, ag5: 0.393, agg: 0.157, mrr: 0.839 },
        gnn:           { r5: 0.658, ag5: 0.365, agg: 0.113, mrr: 0.736 },
        hybrid:        { r5: 0.757, ag5: 0.477, agg: 0.257, mrr: 0.923 },
      },
    },
    hotpotqa: {
      label: 'HotpotQA (distractor)', n_train: '81,166', n_val: '9,019', n_dev: '7,384',
      note: 'All 2-hop, ≤10 candidates (recall@10 = 100%). 59.1% of dev gold passages also appear as gold in train. *Hybrid has in-sample CE leak.',
      rows: {
        random:        { r5: 0.501, ag5: 0.223, agg: 0.020, mrr: 0.429 },
        cosine:        { r5: 0.925, ag5: 0.854, agg: 0.560, mrr: 0.949 },
        ce_pretrained: { r5: 0.867, ag5: 0.739, agg: 0.457, mrr: 0.953 },
        cross_encoder: { r5: 0.993, ag5: 0.986, agg: 0.874, mrr: 0.989 },
        gnn_k0:        { r5: 0.955, ag5: 0.913, agg: 0.637, mrr: 0.950 },
        gnn:           { r5: 0.862, ag5: 0.745, agg: 0.239, mrr: 0.793 },
        hybrid:        { r5: 0.952, ag5: 0.906, agg: 0.360, mrr: 0.882 },
      },
    },
    '2wiki': {
      label: '2WikiMultiHopQA', n_train: '150,708', n_val: '16,746', n_dev: '12,576',
      note: '9,825 two-hop + 2,751 four-hop, ≤10 candidates. 68.1% of dev gold passages also appear as gold in train. *Hybrid has in-sample CE leak.',
      rows: {
        random:        { r5: 0.505, ag5: 0.184, agg: 0.019, mrr: 0.475 },
        cosine:        { r5: 0.876, ag5: 0.699, agg: 0.433, mrr: 0.989 },
        ce_pretrained: { r5: 0.829, ag5: 0.615, agg: 0.370, mrr: 0.981 },
        cross_encoder: { r5: 0.998, ag5: 0.995, agg: 0.958, mrr: 1.000 },
        gnn_k0:        { r5: 0.985, ag5: 0.969, agg: 0.825, mrr: 0.982 },
        gnn:           { r5: 0.922, ag5: 0.823, agg: 0.443, mrr: 0.873 },
        hybrid:        { r5: 0.988, ag5: 0.976, agg: 0.903, mrr: 0.991 },
      },
    },
  };

  const FULL_RQ2 = {
    musique: {
      label: 'MuSiQue dev (2,417 questions, k = 3)', edges: [3.1, 22.6, 74.3],
      groups: [
        { name: 'All linked', n: 1460, cosine: 0.486, gnn_k0: 0.487, gnn: 0.521, hybrid: 0.564, cross_encoder: 0.749 },
        { name: 'Some linked', n: 550, cosine: 0.156, gnn_k0: 0.144, gnn: 0.104, hybrid: 0.276, cross_encoder: 0.442 },
        { name: 'None linked', n: 407, cosine: 0.388, gnn_k0: 0.396, gnn: 0.160, hybrid: 0.435, cross_encoder: 0.646 },
      ],
    },
    hotpotqa: {
      label: 'HotpotQA dev (7,384 questions, k = 3)', edges: [4.3, 36.2, 59.5],
      groups: [
        { name: 'All linked', n: 6592, cosine: 0.855, gnn_k0: 0.915, gnn: 0.792, hybrid: 0.932, cross_encoder: 0.987 },
        { name: 'None linked', n: 792, cosine: 0.838, gnn_k0: 0.899, gnn: 0.351, hybrid: 0.688, cross_encoder: 0.976 },
      ],
    },
    '2wiki': {
      label: '2Wiki dev (12,576 questions, k = 3)', edges: [7.9, 34.5, 57.7],
      groups: [
        { name: 'All linked', n: 10910, cosine: 0.675, gnn_k0: 0.969, gnn: 0.850, hybrid: 0.973, cross_encoder: 0.995 },
        { name: 'Some linked', n: 162, cosine: 0.093, gnn_k0: 0.938, gnn: 0.414, hybrid: 0.994, cross_encoder: 1.000 },
        { name: 'None linked', n: 1504, cosine: 0.944, gnn_k0: 0.974, gnn: 0.678, hybrid: 0.996, cross_encoder: 0.998 },
      ],
    },
  };

  const FULL_NOISE = {
    rates: [0, 0.1, 0.2, 0.3, 0.4, 0.5],
    flat: { cosine: 0.395, cross_encoder: 0.662 },
    delete: { gnn: [0.365, 0.362, 0.357, 0.356, 0.350, 0.351], hybrid: [0.477, 0.491, 0.503, 0.510, 0.519, 0.527] },
    insert: { gnn: [0.365, 0.356, 0.346, 0.338, 0.326, 0.318], hybrid: [0.477, 0.468, 0.462, 0.454, 0.446, 0.439] },
  };

  let rq1Ds = 'musique', rq2Ds = 'musique';

  function renderMetrics() {
    const ds = FULL_RQ1[rq1Ds];
    const rows = [
      ['random', 'Random', 'var(--ink3)'],
      ['cosine', 'Cosine (BGE-base)', 'var(--m-cos)'],
      ['ce_pretrained', 'Cross-encoder, pretrained', 'var(--ink3)'],
      ['cross_encoder', 'Cross-encoder, fine-tuned', 'var(--m-ce)'],
      ['gnn_k0', 'GNN, no edges (k=0)', 'var(--ink3)'],
      ['gnn', 'GNN (k=3)', 'var(--m-gnn)'],
      ['hybrid', 'Hybrid*', 'var(--m-hyb)'],
    ];
    let h = '<thead><tr><th>Reranker</th><th class="num">recall@5</th><th class="num">all_gold@G</th><th class="num">MRR</th><th>all_gold@5</th></tr></thead><tbody>';
    for (const [id, name, c] of rows) {
      const m = ds.rows[id];
      h += `<tr><td>${c.includes('ink3') ? name : `<strong>${name}</strong>`}</td><td class="num">${pct(m.r5)}</td><td class="num">${pct(m.agg)}</td><td class="num">${m.mrr.toFixed(3)}</td>
        <td><span class="cellbar" style="width:${(m.ag5 * 9).toFixed(2)}rem;background:${c}"></span><span class="mono">${pct(m.ag5)}</span></td></tr>`;
    }
    $('#metrics-table').innerHTML = h + '</tbody>';
    $('#metrics-cap').textContent = `${ds.label}: ${ds.n_train} train / ${ds.n_val} val / ${ds.n_dev} dev questions (1 seed). ${ds.note}`;
  }

  function renderConn() {
    const ds = FULL_RQ2[rq2Ds];
    const [gg, gd, dd] = ds.edges;
    $('#conn-edge-bar').innerHTML = `<div style="margin-bottom:.7rem">
      <div class="cap" style="margin-bottom:.25rem"><strong>Edge composition in k=3 graphs:</strong> <span style="color:var(--m-gnn)">${gg.toFixed(1)}% gold↔gold</span> · <span style="color:var(--gold)">${gd.toFixed(1)}% gold↔distractor</span> · ${dd.toFixed(1)}% distractor↔distractor</div>
      <div style="display:flex;height:12px;border-radius:4px;overflow:hidden;border:1px solid var(--line)">
        <div style="width:${gg}%;background:var(--m-gnn)" title="Gold-Gold ${gg}%"></div>
        <div style="width:${gd}%;background:var(--gold)" title="Gold-Distractor ${gd}%"></div>
        <div style="width:${dd}%;background:var(--line)" title="Distractor-Distractor ${dd}%"></div>
      </div></div>`;
    const RQ2_M = [
      { id: 'cosine', name: 'Cosine', c: 'var(--m-cos)' },
      { id: 'gnn_k0', name: 'GNN (no edges)', c: 'var(--ink3)' },
      { id: 'gnn', name: 'GNN (k=3)', c: 'var(--m-gnn)' },
      { id: 'hybrid', name: 'Hybrid*', c: 'var(--m-hyb)' },
      { id: 'cross_encoder', name: 'Cross-encoder', c: 'var(--m-ce)' },
    ];
    const W = 640, Hh = 235, x0 = 44, y0 = 20, ph = 155, nG = ds.groups.length, gw = (W - x0 - 10) / nG, bw = 22, gap = 3;
    let s = `<svg viewBox="0 0 ${W} ${Hh}" role="img" aria-label="all_gold@5 by connectivity group">`;
    for (let t = 0; t <= 4; t++) { const yy = y0 + ph - ph * t / 4; s += `<line x1="${x0}" x2="${W - 10}" y1="${yy}" y2="${yy}" class="${t ? 'grid' : 's-ink3'}"/><text x="${x0 - 6}" y="${yy + 4}" text-anchor="end" class="t-mono t-small">${t * 25}%</text>`; }
    ds.groups.forEach((c, gi) => {
      const gx = x0 + gi * gw + (gw - RQ2_M.length * bw - (RQ2_M.length - 1) * gap) / 2;
      RQ2_M.forEach((m, mi) => {
        const v = c[m.id];
        const bh = Math.max(1, ph * v), bx = gx + mi * (bw + gap), by = y0 + ph - bh;
        s += `<path d="M${bx} ${y0 + ph}V${by + 3}q0-3 3-3h${bw - 6}q3 0 3 3V${y0 + ph}z" fill="${m.c}" data-tip="<b>${m.name}</b> · ${c.name}<br>all_gold@5 ${pct(v)} · n = ${c.n.toLocaleString()}"/><text x="${bx + bw / 2}" y="${by - 4}" text-anchor="middle" class="t-mono t-small">${(v * 100).toFixed(0)}</text>`;
      });
      const diff = (c.gnn - c.gnn_k0) * 100;
      s += `<text x="${x0 + gi * gw + gw / 2}" y="${y0 + ph + 18}" text-anchor="middle" class="t-strong">${c.name}</text>
            <text x="${x0 + gi * gw + gw / 2}" y="${y0 + ph + 34}" text-anchor="middle" class="t-small">n = ${c.n.toLocaleString()} · edges ${diff >= 0 ? '+' : ''}${diff.toFixed(1)} pp</text>`;
    });
    $('#conn-chart').innerHTML = `<div class="scroll-x">${s}</svg></div>`;
    $('#conn-legend').innerHTML = RQ2_M.map(m => `<span><span class="dot" style="background:${m.c}"></span>${m.name}</span>`).join('');
    $('#conn-cap').textContent = `Full-data ${ds.label}, reproduced by scripts/connectivity.py. "edges" shows GNN (k=3) minus GNN (no edges).`;
  }

  function renderRq2Causal() {
    // Left SVG: paired gold-edge deletion CI plot; Right SVG: k=1..5 density sweep
    const W1 = 310, H1 = 195;
    const x1 = v => 72 + (v + 1.0) / 4.0 * 218;
    let s1 = `<svg viewBox="0 0 ${W1} ${H1}" role="img" aria-label="Causal gold-edge deletion rank loss">
      <text x="8" y="14" class="t-strong">Paired gold-edge deletion (n = 941)</text>
      <line x1="${x1(0)}" x2="${x1(0)}" y1="28" y2="146" class="s-ink3" stroke-dasharray="4 3"/>`;
    for (const v of [-1, 0, 1, 2, 3]) {
      s1 += `<line x1="${x1(v)}" x2="${x1(v)}" y1="28" y2="146" class="grid"/><text x="${x1(v)}" y="162" text-anchor="middle" class="t-mono t-small">${v > 0 ? '+' + v : v}</text>`;
    }
    const items = [
      { name: 'GNN', y: 64, mean: 2.34, lo: 2.131, hi: 2.548, c: 'var(--m-gnn)', lbl: '+2.34 pos' },
      { name: 'Hybrid', y: 116, mean: -0.53, lo: -0.654, hi: -0.398, c: 'var(--m-hyb)', lbl: '−0.53 pos' },
    ];
    for (const it of items) {
      s1 += `<text x="64" y="${it.y + 4}" text-anchor="end" class="t-strong">${it.name}</text>
        <line x1="${x1(it.lo)}" x2="${x1(it.hi)}" y1="${it.y}" y2="${it.y}" stroke="${it.c}" stroke-width="3"/>
        <circle cx="${x1(it.mean)}" cy="${it.y}" r="5.5" fill="${it.c}" data-tip="<b>${it.name}</b><br>Extra rank loss: ${it.lbl}<br>95% CI [${it.lo.toFixed(2)}, ${it.hi.toFixed(2)}]"/>
        <text x="${x1(it.mean)}" y="${it.y - 11}" text-anchor="middle" class="t-mono t-small" fill="${it.c}">${it.lbl}</text>`;
    }
    s1 += `<text x="180" y="182" text-anchor="middle" class="t-small">extra rank loss vs distractor deletion</text></svg>`;

    const W2 = 310, H2 = 195, x0 = 42, y0 = 28, pw = 210, ph = 118;
    const ks = [1, 2, 3, 4, 5], x2 = i => x0 + pw * i / 4, y2 = v => y0 + ph - ph * (v - 0.2) / 0.6;
    let s2 = `<svg viewBox="0 0 ${W2} ${H2}" role="img" aria-label="Retrieval across graph density k=1..5">
      <text x="8" y="14" class="t-strong">Density sweep k = 1..5 (n = 2,417)</text>`;
    for (const v of [0.2, 0.4, 0.6, 0.8]) {
      s2 += `<line x1="${x0}" x2="${x0 + pw}" y1="${y2(v)}" y2="${y2(v)}" class="${v === 0.2 ? 's-ink3' : 'grid'}"/><text x="${x0 - 6}" y="${y2(v) + 4}" text-anchor="end" class="t-mono t-small">${Math.round(v * 100)}%</text>`;
    }
    ks.forEach((k, i) => { s2 += `<text x="${x2(i)}" y="${y0 + ph + 16}" text-anchor="middle" class="t-mono t-small">k=${k}</text>`; });
    const lines = [
      { name: 'CE', c: 'var(--m-ce)', dash: true, vals: [0.662, 0.662, 0.662, 0.662, 0.662] },
      { name: 'Hybrid', c: 'var(--m-hyb)', dash: false, vals: [0.530, 0.501, 0.477, 0.451, 0.416] },
      { name: 'Cosine', c: 'var(--m-cos)', dash: true, vals: [0.395, 0.395, 0.395, 0.395, 0.395] },
      { name: 'GNN', c: 'var(--m-gnn)', dash: false, vals: [0.404, 0.387, 0.365, 0.329, 0.301] },
    ];
    for (const ln of lines) {
      s2 += `<polyline fill="none" stroke="${ln.c}" stroke-width="2"${ln.dash ? ' stroke-dasharray="4 3"' : ''} points="${ln.vals.map((v, i) => x2(i) + ',' + y2(v).toFixed(1)).join(' ')}"/>`;
      if (!ln.dash) ln.vals.forEach((v, i) => { s2 += `<circle cx="${x2(i)}" cy="${y2(v).toFixed(1)}" r="3.5" fill="${ln.c}" data-tip="<b>${ln.name}</b> · k=${ks[i]}<br>all_gold@5 ${pct(v)}"/>`; });
      s2 += `<text x="${x0 + pw + 6}" y="${(y2(ln.vals[4]) + 4).toFixed(1)}" class="t-small">${ln.name}</text>`;
    }
    s2 += `<text x="${x0 + pw / 2}" y="182" text-anchor="middle" class="t-small">neighbors per passage (fixed k=3 weights)</text></svg>`;
    $('#rq2-causal-chart').innerHTML = `<div class="minis" style="grid-template-columns:repeat(auto-fit,minmax(16rem,1fr))">${s1}${s2}</div>`;
  }

  function renderNoise() {
    const e = ex(), n = e.passages.length, rate = state.noiseRate / 100;
    const c = corrupt(e.k3, n, state.noiseMode, rate, state.noiseSeed * 7919 + state.ex);
    drawGraph($('#g-noise'), e, { pairs: c.pairs, del: c.del, add: c.add, label: `Graph with ${state.noiseRate}% of edges ${state.noiseMode === 'delete' ? 'deleted' : 'inserted'}` });
    const chips = t => t.order.slice(0, 5).map(j => chip(e, j, true)).join(' ');
    let h = '';
    for (const m of [METHODS[2], METHODS[3]]) {
      const clean = topK(e, e.scores[m.id], 5), noisy = topK(e, scoresOn(m.id, e, c.pairs), 5);
      h += `<div class="mini"><h4><span><span class="dot" style="background:${m.c}"></span> ${m.name}</span>${verdict(noisy)}</h4>
        <div class="it"><span class="cap" style="width:3.6rem">clean</span><span>${chips(clean)}</span></div>
        <div class="it"><span class="cap" style="width:3.6rem">noisy</span><span>${chips(noisy)}</span></div></div>`;
    }
    const ce = topK(e, e.scores.cross_encoder, 5);
    h += `<div class="mini"><h4><span><span class="dot" style="background:${METHODS[1].c}"></span> Cross-encoder</span>${verdict(ce)}</h4>
      <div class="it"><span class="cap" style="width:3.6rem">no graph</span><span>${chips(ce)}</span></div></div>
      <div class="cap">${c.del.length ? `${c.del.length} of ${e.k3.length} edges deleted.` : c.add.length ? `${c.add.length} random edges inserted next to the original ${e.k3.length}.` : 'The clean graph.'} Each row is that reranker's top 5.</div>`;
    $('#g-noise-lists').innerHTML = h;
  }

  function renderNoiseChart() {
    const N = FULL_NOISE, W = 300, Hh = 210, x0 = 40, y0 = 14, pw = 196, ph = 150;
    const lo = 0.25, hi = 0.72;
    const x = i => x0 + pw * i / (N.rates.length - 1), y = v => y0 + ph - ph * (v - lo) / (hi - lo);
    const panel = (mode, title) => {
      let s = `<svg viewBox="0 0 ${W} ${Hh}" role="img" aria-label="all_gold@5 as edges are ${title}"><text x="${x0}" y="10" class="t-strong">Edges ${title}</text>`;
      for (const v of [0.3, 0.4, 0.5, 0.6, 0.7]) { const yy = y(v); s += `<line x1="${x0}" x2="${x0 + pw}" y1="${yy}" y2="${yy}" class="grid"/><text x="${x0 - 6}" y="${yy + 4}" text-anchor="end" class="t-mono t-small">${Math.round(v * 100)}%</text>`; }
      N.rates.forEach((r, i) => { s += `<text x="${x(i)}" y="${y0 + ph + 16}" text-anchor="middle" class="t-mono t-small">${Math.round(r * 100)}%</text>`; });
      s += `<text x="${x0 + pw / 2}" y="${y0 + ph + 34}" text-anchor="middle" class="t-small">share of edges ${title}</text>`;
      const ends = [];
      for (const m of METHODS) {
        const flat = N.flat[m.id] != null, vals = flat ? N.rates.map(() => N.flat[m.id]) : N[mode][m.id];
        s += `<polyline fill="none" stroke="${m.c}" stroke-width="2"${flat ? ' stroke-dasharray="5 4"' : ''} points="${vals.map((v, i) => x(i) + ',' + y(v).toFixed(1)).join(' ')}"/>`;
        if (!flat) vals.forEach((v, i) => { s += `<circle cx="${x(i)}" cy="${y(v).toFixed(1)}" r="4" fill="${m.c}" stroke="var(--surface)" stroke-width="2" data-tip="<b>${m.name}</b> · ${Math.round(N.rates[i] * 100)}% ${title}<br>all_gold@5 ${pct(v)}"/><circle cx="${x(i)}" cy="${y(v).toFixed(1)}" r="11" fill="transparent" data-tip="<b>${m.name}</b> · ${Math.round(N.rates[i] * 100)}% ${title}<br>all_gold@5 ${pct(v)}"/>`; });
        ends.push({ m, y: y(vals[vals.length - 1]) });
      }
      ends.sort((a, b) => a.y - b.y);
      for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 13) ends[i].y = ends[i - 1].y + 13;
      for (const en of ends) s += `<text x="${x0 + pw + 8}" y="${(en.y + 4).toFixed(1)}" class="t-small">${en.m.name === 'Cross-encoder' ? 'Cross-enc.' : en.m.name}</text>`;
      return s + '</svg>';
    };
    $('#noise-chart').innerHTML = `<div class="minis" style="grid-template-columns:repeat(auto-fit,minmax(15rem,1fr))">${panel('insert', 'inserted')}${panel('delete', 'deleted')}</div>`;
    $('#noise-legend').innerHTML = METHODS.map(m => `<span><span class="ln" style="border-color:${m.c}${N.flat[m.id] != null ? ';border-top-style:dashed' : ''}"></span>${m.name}${N.flat[m.id] != null ? ' (no graph)' : ''}</span>`).join('');
    $('#noise-cap').textContent = 'Luke\'s full MuSiQue RQ3 sweep (2,417 dev questions, 5 random seeds per level, fixed k=3 checkpoints). Bottom: removing 100% of passage edges from the same Hybrid checkpoint closes 91.3% of its gap to Cross-encoder.';

    // Mic-drop 0-edge Hybrid recovery bar chart
    const bars = [
      { lbl: 'Hybrid (clean k=3 graph)', v: 0.4775, n: '1,154 / 2,417', c: 'var(--m-hyb)' },
      { lbl: 'Hybrid (all passage edges removed)', v: 0.6458, n: '1,561 / 2,417  (+16.8 pp · 91.3% recovered)', c: 'var(--gold)' },
      { lbl: 'Cross-encoder alone', v: 0.6620, n: '1,600 / 2,417', c: 'var(--m-ce)' },
    ];
    let bh = '<div style="border-top:1px solid var(--line);padding-top:.8rem"><h4 style="margin:0 0 .5rem;font-size:.95rem">Diagnostic: removing all passage edges recovers 91% of Hybrid\'s gap to CE</h4>';
    for (const b of bars) {
      bh += `<div style="display:grid;grid-template-columns:15.5rem minmax(0,1fr);align-items:center;gap:.6rem;margin:.35rem 0">
        <span style="font-size:.86rem">${b.lbl}</span>
        <div><span class="cellbar" style="width:${(b.v * 14).toFixed(2)}rem;height:.95rem;background:${b.c}"></span><span class="mono" style="font-size:.86rem">${(b.v * 100).toFixed(2)}%</span> <span class="cap">${b.n}</span></div></div>`;
    }
    $('#hybrid-gap-chart').innerHTML = bh + '</div>';
  }

  /* ---------- wiring ---------- */
  function renderExample() { renderExampleBar(); renderRanking(); renderChain(); renderBump(); renderBuild(); renderAtt(); renderNoise(); }
  const sel = $('#ex-select');
  sel.innerHTML = D.examples.map((e, i) => `<option value="${i}">${e.hops}-hop · ${esc(e.question.length > 58 ? e.question.slice(0, 56) + '…' : e.question)}</option>`).join('');
  sel.onchange = () => { state.ex = +sel.value; state.sel = state.attNode = state.buildFocus = null; renderExample(); };
  $('#k-slider').oninput = ev => { state.k = +ev.target.value; $('#k-out').textContent = state.k; renderRanking(); };
  $('#gold-toggle').onchange = ev => { state.showGold = ev.target.checked; renderRanking(); };
  $('#rank-list').onclick = ev => { const r = ev.target.closest('.row'); if (r) { state.sel = +r.dataset.j; renderRanking(); } };
  $('#knn-k').oninput = ev => { state.knnK = +ev.target.value; $('#knn-out').textContent = state.knnK; renderBuild(); };
  const setMode = m => { state.noiseMode = m; $('#noise-del').setAttribute('aria-pressed', m === 'delete'); $('#noise-add').setAttribute('aria-pressed', m === 'insert'); renderNoise(); };
  $('#noise-del').onclick = () => setMode('delete'); $('#noise-add').onclick = () => setMode('insert');
  $('#noise-rate').oninput = ev => { state.noiseRate = +ev.target.value; $('#noise-out').textContent = state.noiseRate + '%'; renderNoise(); };
  $('#noise-resample').onclick = () => { state.noiseSeed++; renderNoise(); };
  document.querySelectorAll('[data-rq1-ds]').forEach(btn => {
    btn.onclick = () => {
      rq1Ds = btn.dataset.rq1Ds;
      document.querySelectorAll('[data-rq1-ds]').forEach(b => b.setAttribute('aria-pressed', b === btn));
      renderMetrics();
    };
  });
  document.querySelectorAll('[data-rq2-ds]').forEach(btn => {
    btn.onclick = () => {
      rq2Ds = btn.dataset.rq2Ds;
      document.querySelectorAll('[data-rq2-ds]').forEach(b => b.setAttribute('aria-pressed', b === btn));
      renderConn();
    };
  });
  document.querySelectorAll('[data-caveat]').forEach(el => {
    el.innerHTML = `<strong>Interactive worked examples here</strong> use the small local run's weights (${D.run.n_train.toLocaleString()} train / ${D.run.n_dev} dev MuSiQue) so the GNN can run live in your browser. See the <strong>Experiments</strong> tab for the official full-data results across all three datasets.`;
  });

  /* ---------- view: work plan (critical-path method, Sunday 29 Nov) ---------- */
  const plan = { all: true, gen: false, fix: false };
  const DONE_IDS = new Set(['I1', 'I2', 'I3', 'M1', 'M2', 'M3', 'M4', 'O1', 'O2', 'O3', 'Q1', 'Q2', 'Q3', 'Q4', 'P1']);
  const OWNERS = ['Andrew', 'Luke', 'Bao', 'Justin', 'Everyone'];
  function planTasks() {
    const { all, gen, fix } = plan, T = [];
    const t = (id, who, name, deps, hands, machine) => T.push({ id, who, name, deps: deps.filter(Boolean), hands, machine: machine || 0, done: DONE_IDS.has(id) });
    t('I1', 'Andrew', "Merge Bao's branch into master", [], 0.5);
    t('I2', 'Andrew', 'Merge the cache and hop-count fixes', ['I1'], 0.5);
    t('I3', 'Andrew', 'Full-run script with resume', ['I2'], 1, 0.2);
    t('M1', 'Andrew', 'MuSiQue: embeddings and baselines', ['I3'], 0.2, 0.7);
    t('M2', 'Andrew', 'MuSiQue: cross-encoder, train and score', ['M1'], 0.3, 1.1);
    t('M3', 'Andrew', 'MuSiQue: GNN, no-edge GNN, hybrid', ['M2'], 0.2, 0.1);
    t('M4', 'Andrew', 'MuSiQue results table, scores to Drive', ['M3'], 0.5);
    t('O1', 'Andrew', 'HotpotQA and 2Wiki: embeddings', ['M3'], 0.2, 3.7);
    t('O2', 'Andrew', 'HotpotQA and 2Wiki: cross-encoder', ['O1'], 0.3, 7.1);
    t('O3', 'Andrew', 'HotpotQA and 2Wiki: GNN, hybrid, tables', ['O2'], 0.5, 0.3);
    if (gen) t('G3', 'Andrew', 'Generate answers, 500 MuSiQue questions', ['G2', 'M4'], 0.3, 1.2);
    if (fix) t('X1', 'Andrew', 'Method-fix runs: GNN ties, hybrid leak', ['M4'], 1.5, 1.5);
    t('Q1', 'Luke', 'RQ2: connectivity definition and code', ['I1'], 1);
    t('Q2', 'Luke', 'RQ3: edge-noise sweep code', ['Q1'], 1);
    t('Q3', 'Luke', 'RQ2 on MuSiQue, figure', ['Q2', 'M4'], 1, 0.1);
    t('Q4', 'Luke', 'RQ3 on MuSiQue, figure', ['Q3'], 1, 0.2);
    t('Q5', 'Luke', 'RQ2 and RQ3 on the other two datasets', ['Q4', 'O3'], 1, 0.2);
    t('P1', 'Bao', 'Poster layout, intro, method, data panels', [], 2);
    t('P2', 'Bao', 'Poster results panels, MuSiQue', ['P1', 'M4', 'Q3', 'Q4', 'C1', gen && 'G4', fix && 'X1'], 2);
    if (all) t('P3', 'Bao', 'Add HotpotQA and 2Wiki to the poster', ['P2', 'O3', 'Q5'], 1);
    if (gen) { t('G1', 'Justin', 'Choose the answer model and sample size', [], 0.5); t('G2', 'Justin', 'Generation and EM/F1 code', ['G1', 'I1'], 1.5, 0.3); }
    t('C1', 'Justin', 'Qualitative cases and graph pictures', ['M4'], 1.5);
    if (gen) t('G4', 'Justin', 'Answer metrics table', ['G3'], 0.5);
    t('W1', 'Justin', 'Report: method, data, related work', [], 3);
    t('P4', 'Everyone', 'Review, export, submit the poster', [all ? 'P3' : 'P2'], 1);
    t('W2', 'Everyone', 'Report: results and discussion', ['P4', 'W1', 'O3', 'Q5'], 3);
    t('W3', 'Everyone', 'Report: edit and submit', ['W2'], 2);
    const by = {}; T.forEach(x => { by[x.id] = x; });
    const seen = new Set(), order = [];
    const visit = x => { if (seen.has(x.id)) return; x.deps.forEach(d => visit(by[d])); seen.add(x.id); order.push(x); };
    T.forEach(visit);
    order.forEach(x => { x.dur = x.done ? 0 : x.hands + x.machine; x.es = Math.max(0, ...x.deps.map(d => by[d].ef)); x.ef = x.es + x.dur; x.lf = null; });
    const end = by.P4.ef; by.P4.lf = end;
    for (let i = order.length - 1; i >= 0; i--) { const x = order[i]; if (x.lf == null) continue; x.slack = x.lf - x.ef; for (const d of x.deps) { const ls = x.lf - x.dur; by[d].lf = by[d].lf == null ? ls : Math.min(by[d].lf, ls); } }
    T.forEach(x => { x.crit = !x.done && x.lf != null && x.slack < 1e-6; });
    return { T, order, end };
  }
  const hrs = v => (Math.round(v * 10) / 10).toString().replace(/\.0$/, '') + ' h';
  function renderPlan() {
    const { T, order, end } = planTasks(), total = Math.max(2, ...T.map(x => x.ef));
    const W = 900, x0 = 318, rh = 22, pw = W - x0 - 16, step = total > 30 ? 4 : 2, span = Math.ceil(total / step) * step, X = v => x0 + pw * v / span;
    const rows = []; for (const who of OWNERS) { const ts = T.filter(x => x.who === who).sort((a, b) => a.es - b.es); if (ts.length) { rows.push({ lane: who, hands: ts.reduce((a, x) => a + (x.done ? 0 : x.hands), 0) }); ts.forEach(x => rows.push(x)); } }
    const Hh = 30 + rows.length * rh + 8;
    let s = `<svg viewBox="0 0 ${W} ${Hh}" style="min-width:760px" role="img" aria-label="Schedule of remaining work by person, with the critical path">`;
    for (let v = 0; v <= span; v += step) s += `<line x1="${X(v)}" x2="${X(v)}" y1="22" y2="${Hh - 6}" class="grid"/><text x="${X(v)}" y="14" text-anchor="middle" class="t-mono t-small">${v} h</text>`;
    rows.forEach((r, i) => {
      const y = 30 + i * rh;
      if (r.lane) { s += `<rect x="0" y="${y + 2}" width="${W}" height="${rh - 4}" class="glane"/><text x="6" y="${y + 15}" class="t-mono t-small">${esc(r.lane.toUpperCase())} · ${hrs(r.hands)} HANDS-ON LEFT</text>`; return; }
      if (r.done) {
        s += `<g opacity="0.5"><text x="6" y="${y + 15}" class="t-mono">${r.id}</text><text x="34" y="${y + 15}">${esc(r.name)}</text><text x="${X(r.es) + 4}" y="${y + 15}" class="t-small">✓ done</text></g>`;
        return;
      }
      const tipText = `<b>${r.id} · ${esc(r.name)}</b><br>${r.who} · hands-on ${hrs(r.hands)} · machine ${hrs(r.machine)}<br>starts at ${hrs(r.es)}, ends at ${hrs(r.ef)}${r.lf == null ? '<br>feeds the report only (due Dec 15)' : r.crit ? '<br>on the critical path' : '<br>slack ' + hrs(r.slack)}`;
      s += `<g data-tip="${esc(tipText)}"><text x="6" y="${y + 15}" class="t-mono${r.crit ? ' t-strong' : ''}">${r.id}</text><text x="34" y="${y + 15}" class="${r.crit ? 't-strong' : ''}">${esc(r.name)}</text>`;
      if (r.lf != null && !r.crit) s += `<line class="gslack" x1="${X(r.ef)}" x2="${X(r.lf)}" y1="${y + 11}" y2="${y + 11}"/>`;
      s += `<rect class="gbar${r.crit ? ' crit' : ''}" x="${X(r.es)}" y="${y + 4}" width="${Math.max(3, X(r.ef) - X(r.es))}" height="${rh - 8}" rx="2"/></g>`;
    });
    s += `<line class="gdone" x1="${X(end)}" x2="${X(end)}" y1="22" y2="${Hh - 6}"/>`;
    $('#plan-gantt').innerHTML = s + '</svg>';
    const crit = order.filter(x => x.crit), toPoster = T.filter(x => !x.done && x.lf != null);
    $('#plan-readout').innerHTML = `<span>poster ready after <b>${hrs(end)}</b> back to back</span><span>hands-on left <b>${hrs(toPoster.reduce((a, x) => a + x.hands, 0))}</b></span><span>machine left <b>${hrs(toPoster.reduce((a, x) => a + x.machine, 0))}</b></span>`;
    $('#plan-cap').innerHTML = `Critical path: <span class="mono">${crit.map(x => x.id).join(' → ')}</span>. Poster due Wed Dec 2, 10am; final report due Tue Dec 15.`;
    let h = '<thead><tr><th>ID</th><th>Item</th><th>Waits on</th><th class="num">Hands-on</th><th class="num">Machine</th><th class="num">Status / Slack</th></tr></thead><tbody>';
    rows.forEach(r => {
      if (r.lane) { h += `<tr><td class="lane" colspan="6">${esc(r.lane)} · ${hrs(r.hands)} hands-on left</td></tr>`; return; }
      const st = r.done ? '<span class="pill done">done</span>' : r.lf == null ? 'report (Dec 15)' : r.crit ? '0 · critical' : hrs(r.slack);
      h += `<tr class="${r.crit ? 'crit' : ''}"${r.done ? ' style="opacity:.55"' : ''}><td class="mono">${r.id}</td><td>${esc(r.name)}</td><td class="mono">${r.deps.join(', ') || '—'}</td><td class="num">${hrs(r.hands)}</td><td class="num">${r.machine ? hrs(r.machine) : '—'}</td><td class="num">${st}</td></tr>`;
    });
    $('#plan-table').innerHTML = h + '</tbody>';
  }
  for (const k of ['all', 'gen', 'fix']) $('#plan-' + k).onchange = ev => { plan[k] = ev.target.checked; renderPlan(); };

  /* ---------- view: BridgeGNN (follow-up architecture study) ---------- */
  // 1. Interactive @5 vs @G metric demo
  const mgState = { g: 2, slots: [true, false, false, true, false, false, false, false, false, false] };
  function applyMgPreset(preset) {
    const g = mgState.g;
    const arr = Array(10).fill(false);
    if (preset === 'exact') { for (let i = 0; i < g; i++) arr[i] = true; }
    else if (preset === 'top5') {
      // Put gold inside slots 0..4, with at least one distractor before the last gold
      const picks = g === 2 ? [0, 3] : g === 3 ? [0, 2, 4] : [0, 1, 3, 4];
      picks.forEach(i => { arr[i] = true; });
    } else {
      // One gold drops out of top-5 (rank 7)
      for (let i = 0; i < g - 1; i++) arr[i] = true;
      arr[6] = true;
    }
    mgState.slots = arr;
    renderMetricDemo();
  }
  function renderMetricDemo() {
    const g = mgState.slots.filter(Boolean).length;
    const inTop5 = mgState.slots.slice(0, 5).filter(Boolean).length;
    const inTopG = mgState.slots.slice(0, g).filter(Boolean).length;
    const ag5 = g > 0 && inTop5 === g;
    const agG = g > 0 && inTopG === g;
    const rec5 = g > 0 ? (100 * inTop5 / g).toFixed(0) : '0';
    $('#mg-slots').innerHTML = mgState.slots.map((isGold, idx) => {
      const cls = ['slot', isGold ? 'gold' : '', idx < g ? 'in-g' : '', idx < 5 ? 'in-5' : ''].filter(Boolean).join(' ');
      return `<button type="button" class="${cls}" data-mg-idx="${idx}" title="Click to toggle gold/distractor">
        <span class="s-rk">#${idx + 1}</span><span>${isGold ? 'GOLD' : 'dist'}</span>
      </button>`;
    }).join('');
    $('#mg-readout').innerHTML = `
      <span>G (this question's gold count) = <b>${g}</b></span>
      <span>recall@5 = <b>${rec5}%</b> (${inTop5}/${g})</span>
      <span>all_gold@5 = <b style="color:${ag5 ? 'var(--m-gnn)' : 'var(--noise)'}">${ag5 ? '1 (PASS)' : '0 (FAIL)'}</b></span>
      <span>all_gold@G = <b style="color:${agG ? 'var(--m-gnn)' : 'var(--noise)'}">${agG ? '1 (EXACT TOP-' + g + ')' : '0 (DISTRACTOR ABOVE GOLD)'}</b></span>`;
  }
  document.querySelectorAll('[data-mg-g]').forEach(btn => {
    btn.onclick = () => {
      mgState.g = +btn.dataset.mgG;
      document.querySelectorAll('[data-mg-g]').forEach(b => b.setAttribute('aria-pressed', b === btn));
      const activePreset = document.querySelector('[data-mg-preset][aria-pressed="true"]');
      applyMgPreset(activePreset ? activePreset.dataset.mgPreset : 'top5');
    };
  });
  document.querySelectorAll('[data-mg-preset]').forEach(btn => {
    btn.onclick = () => {
      document.querySelectorAll('[data-mg-preset]').forEach(b => b.setAttribute('aria-pressed', b === btn));
      applyMgPreset(btn.dataset.mgPreset);
    };
  });
  $('#mg-slots').onclick = ev => {
    const b = ev.target.closest('[data-mg-idx]');
    if (!b) return;
    const i = +b.dataset.mgIdx;
    // Keep at least 1 gold and at most 5 gold
    const cnt = mgState.slots.filter(Boolean).length;
    if (mgState.slots[i] && cnt <= 1) return;
    if (!mgState.slots[i] && cnt >= 5) return;
    mgState.slots[i] = !mgState.slots[i];
    mgState.g = mgState.slots.filter(Boolean).length;
    document.querySelectorAll('[data-mg-preset]').forEach(el => el.setAttribute('aria-pressed', 'false'));
    renderMetricDemo();
  };

  // 2. Interactive 8-Channel Edge Matrix / Chain Inspector
  const echState = { bge: true, title: true, tfidf: false, cap: false };
  function renderBridgeEdgeInspector() {
    const W = 720, Hh = 220;
    const nodes = [
      { id: 'h1', x: 105, y: 74, lbl: 'Hop 1 (Gold)', sub: 'Album X by Artist Y', gold: true },
      { id: 'h2', x: 355, y: 74, lbl: 'Hop 2 (Gold)', sub: 'Artist Y born in Town Z', gold: true },
      { id: 'h3', x: 605, y: 74, lbl: 'Hop 3 (Gold)', sub: 'Town Z is in State W', gold: true },
      { id: 'd1', x: 155, y: 174, lbl: 'Distractor A', sub: 'Other album (same genre)', gold: false },
      { id: 'd2', x: 365, y: 174, lbl: 'Distractor B', sub: 'Other artist in genre', gold: false },
      { id: 'd3', x: 575, y: 174, lbl: 'Distractor C', sub: 'Other town in State W', gold: false },
    ];
    const byId = Object.fromEntries(nodes.map(n => [n.id, n]));
    const edges = [
      // BGE cosine (topical clusters — hits distractors heavily)
      { ch: 'bge', a: 'h1', b: 'd1', dir: false, c: 'var(--m-cos)', dy: 0, tip: '<b>BGE cosine (0.76)</b><br>Same topic (music album) → distractor pulls Hop 1!' },
      { ch: 'bge', a: 'd1', b: 'd2', dir: false, c: 'var(--m-cos)', dy: 0, tip: '<b>BGE cosine (0.73)</b><br>Distractor cluster.' },
      { ch: 'bge', a: 'h1', b: 'h2', dir: false, c: 'var(--m-cos)', dy: -18, tip: '<b>BGE cosine (0.64)</b><br>Weak topical overlap between album &amp; biography.' },
      { ch: 'bge', a: 'h3', b: 'd3', dir: false, c: 'var(--m-cos)', dy: 0, tip: '<b>BGE cosine (0.79)</b><br>Both are geography stubs — distractor dominates cosine.' },
      // Title mention (directed i -> j: crisp forward hops!)
      { ch: 'title', a: 'h1', b: 'h2', dir: true, c: 'var(--gold)', dy: 0, tip: '<b>Title mention (Hop 1 → Hop 2)</b><br>Hop 1 text explicitly names title(Hop 2) = "Artist Y".<br>5.7× enrichment on CE-missed gold!' },
      { ch: 'title', a: 'h2', b: 'h3', dir: true, c: 'var(--gold)', dy: 0, tip: '<b>Title mention (Hop 2 → Hop 3)</b><br>Hop 2 text explicitly names title(Hop 3) = "Town Z".' },
      // TF-IDF (lexical overlap — catches rare shared words)
      { ch: 'tfidf', a: 'h1', b: 'h2', dir: false, c: 'var(--m-gnn)', dy: 16, tip: '<b>TF-IDF cosine</b><br>Shares rare entity tokens ("Artist", "Y"). Highest gold→gold k=1 precision (35.2%).' },
      { ch: 'tfidf', a: 'h2', b: 'h3', dir: false, c: 'var(--m-gnn)', dy: 16, tip: '<b>TF-IDF cosine</b><br>Shares rare place name ("Town Z").' },
      { ch: 'tfidf', a: 'h1', b: 'd1', dir: false, c: 'var(--m-gnn)', dy: 14, tip: '<b>TF-IDF cosine</b><br>Mild overlap on generic words ("album", "released").' },
      // Capitalized proper-noun entities
      { ch: 'cap', a: 'h1', b: 'h2', dir: false, c: 'var(--m-hyb)', dy: -32, tip: '<b>Shared capitalized entities</b><br>IDF-weighted proper-noun overlap ("Artist Y") — works even when the bridge entity is not the article title.' },
      { ch: 'cap', a: 'h2', b: 'h3', dir: false, c: 'var(--m-hyb)', dy: -22, tip: '<b>Shared capitalized entities</b><br>Catches "Town Z" even under alternate article titles.' },
    ];
    let s = `<svg viewBox="0 0 ${W} ${Hh}" role="img" aria-label="Illustrative 3-hop chain showing which edges each channel adds">
      <defs>
        <marker id="ar-gold" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path d="M0 0L10 5L0 10z" fill="var(--gold)"/></marker>
      </defs>`;
    for (const e of edges) {
      if (!echState[e.ch]) continue;
      const A = byId[e.a], B = byId[e.b];
      const mx = (A.x + B.x) / 2, my = (A.y + B.y) / 2 + e.dy;
      // Shorten endpoint slightly if directed arrow hits box edge
      let x2 = B.x, y2 = B.y;
      if (e.dir) { const dx = B.x - A.x, dy = B.y - A.y, d = Math.hypot(dx, dy); x2 = B.x - (dx / d) * 76; y2 = B.y - (dy / d) * 20; }
      const dPath = e.dy ? `M${A.x},${A.y} Q${mx},${my} ${x2},${y2}` : `M${A.x},${A.y} L${x2},${y2}`;
      const sw = e.ch === 'title' ? 3 : 2;
      const dash = e.ch === 'bge' ? ' stroke-dasharray="5 3"' : e.ch === 'cap' ? ' stroke-dasharray="2 3"' : '';
      s += `<path d="${dPath}" fill="none" stroke="${e.c}" stroke-width="${sw}"${dash}${e.dir ? ' marker-end="url(#ar-gold)"' : ''} opacity="0.9" data-tip="${esc(e.tip)}"/>`;
      s += `<path d="${dPath}" fill="none" stroke="transparent" stroke-width="14" data-tip="${esc(e.tip)}"/>`;
    }
    for (const n of nodes) {
      s += `<g transform="translate(${n.x},${n.y})">
        <rect x="-74" y="-22" width="148" height="44" rx="5" fill="${n.gold ? 'var(--gold-soft)' : 'var(--surface)'}" stroke="${n.gold ? 'var(--gold)' : 'var(--ink3)'}" stroke-width="${n.gold ? 2 : 1.3}"/>
        <text y="-3" text-anchor="middle" class="t-strong" style="font-size:11.5px">${n.lbl}</text>
        <text y="13" text-anchor="middle" class="t-small">${n.sub}</text>
      </g>`;
    }
    $('#br-edge-svg').innerHTML = s + '</svg>';
    const active = Object.keys(echState).filter(k => echState[k]);
    const stats = [
      echState.bge ? '<span>BGE k=3 Top5→Gold prec: <b>4.7%</b> (1-param bonus: <b>+1.28 pp</b> on CE)</span>' : '',
      echState.title ? '<span>Title <code>i→j</code> Top5→Gold prec: <b>10.5%</b> (<b>5.7×</b> enrichment; 1-param bonus: <b>+2.69 pp</b> on CE)</span>' : '',
      echState.tfidf ? '<span>TF-IDF k=1 Gold→Gold prec: <b>35.2%</b> (1-param bonus: <b>+2.28 pp</b> on CE)</span>' : '',
      echState.cap ? '<span>Shared entities + all channels (Stage 1): <b>73.69%</b> (+13.3 pp over BGE-only)</span>' : '',
    ].filter(Boolean).join('');
    $('#br-edge-stats').innerHTML = stats || '<span>Toggle at least one edge channel above to inspect how it connects the chain.</span>';
  }
  document.querySelectorAll('[data-ech]').forEach(btn => {
    btn.onclick = () => {
      const k = btn.dataset.ech;
      echState[k] = !echState[k];
      btn.setAttribute('aria-pressed', echState[k]);
      renderBridgeEdgeInspector();
    };
  });

  // 3. Cross-Dataset Results Dashboard (multi-seed dev means)
  const BR_CROSS = {
    musique: {
      label: 'MuSiQue-Ans (2,417 dev · 5 seeds)',
      ref: { cos: { ag5: 39.47, agG: 17.13 }, ce: { ag5: 66.20, agG: 37.40 }, qb: { ag5: 52.80, agG: 28.32 } },
      rows: [
        { lbl: 'Cosine baseline', ag5: 39.47, agG: 17.13, c: 'var(--m-cos)', grp: 'base' },
        { lbl: 'Project GNN (k=3, 198k)', ag5: 36.50, agG: 11.30, c: 'var(--ink3)', grp: 'old' },
        { lbl: 'qblind_full (NO question!)', ag5: 52.80, rng5: [52.17, 53.45], agG: 28.32, c: 'var(--noise)', grp: 'ctrl' },
        { lbl: 'LinearBridge (19p, no CE)', ag5: 55.94, rng5: [55.77, 56.06], agG: 31.72, c: 'var(--ink3)', grp: 'ctrl' },
        { lbl: 'BridgeGNN bge_only (no CE)', ag5: 60.41, rng5: [59.62, 60.82], agG: 33.84, c: 'var(--m-gnn)', grp: 's1' },
        { lbl: 'BridgeGNN full (no CE)', ag5: 73.69, rng5: [72.98, 74.31], agG: 49.83, c: 'var(--m-gnn)', grp: 's1' },
        { lbl: 'BridgeGNN full+qlex (no CE)', ag5: 76.74, rng5: [75.92, 77.37], agG: 53.21, c: 'var(--m-gnn)', grp: 's1' },
        { lbl: 'Cross-Encoder (fine-tuned)', ag5: 66.20, agG: 37.40, c: 'var(--m-ce)', grp: 'base' },
        { lbl: 'Project Hybrid (k=3, leaked)', ag5: 47.70, agG: 25.70, c: 'var(--ink3)', grp: 'old' },
        { lbl: 'Hybrid Linear (19p, honest)', ag5: 71.76, rng5: [71.49, 72.20], agG: 45.11, c: 'var(--ink3)', grp: 'ctrl' },
        { lbl: 'Hybrid bge_only (honest)', ag5: 71.88, rng5: [71.58, 72.65], agG: 43.38, c: 'var(--m-hyb)', grp: 's2' },
        { lbl: 'Hybrid full L3 (honest)', ag5: 76.44, rng5: [75.71, 77.24], agG: 49.83, c: 'var(--m-hyb)', grp: 's2' },
        { lbl: 'Hybrid full+qcos (honest)', ag5: 77.35, rng5: [76.54, 78.24], agG: 50.20, c: 'var(--m-hyb)', grp: 's2' },
        { lbl: 'Hybrid full+qall nonneg', ag5: 77.29, rng5: [76.29, 78.69], agG: 51.58, c: 'var(--m-hyb)', grp: 's2' },
      ],
    },
    hotpotqa: {
      label: 'HotpotQA (7,384 dev · 3 seeds)',
      ref: { cos: { ag5: 85.36, agG: 55.99 }, ce: { ag5: 98.55, agG: 87.43 }, qb: { ag5: 91.33, agG: 66.28 } },
      rows: [
        { lbl: 'Cosine baseline', ag5: 85.36, agG: 55.99, c: 'var(--m-cos)', grp: 'base' },
        { lbl: 'Project GNN (k=3, 198k)', ag5: 74.50, agG: 23.90, c: 'var(--ink3)', grp: 'old' },
        { lbl: 'qblind_full (NO question!)', ag5: 91.33, rng5: [91.22, 91.52], agG: 66.28, c: 'var(--noise)', grp: 'ctrl' },
        { lbl: 'BridgeGNN bge_only (no CE)', ag5: 95.12, rng5: [95.04, 95.27], agG: 71.86, c: 'var(--m-gnn)', grp: 's1' },
        { lbl: 'BridgeGNN full (no CE)', ag5: 98.41, rng5: [98.35, 98.46], agG: 86.80, c: 'var(--m-gnn)', grp: 's1' },
        { lbl: 'BridgeGNN full+qlex (no CE)', ag5: 98.92, rng5: [98.89, 98.93], agG: 90.40, c: 'var(--m-gnn)', grp: 's1' },
        { lbl: 'Cross-Encoder (fine-tuned)', ag5: 98.55, agG: 87.43, c: 'var(--m-ce)', grp: 'base' },
        { lbl: 'Project Hybrid (k=3, leaked)', ag5: 90.60, agG: 36.00, c: 'var(--ink3)', grp: 'old' },
        { lbl: 'Hybrid Linear (19p, honest)', ag5: 99.06, rng5: [99.05, 99.07], agG: 89.86, c: 'var(--ink3)', grp: 'ctrl' },
        { lbl: 'Hybrid bge_only (honest)', ag5: 98.93, rng5: [98.89, 98.96], agG: 89.39, c: 'var(--m-hyb)', grp: 's2' },
        { lbl: 'Hybrid full (honest)', ag5: 99.18, rng5: [99.11, 99.24], agG: 92.07, c: 'var(--m-hyb)', grp: 's2' },
        { lbl: 'Hybrid full+qall (honest)', ag5: 99.37, rng5: [99.34, 99.39], agG: 93.12, c: 'var(--m-hyb)', grp: 's2' },
      ],
    },
    '2wiki': {
      label: '2WikiMultiHopQA (12,576 dev · 3 seeds)',
      ref: { cos: { ag5: 69.93, agG: 43.26 }, ce: { ag5: 99.55, agG: 95.82 }, qb: { ag5: 90.68, agG: 70.27 } },
      rows: [
        { lbl: 'Cosine baseline', ag5: 69.93, agG: 43.26, c: 'var(--m-cos)', grp: 'base' },
        { lbl: 'Project GNN (k=3, 198k)', ag5: 82.30, agG: 44.30, c: 'var(--ink3)', grp: 'old' },
        { lbl: 'qblind_full (NO question!)', ag5: 90.68, rng5: [90.40, 90.96], agG: 70.27, c: 'var(--noise)', grp: 'ctrl' },
        { lbl: 'BridgeGNN bge_only (no CE)', ag5: 97.28, rng5: [97.15, 97.42], agG: 83.93, c: 'var(--m-gnn)', grp: 's1' },
        { lbl: 'BridgeGNN full (no CE)', ag5: 99.64, rng5: [99.59, 99.68], agG: 95.74, c: 'var(--m-gnn)', grp: 's1' },
        { lbl: 'BridgeGNN full+qlex (no CE)', ag5: 99.88, rng5: [99.86, 99.90], agG: 97.91, c: 'var(--m-gnn)', grp: 's1' },
        { lbl: 'Cross-Encoder (fine-tuned)', ag5: 99.55, agG: 95.82, c: 'var(--m-ce)', grp: 'base' },
        { lbl: 'Project Hybrid (k=3, leaked)', ag5: 97.60, agG: 90.30, c: 'var(--ink3)', grp: 'old' },
        { lbl: 'Hybrid Linear (19p, honest)', ag5: 99.91, rng5: [99.89, 99.93], agG: 98.65, c: 'var(--ink3)', grp: 'ctrl' },
        { lbl: 'Hybrid bge_only (honest)', ag5: 99.75, rng5: [99.73, 99.75], agG: 96.64, c: 'var(--m-hyb)', grp: 's2' },
        { lbl: 'Hybrid full (honest)', ag5: 99.91, rng5: [99.87, 99.94], agG: 98.88, c: 'var(--m-hyb)', grp: 's2' },
        { lbl: 'Hybrid full+qall (honest)', ag5: 99.92, rng5: [99.88, 99.95], agG: 98.98, c: 'var(--m-hyb)', grp: 's2' },
      ],
    },
  };
  let brDs = 'musique', brMetric = 'ag5';
  function renderBridgeCross() {
    const Dset = BR_CROSS[brDs], rows = Dset.rows;
    const W = 720, x0 = 205, rw = 445, rh = 24, y0 = 26;
    const Hh = y0 + rows.length * rh + 24;
    const lo = (brDs === 'hotpotqa' && brMetric === 'ag5') ? 70 : (brDs === '2wiki' && brMetric === 'ag5') ? 65 : 0;
    const hi = brDs === 'musique' ? (brMetric === 'ag5' ? 85 : 60) : 100;
    const X = v => x0 + rw * Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
    let s = `<svg viewBox="0 0 ${W} ${Hh}" role="img" aria-label="Cross-dataset BridgeGNN comparison">`;
    const step = (hi - lo) <= 35 ? 5 : 10;
    for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
      const xx = X(v);
      s += `<line x1="${xx.toFixed(1)}" x2="${xx.toFixed(1)}" y1="${y0 - 4}" y2="${Hh - 18}" class="grid"/><text x="${xx.toFixed(1)}" y="${Hh - 5}" text-anchor="middle" class="t-mono t-small">${v}%</text>`;
    }
    // Reference lines
    const refs = [
      { v: Dset.ref.cos[brMetric], c: 'var(--m-cos)', lbl: 'Cos' },
      { v: Dset.ref.qb[brMetric], c: 'var(--noise)', lbl: 'qblind' },
      { v: Dset.ref.ce[brMetric], c: 'var(--m-ce)', lbl: 'CE' },
    ];
    for (const rf of refs) {
      const xx = X(rf.v);
      s += `<line x1="${xx.toFixed(1)}" x2="${xx.toFixed(1)}" y1="${y0 - 6}" y2="${Hh - 18}" stroke="${rf.c}" stroke-width="1.3" stroke-dasharray="4 3" opacity="0.75"/>`;
      s += `<text x="${xx.toFixed(1)}" y="14" text-anchor="middle" class="t-mono t-small" style="fill:${rf.c}">${rf.lbl}</text>`;
    }
    rows.forEach((r, i) => {
      const y = y0 + i * rh;
      const val = r[brMetric];
      const w = Math.max(2, X(val) - x0);
      const rngTxt = (brMetric === 'ag5' && r.rng5) ? `<br>seed range: [${r.rng5[0].toFixed(2)}%, ${r.rng5[1].toFixed(2)}%]` : '';
      const tip = `<b>${esc(r.lbl)}</b><br>${brMetric === 'ag5' ? 'all_gold@5' : 'all_gold@G'}: <b>${val.toFixed(2)}%</b>${rngTxt}`;
      const op = r.grp === 'old' ? 0.45 : r.grp === 'ctrl' ? 0.72 : 0.92;
      s += `<g data-tip="${esc(tip)}">
        <text x="${x0 - 8}" y="${y + 15}" text-anchor="end" class="${r.grp === 's1' || r.grp === 's2' ? 't-strong' : ''}" style="font-size:11.5px">${esc(r.lbl)}</text>
        <rect x="${x0}" y="${y + 4}" width="${w.toFixed(1)}" height="15" rx="2.5" fill="${r.c}" opacity="${op}"/>`;
      if (brMetric === 'ag5' && r.rng5) {
        const xLo = X(r.rng5[0]), xHi = X(r.rng5[1]);
        s += `<line x1="${xLo.toFixed(1)}" x2="${xHi.toFixed(1)}" y1="${y + 11.5}" y2="${y + 11.5}" stroke="var(--ink)" stroke-width="1.8"/>`;
      }
      s += `<text x="${(x0 + w + 6).toFixed(1)}" y="${y + 15}" class="t-mono t-small" style="fill:var(--ink)">${val.toFixed(2)}%</text></g>`;
    });
    $('#br-cross-chart').innerHTML = s + '</svg>';
    const ceVal = Dset.ref.ce[brMetric], cosVal = Dset.ref.cos[brMetric];
    const bestHyb = rows[rows.length - 1][brMetric];
    const bgeHyb = rows.find(r => r.lbl.includes('Hybrid bge_only'))[brMetric];
    const bgeS1 = rows.find(r => r.lbl.includes('BridgeGNN bge_only'))[brMetric];
    $('#br-cross-strip').innerHTML = `
      <span><b>${Dset.label}</b></span>
      <span>bge_only Standalone vs Cosine: <b>${(bgeS1 - cosVal >= 0 ? '+' : '') + (bgeS1 - cosVal).toFixed(2)} pp</b></span>
      <span>bge_only Hybrid vs CE: <b>${(bgeHyb - ceVal >= 0 ? '+' : '') + (bgeHyb - ceVal).toFixed(2)} pp</b></span>
      <span>Best Honest Hybrid vs CE: <b style="color:var(--m-gnn)">${(bestHyb - ceVal >= 0 ? '+' : '') + (bestHyb - ceVal).toFixed(2)} pp</b></span>`;
  }
  document.querySelectorAll('[data-br-ds]').forEach(btn => {
    btn.onclick = () => { brDs = btn.dataset.brDs; document.querySelectorAll('[data-br-ds]').forEach(b => b.setAttribute('aria-pressed', b === btn)); renderBridgeCross(); };
  });
  document.querySelectorAll('[data-br-metric]').forEach(btn => {
    btn.onclick = () => { brMetric = btn.dataset.brMetric; document.querySelectorAll('[data-br-metric]').forEach(b => b.setAttribute('aria-pressed', b === btn)); renderBridgeCross(); };
  });

  // 4. qblind Topology vs Question-Anchored Decomposition
  let qbMetric = 'ag5';
  const QB_ROWS = [
    { lbl: 'MuSiQue · bge_only', sub: 'pure embeddings (minimal shortcut)', ag5: [26.20, 60.41, 71.88], agG: [8.32, 33.84, 43.38] },
    { lbl: 'MuSiQue · full bridges', sub: 'BGE + title + TF-IDF + entities', ag5: [52.80, 73.69, 77.35], agG: [28.32, 49.83, 51.58] },
    { lbl: 'HotpotQA · full bridges', sub: '10 passages / question', ag5: [91.33, 98.41, 99.37], agG: [66.28, 86.80, 93.12] },
    { lbl: '2Wiki · full bridges', sub: '10 passages / question', ag5: [90.68, 99.64, 99.92], agG: [70.27, 95.74, 98.98] },
  ];
  function renderBridgeQblind() {
    const W = 720, x0 = 185, rw = 470, rh = 44, y0 = 18, Hh = y0 + QB_ROWS.length * rh + 24;
    const X = v => x0 + rw * v / 100;
    let s = `<svg viewBox="0 0 ${W} ${Hh}" role="img" aria-label="Decomposition of score into qblind topology, question cosine gain, and Cross-Encoder gain">`;
    for (let v = 0; v <= 100; v += 20) {
      const xx = X(v);
      s += `<line x1="${xx}" x2="${xx}" y1="${y0 - 4}" y2="${Hh - 18}" class="grid"/><text x="${xx}" y="${Hh - 5}" text-anchor="middle" class="t-mono t-small">${v}%</text>`;
    }
    QB_ROWS.forEach((r, i) => {
      const y = y0 + i * rh;
      const [qb, st, hy] = r[qbMetric];
      const w1 = X(qb) - x0, w2 = Math.max(0, X(st) - X(qb)), w3 = Math.max(0, X(hy) - X(st));
      const tip = `<b>${r.lbl}</b> (${qbMetric === 'ag5' ? 'all_gold@5' : 'all_gold@G'})<br>qblind topology: <b>${qb.toFixed(1)}%</b><br>+ question cosine: <b>+${(st - qb).toFixed(1)} pp</b> → ${st.toFixed(1)}%<br>+ Cross-Encoder: <b>+${(hy - st).toFixed(1)} pp</b> → ${hy.toFixed(1)}%`;
      s += `<g data-tip="${esc(tip)}">
        <text x="${x0 - 8}" y="${y + 15}" text-anchor="end" class="t-strong" style="font-size:11.5px">${r.lbl}</text>
        <text x="${x0 - 8}" y="${y + 29}" text-anchor="end" class="t-small">${r.sub}</text>
        <rect x="${x0}" y="${y + 6}" width="${w1.toFixed(1)}" height="22" rx="2" fill="var(--noise)" opacity="0.72"/>
        <rect x="${(x0 + w1).toFixed(1)}" y="${y + 6}" width="${w2.toFixed(1)}" height="22" fill="var(--m-gnn)" opacity="0.9"/>
        <rect x="${(x0 + w1 + w2).toFixed(1)}" y="${y + 6}" width="${w3.toFixed(1)}" height="22" rx="2" fill="var(--m-hyb)" opacity="0.9"/>`;
      if (w1 > 34) s += `<text x="${(x0 + w1 / 2).toFixed(1)}" y="${y + 21}" text-anchor="middle" class="t-mono t-small" style="fill:#fff">${qb.toFixed(0)}%</text>`;
      if (w2 > 36) s += `<text x="${(x0 + w1 + w2 / 2).toFixed(1)}" y="${y + 21}" text-anchor="middle" class="t-mono t-small" style="fill:#fff">+${(st - qb).toFixed(0)}</text>`;
      s += `<text x="${(x0 + w1 + w2 + w3 + 6).toFixed(1)}" y="${y + 21}" class="t-mono t-small" style="fill:var(--ink)">${hy.toFixed(1)}%</text></g>`;
    });
    $('#br-qblind-svg').innerHTML = s + '</svg>';
    $('#br-qblind-note').innerHTML = qbMetric === 'ag5'
      ? '<strong>Takeaway (@5):</strong> On <code>bge_only</code> (top row), question-blind topology is weak (<strong>26.2%</strong>), and adding question info lifts accuracy by <strong>+34.2 pp</strong> (Standalone) to <strong>+45.7 pp</strong> (Hybrid). On <code>full</code> text bridges, benchmark topology accounts for 52.8% on MuSiQue and ~91% on HotpotQA/2Wiki — still leaving <strong>+24.6 pp</strong> on MuSiQue and halving CE error rates on HotpotQA/2Wiki.'
      : '<strong>Takeaway (@G — exact top-G precision):</strong> Switching to strict <code>all_gold@G</code> exposes how much work the question is really doing! Even on HotpotQA and 2Wiki, <code>qblind_full</code> drops to <strong>66.3% / 70.3%</strong>, while adding question cosine + CE adds <strong>+26.8 pp / +28.7 pp</strong> on top (reaching 93.1% / 99.0%).';
  }
  document.querySelectorAll('[data-qb-metric]').forEach(btn => {
    btn.onclick = () => { qbMetric = btn.dataset.qbMetric; document.querySelectorAll('[data-qb-metric]').forEach(b => b.setAttribute('aria-pressed', b === btn)); renderBridgeQblind(); };
  });

  // 5. Interactive MuSiQue Ablation Explorer (all 5 design axes)
  const ABL_DATA = {
    edges: {
      note: '<strong>Every single edge channel adds cleanly (no CE):</strong> Pure rotation-invariant BGE cosines alone jump Cosine (39.5%) → <strong>60.4%</strong> (+20.9 pp). Adding directed title mentions adds +4.3 pp, TF-IDF adds +7.2 pp, combining all four bridge channels hits <strong>73.7%</strong> (+13.3 pp over BGE-only), and adding node-level question lexical match reaches <strong>76.7%</strong>.',
      rows: [
        { name: 'Cosine baseline', ag5: 39.47, rng: '—', agG: 17.13, all: 48.6, none: 38.8, h4: 6.4, params: '0', c: 'var(--m-cos)' },
        { name: 's1_qblind_bge (no Q)', ag5: 26.20, rng: '[25.3, 27.0]', agG: 8.32, all: 37.3, none: 14.2, h4: 9.6, params: '19,847', c: 'var(--noise)' },
        { name: 's1_qblind_full (no Q)', ag5: 52.80, rng: '[52.2, 53.5]', agG: 28.32, all: 68.5, none: 35.1, h4: 32.9, params: '20,231', c: 'var(--noise)' },
        { name: 's1_linear_bridge (19p)', ag5: 55.94, rng: '[55.8, 56.1]', agG: 31.72, all: 70.7, none: 44.8, h4: 16.9, params: '19', c: 'var(--ink3)' },
        { name: 's1_edge_bge_only', ag5: 60.41, rng: '[59.6, 60.8]', agG: 33.84, all: 76.9, none: 44.4, h4: 22.5, params: '19,943', c: 'var(--m-gnn)' },
        { name: 's1_edge_bge_title', ag5: 64.68, rng: '[63.8, 65.0]', agG: 39.86, all: 80.5, none: 50.0, h4: 28.2, params: '20,135', c: 'var(--m-gnn)' },
        { name: 's1_edge_bge_tfidf', ag5: 67.64, rng: '[67.2, 68.3]', agG: 41.85, all: 81.9, none: 55.1, h4: 29.8, params: '20,039', c: 'var(--m-gnn)' },
        { name: 's1_edge_full', ag5: 73.69, rng: '[73.0, 74.3]', agG: 49.83, all: 87.1, none: 63.3, h4: 39.6, params: '20,327', c: 'var(--m-gnn)' },
        { name: 's1_edge_full_qlex', ag5: 76.74, rng: '[75.9, 77.4]', agG: 53.21, all: 89.3, none: 67.1, h4: 40.3, params: '20,423', c: 'var(--gold)' },
      ],
    },
    sparsity: {
      note: '<strong>Dropping the hard <code>k=3</code> mask for a dense 20×20 graph is worth +9.1 pp:</strong> Using the exact same <code>BridgeGNN</code> architecture and full edge features, masking to BGE <code>k=3</code> caps accuracy at 64.6% (and leaves <code>none_linked</code> at 44.3%). Letting all 380 directed pairs speak lifts accuracy to <strong>73.7%</strong> and pushes <code>none_linked</code> to <strong>63.3%</strong> (+19.0 pp!).',
      rows: [
        { name: 's1_sparse_k1_title (sparse)', ag5: 61.77, rng: '[61.3, 62.4]', agG: 37.89, all: 77.8, none: 47.5, h4: 25.1, params: '20,327', c: 'var(--ink3)' },
        { name: 's1_sparse_k3 (BGE k=3 mask)', ag5: 64.60, rng: '[64.4, 64.9]', agG: 39.85, all: 82.8, none: 44.3, h4: 28.7, params: '20,327', c: 'var(--m-cos)' },
        { name: 's1_edge_full (Dense 20×20)', ag5: 73.69, rng: '[73.0, 74.3]', agG: 49.83, all: 87.1, none: 63.3, h4: 39.6, params: '20,327', c: 'var(--m-gnn)' },
      ],
    },
    depth: {
      note: '<strong>Multi-hop depth genuinely unlocks 3- and 4-hop questions:</strong> A 1-hop linear bridge gets only <strong>16.9%</strong> on 4-hop questions. Adding propagation steps climbs steadily: <code>L=1</code> (32.1%) → <code>L=2</code> (36.3%) → <code>L=3</code> (39.6%) → <code>L=4</code> (<strong>41.3%</strong>, +9.2 pp over <code>L=1</code> and +24.4 pp over 1-hop linear!).',
      mode: 'hops',
      rows: [
        { name: 'Cosine baseline', ag5: 39.47, rng: '—', agG: 17.13, all: 48.6, none: 38.8, h2: 56.2, h3: 29.6, h4: 6.4, params: '0', c: 'var(--m-cos)' },
        { name: 'LinearBridge (1-hop)', ag5: 55.94, rng: '[55.8, 56.1]', agG: 31.72, all: 70.7, none: 44.8, h2: 74.4, h3: 46.4, h4: 16.9, params: '19', c: 'var(--ink3)' },
        { name: 'BridgeGNN L=1', ag5: 68.13, rng: '[67.5, 68.7]', agG: 42.37, all: 82.7, none: 57.6, h2: 84.5, h3: 60.4, h4: 32.1, params: '6,949', c: 'var(--m-gnn)' },
        { name: 'BridgeGNN L=2', ag5: 72.45, rng: '[71.6, 73.6]', agG: 47.93, all: 86.4, none: 62.0, h2: 86.7, h3: 68.2, h4: 36.3, params: '13,638', c: 'var(--m-gnn)' },
        { name: 'BridgeGNN L=3', ag5: 73.69, rng: '[73.0, 74.3]', agG: 49.83, all: 87.1, none: 63.3, h2: 87.3, h3: 69.5, h4: 39.6, params: '20,327', c: 'var(--m-gnn)' },
        { name: 'BridgeGNN L=4', ag5: 74.06, rng: '[73.6, 74.6]', agG: 50.14, all: 87.0, none: 62.9, h2: 87.0, h3: 70.1, h4: 41.3, params: '27,016', c: 'var(--gold)' },
      ],
    },
    agg: {
      note: '<strong>Surprise flip between Standalone and small-data Hybrid:</strong> Once raw 768-d vectors are removed and source-gating + skip connections are added, smooth aggregators (<code>attn = 75.63%</code>, <code>lse = 75.62%</code>) beat hard <code>max</code> (<code>73.69%</code>) by +1.9 pp on 18k Standalone training! But on small-data (~960 Q) Honest Hybrid with noisy <code>bge_only</code> edges, <code>max</code> (<strong>71.88%</strong>) still beats <code>attn</code> (70.63%) by +1.25 pp.',
      rows: [
        { name: 'S1 bge_only · max', ag5: 60.41, rng: '[59.6, 60.8]', agG: 33.84, all: 76.9, none: 44.4, h4: 22.5, params: '19,943', c: 'var(--m-cos)' },
        { name: 'S1 bge_only · attn', ag5: 60.82, rng: '[60.5, 61.7]', agG: 34.58, all: 77.5, none: 44.9, h4: 24.3, params: '23,507', c: 'var(--m-cos)' },
        { name: 'S1 bge_only · mean', ag5: 60.38, rng: '[59.8, 60.8]', agG: 34.57, all: 77.6, none: 43.5, h4: 23.6, params: '19,943', c: 'var(--m-cos)' },
        { name: 'S1 full · max', ag5: 73.69, rng: '[73.0, 74.3]', agG: 49.83, all: 87.1, none: 63.3, h4: 39.6, params: '20,327', c: 'var(--m-gnn)' },
        { name: 'S1 full · nonneg max', ag5: 73.89, rng: '[73.3, 75.0]', agG: 49.38, all: 87.3, none: 63.1, h4: 38.7, params: '20,327', c: 'var(--m-gnn)' },
        { name: 'S1 full · mean (gated)', ag5: 74.67, rng: '[73.8, 75.4]', agG: 49.50, all: 87.6, none: 64.0, h4: 40.8, params: '20,327', c: 'var(--m-gnn)' },
        { name: 'S1 full · lse (smooth max)', ag5: 75.62, rng: '[74.6, 76.3]', agG: 51.22, all: 88.6, none: 64.0, h4: 43.1, params: '20,330', c: 'var(--gold)' },
        { name: 'S1 full · attn (dense)', ag5: 75.63, rng: '[74.7, 76.3]', agG: 51.01, all: 88.8, none: 64.9, h4: 42.4, params: '23,891', c: 'var(--gold)' },
        { name: 'S2 Hybrid bge · attn', ag5: 70.63, rng: '[69.7, 71.2]', agG: 42.41, all: 82.4, none: 58.7, h4: 37.1, params: '15,758', c: 'var(--m-hyb)' },
        { name: 'S2 Hybrid bge · max', ag5: 71.88, rng: '[71.6, 72.7]', agG: 43.38, all: 83.0, none: 61.3, h4: 38.4, params: '13,382', c: 'var(--m-hyb)' },
        { name: 'S2 Hybrid full · attn', ag5: 75.78, rng: '[75.1, 76.5]', agG: 48.51, all: 85.5, none: 66.2, h4: 45.5, params: '16,014', c: 'var(--m-hyb)' },
        { name: 'S2 Hybrid full · max', ag5: 76.17, rng: '[75.2, 77.3]', agG: 49.23, all: 86.3, none: 65.4, h4: 46.0, params: '13,638', c: 'var(--m-hyb)' },
      ],
    },
    loss: {
      note: '<strong>Honest val-half beats 19× more leaked training data:</strong> Fitting <code>s2_full_max_L2</code> on just <strong>~960 honest val-half questions</strong> gets <strong>76.17%</strong> (4-hop 46.0%), beating the exact same model trained on <strong>18,012 leaked train questions</strong> (75.29%, 4-hop 43.4%). Among losses, <code>ListNet</code> takes top spot on Honest Hybrid (<strong>76.76%</strong>, 4-hop 46.8%).',
      rows: [
        { name: 'S1 loss · BCE', ag5: 73.66, rng: '[72.8, 74.4]', agG: 50.17, all: 87.2, none: 62.3, h4: 41.5, params: '20,327', c: 'var(--m-gnn)' },
        { name: 'S1 loss · Pairwise-Top5', ag5: 73.69, rng: '[73.0, 74.3]', agG: 49.83, all: 87.1, none: 63.3, h4: 39.6, params: '20,327', c: 'var(--m-gnn)' },
        { name: 'S1 loss · ListNet', ag5: 73.86, rng: '[72.7, 75.3]', agG: 50.45, all: 87.1, none: 63.0, h4: 40.3, params: '20,327', c: 'var(--m-gnn)' },
        { name: 'S1 loss · Pairwise', ag5: 73.88, rng: '[73.4, 74.6]', agG: 49.50, all: 87.4, none: 63.1, h4: 38.0, params: '20,327', c: 'var(--m-gnn)' },
        { name: 'S2 Hybrid · LEAKED 18k train', ag5: 75.29, rng: '[74.4, 76.4]', agG: 48.96, all: 84.3, none: 70.5, h4: 43.4, params: '13,638', c: 'var(--noise)' },
        { name: 'S2 Hybrid · Honest BCE', ag5: 75.95, rng: '[75.0, 76.7]', agG: 49.30, all: 85.0, none: 67.9, h4: 44.8, params: '13,638', c: 'var(--m-hyb)' },
        { name: 'S2 Hybrid · Honest Pairwise-Top5', ag5: 76.17, rng: '[75.2, 77.3]', agG: 49.23, all: 86.3, none: 65.4, h4: 46.0, params: '13,638', c: 'var(--m-hyb)' },
        { name: 'S2 Hybrid · Honest ListNet', ag5: 76.76, rng: '[75.6, 77.7]', agG: 48.84, all: 85.9, none: 67.6, h4: 46.8, params: '13,638', c: 'var(--gold)' },
      ],
    },
  };
  let ablAxis = 'edges';
  function renderBridgeAblation() {
    const A = ABL_DATA[ablAxis], rows = A.rows;
    if (A.mode === 'hops') {
      // Grouped vertical bar chart by 2-hop / 3-hop / 4-hop!
      const W = 720, Hh = 250, x0 = 44, y0 = 20, ph = 165, gw = (W - x0 - 16) / rows.length;
      const bw = 20, gap = 3;
      const HOPS = [
        { k: 'h2', lbl: '2-hop', c: 'var(--m-cos)' },
        { k: 'h3', lbl: '3-hop', c: 'var(--m-gnn)' },
        { k: 'h4', lbl: '4-hop', c: 'var(--gold)' },
      ];
      let s = `<svg viewBox="0 0 ${W} ${Hh}" role="img" aria-label="MuSiQue all_gold@5 by hop count across propagation depths">`;
      for (let v = 0; v <= 100; v += 25) {
        const yy = y0 + ph - ph * v / 100;
        s += `<line x1="${x0}" x2="${W - 12}" y1="${yy}" y2="${yy}" class="${v ? 'grid' : 's-ink3'}"/><text x="${x0 - 6}" y="${yy + 4}" text-anchor="end" class="t-mono t-small">${v}%</text>`;
      }
      rows.forEach((r, ri) => {
        const gx = x0 + ri * gw + (gw - (HOPS.length * bw + (HOPS.length - 1) * gap)) / 2;
        HOPS.forEach((hp, hi) => {
          const val = r[hp.k], bh = Math.max(2, ph * val / 100), bx = gx + hi * (bw + gap), by = y0 + ph - bh;
          s += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${bw}" height="${bh.toFixed(1)}" rx="2" fill="${hp.c}" data-tip="<b>${esc(r.name)}</b><br>${hp.lbl}: <b>${val.toFixed(1)}%</b><br>Overall: ${r.ag5.toFixed(2)}%"/>`;
          s += `<text x="${(bx + bw / 2).toFixed(1)}" y="${(by - 4).toFixed(1)}" text-anchor="middle" class="t-mono t-small" style="font-size:9px">${val.toFixed(0)}</text>`;
        });
        s += `<text x="${(x0 + (ri + 0.5) * gw).toFixed(1)}" y="${y0 + ph + 16}" text-anchor="middle" class="t-strong" style="font-size:10.5px">${esc(r.name.replace('BridgeGNN ', ''))}</text>`;
        s += `<text x="${(x0 + (ri + 0.5) * gw).toFixed(1)}" y="${y0 + ph + 30}" text-anchor="middle" class="t-mono t-small">all ${r.ag5.toFixed(1)}%</text>`;
      });
      // Inline legend top-right
      HOPS.forEach((hp, i) => {
        const lx = W - 185 + i * 60;
        s += `<rect x="${lx}" y="4" width="10" height="10" rx="2" fill="${hp.c}"/><text x="${lx + 14}" y="13" class="t-small">${hp.lbl}</text>`;
      });
      $('#br-abl-svg').innerHTML = s + '</svg>';
    } else {
      const W = 720, x0 = 215, rw = 435, rh = 24, y0 = 14, Hh = y0 + rows.length * rh + 24;
      const X = v => x0 + rw * v / 85;
      let s = `<svg viewBox="0 0 ${W} ${Hh}" role="img" aria-label="MuSiQue ablation results">`;
      for (let v = 0; v <= 80; v += 20) {
        const xx = X(v);
        s += `<line x1="${xx.toFixed(1)}" x2="${xx.toFixed(1)}" y1="${y0 - 4}" y2="${Hh - 18}" class="grid"/><text x="${xx.toFixed(1)}" y="${Hh - 5}" text-anchor="middle" class="t-mono t-small">${v}%</text>`;
      }
      // CE reference line at 66.20%
      const xce = X(66.20);
      s += `<line x1="${xce.toFixed(1)}" x2="${xce.toFixed(1)}" y1="${y0 - 4}" y2="${Hh - 18}" stroke="var(--m-ce)" stroke-width="1.3" stroke-dasharray="4 3"/><text x="${xce.toFixed(1)}" y="10" text-anchor="middle" class="t-mono t-small" style="fill:var(--m-ce)">CE 66.2%</text>`;
      rows.forEach((r, i) => {
        const y = y0 + i * rh, w = Math.max(2, X(r.ag5) - x0);
        s += `<g data-tip="<b>${esc(r.name)}</b><br>all_gold@5: <b>${r.ag5.toFixed(2)}%</b> ${r.rng}<br>all_gold@G: ${r.agG.toFixed(2)}% · 4-hop: ${r.h4.toFixed(1)}%">
          <text x="${x0 - 8}" y="${y + 15}" text-anchor="end" style="font-size:11.5px">${esc(r.name)}</text>
          <rect x="${x0}" y="${y + 4}" width="${w.toFixed(1)}" height="15" rx="2.5" fill="${r.c}" opacity="0.9"/>
          <text x="${(x0 + w + 6).toFixed(1)}" y="${y + 15}" class="t-mono t-small" style="fill:var(--ink)">${r.ag5.toFixed(2)}%</text></g>`;
      });
      $('#br-abl-svg').innerHTML = s + '</svg>';
    }
    $('#br-abl-note').innerHTML = A.note;
    let th = '<thead><tr><th>Config</th><th class="num">Params</th><th class="num">Dev @5 (mean)</th><th class="num">Seed range</th><th class="num">@G</th><th class="num">All Lnk</th><th class="num">None Lnk</th><th class="num">4-hop</th></tr></thead><tbody>';
    for (const r of rows) {
      th += `<tr><td><strong>${esc(r.name)}</strong></td><td class="num">${r.params}</td><td class="num"><strong>${r.ag5.toFixed(2)}%</strong></td><td class="num">${r.rng}</td><td class="num">${r.agG.toFixed(2)}%</td><td class="num">${r.all.toFixed(1)}%</td><td class="num">${r.none.toFixed(1)}%</td><td class="num">${r.h4.toFixed(1)}%</td></tr>`;
    }
    $('#br-abl-table').innerHTML = th + '</tbody>';
  }
  document.querySelectorAll('[data-abl-axis]').forEach(btn => {
    btn.onclick = () => { ablAxis = btn.dataset.ablAxis; document.querySelectorAll('[data-abl-axis]').forEach(b => b.setAttribute('aria-pressed', b === btn)); renderBridgeAblation(); };
  });

  // 6. Stage 4 RQ3 Robustness Reversal (BridgeGNN vs. Luke's RQ3 Hybrid curve)
  const ST4_RATES = [0, 25, 50, 75, 100];
  const ST4_SERIES = {
    del: [
      { id: 'orig', grp: 'orig', lbl: 'Original Hybrid (k=3, collapses!)', c: 'var(--noise)', dash: '6 4', pts: [[0, 47.75], [10, 48.54], [20, 49.47], [30, 50.43], [40, 51.49], [50, 52.64], [100, 64.58]] },
      { id: 's1_bge', grp: 's1', lbl: 'S1 BridgeGNN bge_only', c: 'var(--m-cos)', dash: '4 3', pts: [[0, 60.41], [25, 54.12], [50, 48.27], [75, 42.72], [100, 38.55]] },
      { id: 's1_full', grp: 's1', lbl: 'S1 BridgeGNN full', c: 'var(--m-gnn)', pts: [[0, 73.69], [25, 65.75], [50, 56.54], [75, 47.25], [100, 39.47]] },
      { id: 's2_bge', grp: 's2', lbl: 'S2 Honest Hybrid bge_max', c: 'var(--gold)', dash: '4 3', pts: [[0, 71.88], [25, 69.23], [50, 66.59], [75, 63.88], [100, 66.00]] },
      { id: 's2_full', grp: 's2', lbl: 'S2 Honest Hybrid full_max', c: 'var(--m-hyb)', pts: [[0, 76.17], [25, 71.89], [50, 67.72], [75, 62.87], [100, 66.06]] },
      { id: 's2_qall', grp: 's2', lbl: 'S2 Honest Hybrid qall_nonneg', c: 'var(--ink)', dash: '2 3', pts: [[0, 77.29], [25, 72.96], [50, 66.89], [75, 60.45], [100, 58.97]] },
    ],
    cor: [
      { id: 'orig', grp: 'orig', lbl: 'Original Hybrid (edge insertion)', c: 'var(--noise)', dash: '6 4', pts: [[0, 47.75], [10, 46.84], [20, 45.92], [30, 45.28], [40, 44.54], [50, 43.82]] },
      { id: 's1_bge', grp: 's1', lbl: 'S1 BridgeGNN bge_only', c: 'var(--m-cos)', dash: '4 3', pts: [[0, 60.41], [25, 46.19], [50, 37.14], [75, 30.60], [100, 24.87]] },
      { id: 's1_full', grp: 's1', lbl: 'S1 BridgeGNN full', c: 'var(--m-gnn)', pts: [[0, 73.69], [25, 57.81], [50, 44.39], [75, 33.61], [100, 25.65]] },
      { id: 's2_bge', grp: 's2', lbl: 'S2 Honest Hybrid bge_max', c: 'var(--gold)', dash: '4 3', pts: [[0, 71.88], [25, 67.31], [50, 63.29], [75, 59.59], [100, 56.46]] },
      { id: 's2_full', grp: 's2', lbl: 'S2 Honest Hybrid full_max', c: 'var(--m-hyb)', pts: [[0, 76.17], [25, 69.43], [50, 63.42], [75, 57.05], [100, 51.15]] },
      { id: 's2_qall', grp: 's2', lbl: 'S2 Honest Hybrid qall_nonneg', c: 'var(--ink)', dash: '2 3', pts: [[0, 77.29], [25, 71.68], [50, 66.12], [75, 60.55], [100, 55.40]] },
    ],
  };
  let st4Mode = 'del';
  function renderBridgeStage4() {
    const show = { orig: $('#st4-orig').checked, s1: $('#st4-s1').checked, s2: $('#st4-s2').checked };
    const W = 720, Hh = 275, x0 = 48, y0 = 18, pw = 465, ph = 205;
    const lo = 20, hi = 82;
    const X = r => x0 + pw * r / 100, Y = v => y0 + ph - ph * (v - lo) / (hi - lo);
    let s = `<svg viewBox="0 0 ${W} ${Hh}" role="img" aria-label="MuSiQue Stage 4 RQ3 edge stress test">`;
    for (let v = 20; v <= 80; v += 10) {
      const yy = Y(v);
      s += `<line x1="${x0}" x2="${x0 + pw}" y1="${yy.toFixed(1)}" y2="${yy.toFixed(1)}" class="grid"/><text x="${x0 - 6}" y="${(yy + 4).toFixed(1)}" text-anchor="end" class="t-mono t-small">${v}%</text>`;
    }
    for (const r of ST4_RATES) {
      const xx = X(r);
      s += `<line x1="${xx.toFixed(1)}" x2="${xx.toFixed(1)}" y1="${y0}" y2="${y0 + ph}" class="grid" opacity="0.5"/><text x="${xx.toFixed(1)}" y="${y0 + ph + 16}" text-anchor="middle" class="t-mono t-small">${r}%</text>`;
    }
    s += `<text x="${x0 + pw / 2}" y="${y0 + ph + 34}" text-anchor="middle" class="t-small">${st4Mode === 'del' ? 'Share of graph edges deleted' : 'Share of edge feature vectors randomly scrambled (or edges inserted for Orig Hybrid)'}</text>`;
    // Reference lines: CE 66.20% and Cosine 39.47%
    for (const ref of [{ v: 66.20, lbl: 'CE 66.2%', c: 'var(--m-ce)' }, { v: 39.47, lbl: 'Cosine 39.5%', c: 'var(--m-cos)' }]) {
      const yy = Y(ref.v);
      s += `<line x1="${x0}" x2="${x0 + pw}" y1="${yy.toFixed(1)}" y2="${yy.toFixed(1)}" stroke="${ref.c}" stroke-width="1.2" stroke-dasharray="3 3" opacity="0.65"/>`;
      s += `<text x="${x0 + 4}" y="${(yy - 4).toFixed(1)}" class="t-mono t-small" style="fill:${ref.c}">${ref.lbl}</text>`;
    }
    const ends = [];
    for (const ser of ST4_SERIES[st4Mode]) {
      if (!show[ser.grp]) continue;
      const ptsStr = ser.pts.map(([r, v]) => `${X(r).toFixed(1)},${Y(v).toFixed(1)}`).join(' ');
      s += `<polyline fill="none" stroke="${ser.c}" stroke-width="2.3"${ser.dash ? ` stroke-dasharray="${ser.dash}"` : ''} points="${ptsStr}"/>`;
      for (const [r, v] of ser.pts) {
        s += `<circle cx="${X(r).toFixed(1)}" cy="${Y(v).toFixed(1)}" r="3.8" fill="${ser.c}" stroke="var(--surface)" stroke-width="1.6" data-tip="<b>${esc(ser.lbl)}</b><br>${r}% ${st4Mode === 'del' ? 'deleted' : 'corrupted'}: <b>${v.toFixed(2)}%</b>"/>`;
        s += `<circle cx="${X(r).toFixed(1)}" cy="${Y(v).toFixed(1)}" r="10" fill="transparent" data-tip="<b>${esc(ser.lbl)}</b><br>${r}% ${st4Mode === 'del' ? 'deleted' : 'corrupted'}: <b>${v.toFixed(2)}%</b>"/>`;
      }
      const last = ser.pts[ser.pts.length - 1];
      ends.push({ lbl: ser.lbl, c: ser.c, x: X(last[0]), y: Y(last[1]), v: last[1] });
    }
    ends.sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 14) ends[i].y = ends[i - 1].y + 14;
    for (const en of ends) {
      s += `<text x="${(x0 + pw + 10).toFixed(1)}" y="${(en.y + 4).toFixed(1)}" class="t-small" style="fill:${en.c};font-weight:600">${esc(en.lbl)}</text>`;
    }
    $('#br-st4-svg').innerHTML = s + '</svg>';
    $('#br-st4-cap').innerHTML = st4Mode === 'del'
      ? '<strong>Notice the exact mirror flip:</strong> Original Hybrid rises <em>upward</em> when edges are removed (<code>47.75% → 64.58%</code>) because its edges hurt it. Every <code>BridgeGNN</code> drops smoothly back to its exact baseline at 100% deletion (<code>39.47%</code> Cosine / <code>66.06%</code> CE), causally proving its edges carry real signal.'
      : '<strong>Scrambling edge vectors (false bridges):</strong> Even at <strong>25% random edge corruption</strong>, <code>BridgeGNN</code> Honest Hybrids (<code>69.4%–71.7%</code>) still comfortably beat Cross-Encoder alone (<code>66.2%</code>). At 50%–100% corruption, pure-CE-skip Hybrids degrade far more gracefully than Standalone models because the CE skip anchors them.';
  }
  document.querySelectorAll('[data-st4-mode]').forEach(btn => {
    btn.onclick = () => { st4Mode = btn.dataset.st4Mode; document.querySelectorAll('[data-st4-mode]').forEach(b => b.setAttribute('aria-pressed', b === btn)); renderBridgeStage4(); };
  });
  for (const id of ['st4-orig', 'st4-s1', 'st4-s2']) $('#' + id).onchange = renderBridgeStage4;

  /* ---------- theme toggle & print ---------- */
  (function initTheme() {
    const saved = (() => { try { return localStorage.getItem('rerank-theme'); } catch { return null; } })();
    if (saved === 'dark' || saved === 'light') document.documentElement.setAttribute('data-theme', saved);
    const themeBtn = $('#theme-btn');
    if (themeBtn) {
      themeBtn.onclick = () => {
        const root = document.documentElement;
        const dark = root.getAttribute('data-theme') === 'dark' ||
          (!root.getAttribute('data-theme') && window.matchMedia('(prefers-color-scheme: dark)').matches);
        const next = dark ? 'light' : 'dark';
        root.setAttribute('data-theme', next);
        try { localStorage.setItem('rerank-theme', next); } catch {}
      };
    }
    const printBtn = $('#print-btn');
    if (printBtn) printBtn.onclick = () => window.print();
  })();

  const VIEWS = ['story', 'cheatsheet', 'spec', 'problem', 'rerankers', 'graph', 'experiments', 'bridge', 'plan'];
  function route() {
    const raw = location.hash.slice(1);
    const slash = raw.indexOf('/');
    const viewPart = slash >= 0 ? raw.slice(0, slash) : raw;
    const anchorPart = slash >= 0 ? raw.slice(slash + 1) : '';
    const v = VIEWS.includes(viewPart) ? viewPart : 'story';
    VIEWS.forEach(n => { const el = $('#v-' + n); if (el) el.hidden = n !== v; });
    $('#example-bar').hidden = v === 'story' || v === 'cheatsheet' || v === 'spec' || v === 'plan' || v === 'bridge';
    document.querySelectorAll('.top nav a').forEach(a => {
      if (a.getAttribute('href') === '#' + v) a.setAttribute('aria-current', 'page');
      else a.removeAttribute('aria-current');
    });
    if (typeof window.renderMath === 'function') window.renderMath($('#v-' + v));
    if (anchorPart) {
      const target = document.getElementById(anchorPart);
      if (target) { target.scrollIntoView({ behavior: 'smooth', block: 'start' }); return; }
    }
    window.scrollTo(0, 0);
  }
  window.addEventListener('hashchange', route);
  renderExample(); renderMetrics(); renderConn(); renderRq2Causal(); renderNoiseChart(); renderPlan();
  renderMetricDemo(); renderBridgeEdgeInspector(); renderBridgeCross(); renderBridgeQblind(); renderBridgeAblation(); renderBridgeStage4();
  route();
})();
