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

  const VIEWS = ['problem', 'rerankers', 'graph', 'experiments', 'plan'];
  function route() {
    const h = location.hash.slice(1), v = VIEWS.includes(h) ? h : 'problem';
    VIEWS.forEach(n => { $('#v-' + n).hidden = n !== v; });
    $('#example-bar').hidden = v === 'plan';
    document.querySelectorAll('nav a').forEach(a => { if (a.getAttribute('href') === '#' + v) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current'); });
    window.scrollTo(0, 0);
  }
  window.addEventListener('hashchange', route);
  renderExample(); renderMetrics(); renderConn(); renderRq2Causal(); renderNoiseChart(); renderPlan(); route();
})();
