/* 建模助手 3D 查看器：3Dmol 渲染 + Qt QWebChannel 桥接。
   部分周期镜像显示思路参考 Vasper (MIT) 的 viewer.js。 */
'use strict';

(function () {
  const state = {
    viewer: null,
    model: null,
    payload: null,
    style: 'ballstick',
    showCell: true,
    showLabels: false,
    showFixed: true,
    showPeriodic: true,
    hasCell: false,
    pbc: true,
    measure: false,
    points: [],
    selection: [],
    fixed: [],
    mirrorCount: 0,
    realCount: 0,
    savedView: null,
    currentView: null,
    defaultQuat: null,
    projection: 'orthographic',
    viewPreset: null,
    atomCount: 0,
    name: '',
  };

  let bridge = null;

  const ELEMENT_COLORS = {
    H: '#FFFFFF', He: '#D9FFFF', Li: '#CC80FF', Be: '#C2FF00', B: '#FFB5B5',
    C: '#909090', N: '#3050F8', O: '#FF0D0D', F: '#90E050', Ne: '#B3E3F5',
    Na: '#AB5CF2', Mg: '#8AFF00', Al: '#BFA6A6', Si: '#F0C8A0', P: '#FF8000',
    S: '#FFFF30', Cl: '#1FF01F', Ar: '#80D1E3', K: '#8F40D4', Ca: '#3DFF00',
    Sc: '#E6E6E6', Ti: '#BFC2C7', V: '#A6A6AB', Cr: '#8A99C7', Mn: '#9C7AC7',
    Fe: '#E06633', Co: '#F090A0', Ni: '#50D050', Cu: '#C88033', Zn: '#7D80B0',
    Ga: '#C28F8F', Ge: '#668F8F', As: '#BD80E3', Se: '#FFA100', Br: '#A62929',
    Kr: '#5CB8D1', Rb: '#702EB0', Sr: '#00FF00', Y: '#94FFFF', Zr: '#94E0E0',
    Nb: '#73C2C9', Mo: '#54B5B5', Tc: '#3B9E9E', Ru: '#248F8F', Rh: '#0A7D8C',
    Pd: '#006985', Ag: '#C0C0C0', Cd: '#FFD98F', In: '#A67573', Sn: '#668080',
    Sb: '#9E63B5', Te: '#D47A00', I: '#940094', Xe: '#429EB0', Cs: '#57178F',
    Ba: '#00C900', La: '#70D4FF', Ce: '#FFFFC7', Pr: '#D9FFC7', Nd: '#C7FFC7',
    Pm: '#A3FFC7', Sm: '#8FFFC7', Eu: '#61FFC7', Gd: '#45FFC7', Tb: '#30FFC7',
    Dy: '#1FFFC7', Ho: '#00FF9C', Er: '#00E675', Tm: '#00D452', Yb: '#00BF38',
    Lu: '#00AB24', Hf: '#4DC2FF', Ta: '#4DA6FF', W: '#2194D6', Re: '#267DAB',
    Os: '#266696', Ir: '#175487', Pt: '#D0D0E0', Au: '#FFD123', Hg: '#B8B8D0',
    Tl: '#A6544D', Pb: '#575961', Bi: '#9E4FB5', Po: '#AB5C00', At: '#754F45',
    Rn: '#428296', Fr: '#420066', Ra: '#007D00', Ac: '#70ABFA', Th: '#00BAFF',
    Pa: '#00A1FF', U: '#008FFF', Np: '#0080FF', Pu: '#006BFF', Am: '#545CF2',
    Cm: '#785CE3', Bk: '#8A4FE3', Cf: '#A136D4', Es: '#B31FD4', Fm: '#B31FBA',
    Md: '#B30DA6', No: '#BD0D87', Lr: '#C70066', Rf: '#CC0059', Db: '#D1004F',
    Sg: '#D90045', Bh: '#E00038', Hs: '#E6002E', Mt: '#EB0026'
  };

  const BOUNDARY_TOL = 0.02;
  const PBC_SHELL_MARGIN = 0.55;
  const SELECT_COLOR = '#FFB020';
  const FIXED_COLOR = '#64D2FF';
  const VDW_RADII = {
    H: 1.2, He: 1.4, Li: 1.82, Be: 1.53, B: 1.92, C: 1.7, N: 1.55, O: 1.52,
    F: 1.47, Ne: 1.54, Na: 2.27, Mg: 1.73, Al: 1.84, Si: 2.1, P: 1.8, S: 1.8,
    Cl: 1.75, Ar: 1.88, K: 2.75, Ca: 2.31, Sc: 2.3, Ti: 2.15, V: 2.05, Cr: 2.05,
    Mn: 2.05, Fe: 2.0, Co: 2.0, Ni: 1.97, Cu: 1.96, Zn: 2.01, Ga: 1.87, Ge: 2.11,
    As: 1.85, Se: 1.9, Br: 1.85, Kr: 2.02, Rb: 3.03, Sr: 2.49, Y: 2.4, Zr: 2.3,
    Nb: 2.15, Mo: 2.1, Tc: 2.05, Ru: 2.05, Rh: 2.0, Pd: 2.05, Ag: 2.1, Cd: 2.2,
    In: 2.2, Sn: 2.25, Sb: 2.2, Te: 2.06, I: 1.98, Xe: 2.16, Cs: 3.43, Ba: 2.68,
    La: 2.5, Ce: 2.48, Hf: 2.25, Ta: 2.2, W: 2.1, Re: 2.05, Os: 2.0, Ir: 2.0,
    Pt: 2.05, Au: 2.1, Hg: 2.05, Tl: 1.96, Pb: 2.02, Bi: 2.07
  };
  const COVALENT_RADII = {
    H: 0.31, He: 0.28, Li: 1.28, Be: 0.96, B: 0.84, C: 0.76, N: 0.71, O: 0.66,
    F: 0.57, Ne: 0.58, Na: 1.66, Mg: 1.41, Al: 1.21, Si: 1.11, P: 1.07, S: 1.05,
    Cl: 1.02, Ar: 1.06, K: 2.03, Ca: 1.76, Sc: 1.70, Ti: 1.60, V: 1.53, Cr: 1.39,
    Mn: 1.39, Fe: 1.32, Co: 1.26, Ni: 1.24, Cu: 1.32, Zn: 1.22, Ga: 1.22, Ge: 1.20,
    As: 1.19, Se: 1.20, Br: 1.20, Kr: 1.16, Rb: 2.20, Sr: 1.95, Y: 1.90, Zr: 1.75,
    Nb: 1.64, Mo: 1.54, Tc: 1.47, Ru: 1.46, Rh: 1.42, Pd: 1.39, Ag: 1.45, Cd: 1.44,
    In: 1.42, Sn: 1.39, Sb: 1.39, Te: 1.38, I: 1.39, Xe: 1.40, Cs: 2.44, Ba: 2.15,
    La: 2.07, Ce: 2.04, Hf: 1.75, Ta: 1.70, W: 1.62, Re: 1.51, Os: 1.44, Ir: 1.41,
    Pt: 1.36, Au: 1.36, Hg: 1.32, Tl: 1.45, Pb: 1.46, Bi: 1.48
  };

  const $ = (id) => document.getElementById(id);
  const canvasColor = () => '#17191F';
  const cellColor = () => '#5F7699';
  const labelColor = () => '#DDE3EE';

  function notify(kind, payload) {
    try {
      if (!bridge) return;
      if (kind === 'ready') bridge.onReady();
      else if (kind === 'error') bridge.onError(String(payload));
      else if (kind === 'state') bridge.onState(JSON.stringify(payload));
      else if (kind === 'pick') bridge.onPick(JSON.stringify(payload));
    } catch (err) { /* 桥接未就绪时忽略 */ }
  }

  function reportError(err) {
    const message = (err && (err.stack || err.message)) || String(err);
    notify('error', message);
    console.error(message);
  }

  // ---------------------------------------------------------------- 成键
  function connectBonds(atoms) {
    const n = atoms.length;
    if (n > 900) return;
    for (const atom of atoms) { atom.bonds = []; atom.bondOrder = []; }
    for (let i = 0; i < n; i++) {
      const a = atoms[i];
      const ra = COVALENT_RADII[a.elem] || 0.77;
      for (let j = i + 1; j < n; j++) {
        const b = atoms[j];
        const rb = COVALENT_RADII[b.elem] || 0.77;
        const dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
        const d2 = dx * dx + dy * dy + dz * dz;
        const limit = (ra + rb) * 1.25;  // H2 等短键（0.74 Å）也能正确显示成键
        if (d2 > 0.1225 && d2 < limit * limit) {
          a.bonds.push(j); a.bondOrder.push(1);
          b.bonds.push(i); b.bondOrder.push(1);
        }
      }
    }
  }

  function ensureBonds() {
    if (!state.model) return;
    const atoms = (state.model.atoms && state.model.atoms.length)
      ? state.model.atoms : state.model.selectedAtoms({});
    const real = atoms.filter((atom) => !atom.mirror);
    if (!real.length) return;
    if (real.some((atom) => atom.bonds && atom.bonds.length)) return;
    connectBonds(atoms);
    state.model.molObj = null;
  }

  // ---------------------------------------------------------------- 周期镜像
  function crystalMatrix() {
    if (!state.model || !state.hasCell) return null;
    let cryst = null;
    try { cryst = state.model.getCrystData ? state.model.getCrystData() : null; } catch (err) { return null; }
    if (!cryst) return null;
    if (Array.isArray(cryst.matrix) && cryst.matrix.length === 3) return cryst.matrix;
    const { a, b, c, alpha, beta, gamma } = cryst;
    if (![a, b, c, alpha, beta, gamma].every((v) => typeof v === 'number' && isFinite(v))) return null;
    const rad = Math.PI / 180;
    const ca = Math.cos(alpha * rad), cb = Math.cos(beta * rad), cg = Math.cos(gamma * rad);
    const sg = Math.sin(gamma * rad);
    if (Math.abs(sg) < 1e-8) return null;
    const nn = (ca - cb * cg) / sg;
    const mm = Math.sqrt(Math.max(0, 1 - cb * cb - nn * nn));
    return [[a, b * cg, c * cb], [0, b * sg, c * nn], [0, 0, c * mm]];
  }

  function invert3(m) {
    const a = m[0][0], b = m[0][1], c = m[0][2];
    const d = m[1][0], e = m[1][1], f = m[1][2];
    const g = m[2][0], h = m[2][1], i = m[2][2];
    const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if (Math.abs(det) < 1e-10) return null;
    return [
      [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
      [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
      [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det]
    ];
  }

  function apply3(m, v) {
    return [
      m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
      m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
      m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]
    ];
  }

  function buildPeriodicDisplay() {
    // 参考 Materials Studio：晶胞内原子 + 边界附近镜像原子 + 补全跨边界键（上限 700 原子）
    state.mirrorCount = 0;
    if (!state.model || !state.model.atoms) { ensureBonds(); return; }
    state.realCount = state.model.atoms.length;
    if (!state.hasCell || !state.showPeriodic || !state.pbc) { ensureBonds(); return; }
    const matrix = crystalMatrix();
    const inv = matrix ? invert3(matrix) : null;
    if (!matrix || !inv) { ensureBonds(); return; }
    const atoms = state.model.atoms;
    if (!atoms || atoms.length < 1 || atoms.length > 260) { ensureBonds(); return; }
    const base = atoms.slice();
    const fracs = base.map((atom) => {
      const f = apply3(inv, [atom.x, atom.y, atom.z]);
      return f.map((value) => ((value % 1) + 1) % 1);
    });
    const keys = new Map();
    const atomKey = (elem, cart) => `${elem}:${cart[0].toFixed(2)},${cart[1].toFixed(2)},${cart[2].toFixed(2)}`;
    base.forEach((atom, index) => keys.set(atomKey(atom.elem, [atom.x, atom.y, atom.z]), index));

    const addImage = (frac, elem, origin) => {
      if (atoms.length >= 700) return -1;
      if (!frac.every((v) => v >= -PBC_SHELL_MARGIN && v <= 1 + PBC_SHELL_MARGIN)) return -1;
      const cart = apply3(matrix, frac);
      const key = atomKey(elem, cart);
      if (keys.has(key)) return keys.get(key);
      const index = atoms.length;
      atoms.push({
        elem, x: cart[0], y: cart[1], z: cart[2],
        serial: index, index, bonds: [], bondOrder: [],
        mirror: true, origin: origin === undefined ? -1 : origin, properties: {}
      });
      keys.set(key, index);
      state.mirrorCount += 1;
      return index;
    };

    for (let i = 0; i < base.length; i++) {
      const axes = [];
      for (let axis = 0; axis < 3; axis++) {
        const value = fracs[i][axis];
        if (value <= BOUNDARY_TOL) axes.push([axis, 1]);
        else if (value >= 1 - BOUNDARY_TOL) axes.push([axis, -1]);
      }
      const combinations = 1 << axes.length;
      for (let mask = 1; mask < combinations; mask++) {
        const frac = fracs[i].slice();
        for (let bit = 0; bit < axes.length; bit++) {
          if (mask & (1 << bit)) { const [axis, dir] = axes[bit]; frac[axis] += dir; }
        }
        addImage(frac, base[i].elem, i);
      }
    }
    for (let i = 0; i < base.length; i++) {
      const ai = base[i];
      const ra = COVALENT_RADII[ai.elem] || 0.77;
      for (let j = i + 1; j < base.length; j++) {
        const aj = base[j];
        const rb = COVALENT_RADII[aj.elem] || 0.77;
        const limit = (ra + rb) * 1.25;
        const dx = ai.x - aj.x, dy = ai.y - aj.y, dz = ai.z - aj.z;
        const direct = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (direct < limit) continue;
        let best = null;
        for (let nx = -1; nx <= 1; nx++) for (let ny = -1; ny <= 1; ny++) for (let nz = -1; nz <= 1; nz++) {
          if (!nx && !ny && !nz) continue;
          const delta = [fracs[j][0] + nx - fracs[i][0], fracs[j][1] + ny - fracs[i][1], fracs[j][2] + nz - fracs[i][2]];
          const cart = apply3(matrix, delta);
          const distance = Math.sqrt(cart[0] ** 2 + cart[1] ** 2 + cart[2] ** 2);
          if (distance > 0.35 && distance < limit && (!best || distance < best.distance)) best = { nx, ny, nz, distance };
        }
        if (!best) continue;
        const candidates = [
          { frac: [fracs[j][0] + best.nx, fracs[j][1] + best.ny, fracs[j][2] + best.nz], elem: aj.elem, origin: j },
          { frac: [fracs[i][0] - best.nx, fracs[i][1] - best.ny, fracs[i][2] - best.nz], elem: ai.elem, origin: i }
        ].filter((c) => c.frac.every((v) => v >= -PBC_SHELL_MARGIN && v <= 1 + PBC_SHELL_MARGIN));
        if (!candidates.length) continue;
        candidates.sort((a, b) => (b.frac[0] + b.frac[1] + b.frac[2]) - (a.frac[0] + a.frac[1] + a.frac[2]));
        addImage(candidates[0].frac, candidates[0].elem, candidates[0].origin);
      }
    }
    connectBonds(atoms);
    state.model.molObj = null;
  }

  // ---------------------------------------------------------------- 绘制
  function styleSpec() {
    if (state.style === 'sphere') return { sphere: { scale: 0.82, colorscheme: 'Jmol' } };
    if (state.style === 'stick') return { stick: { radius: 0.16, colorscheme: 'Jmol' } };
    if (state.style === 'line') return { line: { linewidth: 2.2, colorscheme: 'Jmol' } };
    return { stick: { radius: 0.13, colorscheme: 'Jmol' }, sphere: { scale: 0.27, colorscheme: 'Jmol' } };
  }

  // 六个标准视角（相机位于 +Z 朝原点；四元数 [x, y, z, w] 描述模型在相机空间中的旋转）
  const VIEW_QUATS = {
    front: [-Math.SQRT1_2, 0, 0, Math.SQRT1_2],          // 从 -b 方向看：a 向右，c 向上
    back: [0, Math.SQRT1_2, Math.SQRT1_2, 0],            // 从 +b 方向看：后视图
    top: [0, 0, 0, 1],                                     // 沿 -c 俯视：a 向右，b 向上
    bottom: [1, 0, 0, 0],                                  // 沿 +c 仰视
    left: [-0.5, 0.5, 0.5, 0.5],                           // 从 -a 方向看：b 向右，c 向上
    right: [-0.5, -0.5, -0.5, 0.5]                         // 从 +a 方向看：右视图
  };

  function applyProjection() {
    if (!state.viewer) return;
    if (typeof state.viewer.setProjection === 'function') {
      state.viewer.setProjection(state.projection === 'perspective' ? 'perspective' : 'orthographic');
    }
  }

  // 3Dmol 正交相机使用 tan(fov) 计算视野，而透视相机使用 tan(fov/2)：
  // 同样相机距离下正交视图会小约 2 倍，这里补偿缩放使两种投影视觉大小一致
  function orthoScaleFactor() {
    const fov = (state.viewer && state.viewer.fov) ? state.viewer.fov : 20;
    const rad = fov * Math.PI / 180;
    return Math.tan(rad) / Math.tan(rad / 2);
  }

  function fitWithQuat(q) {
    if (!state.viewer || !state.model) return false;
    const viewer = state.viewer;
    viewer.setView([0, 0, 0, 0, q[0], q[1], q[2], q[3]]);
    applyProjection();
    viewer.zoomTo();
    if (state.projection === 'orthographic') viewer.zoom(orthoScaleFactor());
    viewer.zoom(state.mirrorCount > 0 ? 0.88 : 0.96);
    viewer.render();
    const v = viewer.getView();
    state.currentView = Array.isArray(v) ? v.slice() : v;
    state.savedView = Array.isArray(v) ? v.slice() : v;
    return true;
  }

  function setViewPreset(name) {
    if (!state.viewer || !state.model) return false;
    const q = VIEW_QUATS[name];
    if (!q || !fitWithQuat(q)) return false;
    state.viewPreset = name;
    return true;
  }

  function drawMeasure() {
    if (!state.points.length) return;
    const viewer = state.viewer;
    state.points.forEach((point) => {
      viewer.addSphere({ center: { x: point.x, y: point.y, z: point.z }, radius: 0.22, color: '#FF9F0A', opacity: 0.95 });
    });
    if (state.points.length < 2) return;
    const a = state.points[0], b = state.points[1];
    const distance = Math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2);
    viewer.addLine({ start: { x: a.x, y: a.y, z: a.z }, end: { x: b.x, y: b.y, z: b.z }, color: '#FF9F0A', dashed: true, linewidth: 2.5 });
    viewer.addLabel(distance.toFixed(3) + ' Å', {
      position: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, z: (a.z + b.z) / 2 },
      fontSize: 12, fontColor: '#FF9F0A', backgroundColor: '#2A2113', backgroundOpacity: 0.95, borderThickness: 0, inFront: true
    });
    return distance;
  }

  function selectionRadius(atom) {
    const vdw = VDW_RADII[atom.elem] || (COVALENT_RADII[atom.elem] || 0.77) * 1.6;
    return vdw * 0.30 * 1.30;
  }

  function drawSelection() {
    if (!state.selection || !state.selection.length || !state.model) return;
    const atoms = state.model.atoms || [];
    const limit = Math.min(state.selection.length, 240);
    for (let k = 0; k < limit; k++) {
      const atom = atoms[state.selection[k]];
      if (!atom) continue;
      try {
        state.viewer.addSphere({ center: { x: atom.x, y: atom.y, z: atom.z }, radius: selectionRadius(atom), color: SELECT_COLOR, wireframe: true, opacity: 1.0 });
      } catch (err) { /* ignore */ }
    }
  }

  function drawFixed() {
    if (!state.showFixed || !state.fixed || !state.fixed.length || !state.model) return;
    const atoms = state.model.atoms || [];
    const fixedSet = new Set(state.fixed.map((value) => Number(value)));
    const realCount = Math.min(state.realCount || atoms.length, atoms.length);
    const limit = 600;
    let drawn = 0;
    for (let i = 0; i < atoms.length && drawn < limit; i++) {
      const atom = atoms[i];
      if (!atom) continue;
      // 镜像原子继承其原始原子的固定状态（origin 为原始原子在模型中的下标）
      const isFixed = atom.mirror ? fixedSet.has(Number(atom.origin)) : (i < realCount && fixedSet.has(i));
      if (!isFixed) continue;
      drawn += 1;
      try {
        state.viewer.addSphere({ center: { x: atom.x, y: atom.y, z: atom.z }, radius: selectionRadius(atom) * 1.06, color: FIXED_COLOR, wireframe: true, opacity: 0.75 });
      } catch (err) { /* ignore */ }
    }
  }

  function drawLabels() {
    if (!state.showLabels || !state.model) return;
    const atoms = (state.model.atoms || []).filter((atom) => !atom.mirror);
    const limit = Math.min(atoms.length, 350);
    for (let i = 0; i < limit; i++) {
      const atom = atoms[i];
      state.viewer.addLabel(atom.elem || 'X', {
        position: { x: atom.x, y: atom.y, z: atom.z }, fontSize: 10, fontColor: labelColor(),
        backgroundColor: '#20232B', backgroundOpacity: 0.78, borderThickness: 0, inFront: true
      });
    }
  }

  function updateBadge() {
    const badge = $('badge');
    const parts = [];
    if (state.selection && state.selection.length) parts.push(`已选 <b>${state.selection.length}</b> 个原子`);
    if (state.fixed && state.fixed.length) parts.push(`固定 <b>${state.fixed.length}</b>`);
    if (state.mirrorCount > 0) parts.push(`镜像 ${state.mirrorCount}`);
    if (!parts.length) { badge.classList.remove('show'); return; }
    badge.innerHTML = parts.join(' · ');
    badge.classList.add('show');
  }

  function render() {
    if (!state.viewer || !state.model) return;
    const viewer = state.viewer;
    viewer.removeAllShapes();
    viewer.removeAllLabels();
    viewer.setStyle({}, styleSpec());
    if (state.showCell && state.hasCell) {
      try {
        viewer.addUnitCell(state.model, {
          box: { color: cellColor(), linewidth: 1.4 },
          astyle: { hidden: true }, bstyle: { hidden: true }, cstyle: { hidden: true },
          alabel: '', blabel: '', clabel: ''
        });
      } catch (err) { /* 无完整晶胞 */ }
    }
    drawMeasure();
    drawLabels();
    drawSelection();
    drawFixed();
    updateBadge();
    viewer.render();
  }

  function buildLegend(elements) {
    const legend = $('legend'), rows = $('legendRows');
    rows.replaceChildren();
    const entries = Object.entries(elements || {}).filter(([, count]) => count > 0);
    entries.sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    if (!entries.length) { legend.classList.remove('show'); return; }
    legend.classList.add('show');
    $('legendTotal').textContent = String(entries.reduce((sum, item) => sum + item[1], 0));
    entries.slice(0, 16).forEach(([symbol, count]) => {
      const row = document.createElement('div');
      row.className = 'row';
      const dot = document.createElement('span');
      dot.className = 'dot';
      dot.style.background = ELEMENT_COLORS[symbol] || '#A0A9B8';
      const name = document.createElement('b');
      name.textContent = symbol;
      const value = document.createElement('em');
      value.textContent = String(count);
      row.append(dot, name, value);
      rows.appendChild(row);
    });
    $('legendFixed').style.display = (state.fixed && state.fixed.length) ? 'flex' : 'none';
  }

  function showEmpty(show) {
    $('empty').style.display = show ? 'flex' : 'none';
    $('hint').classList.toggle('hide', show);
    if (show) { $('legend').classList.remove('show'); $('pick').classList.remove('show'); $('badge').classList.remove('show'); }
  }

  function updatePick(atom, distance) {
    const card = $('pick');
    if (!atom) { card.classList.remove('show'); return; }
    const color = ELEMENT_COLORS[atom.elem] || '#A0A9B8';
    const index = atom.mirror ? '镜像' : (atom.serial !== undefined ? atom.serial + 1 : (atom.index !== undefined ? atom.index + 1 : '—'));
    const rows = [
      ['元素', atom.elem || 'X'], ['序号', String(index)],
      ['X', atom.x.toFixed(3) + ' Å'], ['Y', atom.y.toFixed(3) + ' Å'], ['Z', atom.z.toFixed(3) + ' Å']
    ];
    card.replaceChildren();
    const title = document.createElement('div');
    title.className = 'title';
    const dot = document.createElement('span');
    dot.className = 'dot';
    dot.style.background = color;
    const label = document.createElement('span');
    label.textContent = (atom.elem || 'X') + ' 原子' + (atom.mirror ? '（周期镜像）' : '');
    title.append(dot, label);
    card.appendChild(title);
    rows.forEach(([key, value]) => {
      const line = document.createElement('div');
      line.className = 'line';
      const k = document.createElement('span'); k.textContent = key;
      const v = document.createElement('b'); v.textContent = value;
      line.append(k, v); card.appendChild(line);
    });
    if (distance !== undefined) {
      const block = document.createElement('div');
      block.className = 'measure';
      block.textContent = distance.toFixed(3) + ' Å';
      const hint = document.createElement('small');
      hint.textContent = '再点击原子重新测量';
      block.appendChild(hint); card.appendChild(block);
    } else if (state.measure) {
      const block = document.createElement('div');
      block.className = 'measure';
      block.textContent = '已选第 1 个原子';
      const hint = document.createElement('small');
      hint.textContent = '再点击一个原子测量距离';
      block.appendChild(hint); card.appendChild(block);
    }
    card.classList.add('show');
  }

  function onClick(atom, viewer, event) {
    if (!atom) return;
    if (state.measure) {
      if (state.points.length >= 2) state.points = [];
      state.points.push({ x: atom.x, y: atom.y, z: atom.z, elem: atom.elem, mirror: !!atom.mirror });
      let distance;
      if (state.points.length === 2) {
        const [a, b] = state.points;
        distance = Math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2);
        notify('pick', { element: atom.elem, distance, measure: true });
      }
      render();
      updatePick(atom, distance);
      return;
    }
    updatePick(atom);
    const additive = !!(event && (event.shiftKey || event.ctrlKey || event.metaKey));
    if (atom.mirror) {
      notify('pick', { element: atom.elem, x: atom.x, y: atom.y, z: atom.z, index: atom.origin, mirror: true, additive });
      return;
    }
    const idx = atom.serial !== undefined ? atom.serial : atom.index;
    state.selection = [idx];
    render();
    notify('pick', { element: atom.elem, x: atom.x, y: atom.y, z: atom.z, index: idx, mirror: false, additive });
  }

  function createViewer() {
    try {
      state.viewer = $3Dmol.createViewer($('viewer'), { backgroundColor: canvasColor(), backgroundAlpha: 1, antialias: false });
      applyProjection();
      state.viewer.setHoverable({}, false);
      $('zoomIn').addEventListener('click', () => { state.viewer.zoom(1.18); state.viewer.render(); });
      $('zoomOut').addEventListener('click', () => { state.viewer.zoom(0.85); state.viewer.render(); });
      window.addEventListener('resize', () => {
        if (!state.viewer) return;
        state.viewer.resize(); state.viewer.render();
        if (state.savedView) state.savedView = state.viewer.getView();
      });
      document.addEventListener('contextmenu', (event) => event.preventDefault());
    } catch (err) { reportError(err); }
  }

  function applyPayload(payload, keepView) {
    if (!state.viewer) createViewer();
    const viewer = state.viewer;
    if (keepView && state.model) {
      try { state.currentView = viewer.getView(); } catch (err) { /* ignore */ }
    }
    viewer.removeAllModels(); viewer.removeAllShapes(); viewer.removeAllLabels();
    state.points = [];
    state.payload = payload;
    state.selection = [];
    state.style = payload.style || state.style || 'ballstick';
    state.hasCell = !!payload.hasCell;
    state.showCell = payload.showCell !== undefined ? !!payload.showCell : true;
    state.showLabels = payload.showLabels !== undefined ? !!payload.showLabels : false;
    state.showFixed = payload.showFixed !== undefined ? !!payload.showFixed : true;
    state.showPeriodic = payload.showPeriodic !== undefined ? !!payload.showPeriodic : true;
    state.pbc = payload.pbc !== undefined ? !!payload.pbc : true;
    state.fixed = payload.fixed || [];
    state.measure = false;
    state.atomCount = payload.atoms || 0;
    state.name = payload.name || '';
    try {
      state.model = viewer.addModel(payload.cif, 'cif');
    } catch (err) {
      viewer.removeAllModels();
      state.model = viewer.addModel(payload.xyz, 'xyz');
      state.hasCell = false;
    }
    if (!state.model) throw new Error('3Dmol 无法解析结构数据');
    state.realCount = (state.model.atoms || []).length;
    applyProjection();
    if (state.hasCell) buildPeriodicDisplay(); else ensureBonds();
    viewer.setClickable({}, true, onClick);
    $('pick').classList.remove('show');
    showEmpty(false);
    render();
    const restoreView = keepView ? (state.currentView || state.savedView) : null;
    if (!restoreView) {
      // 默认视角：正视图（从 -b 方向观察，a 向右、c 向上）
      state.defaultQuat = VIEW_QUATS.front.slice();
      fitWithQuat(state.defaultQuat);
      state.viewPreset = 'front';
    } else {
      viewer.setView(restoreView, 0);
      viewer.render();
      state.currentView = Array.isArray(restoreView) ? restoreView.slice() : restoreView;
    }
    buildLegend(payload.elements);
    $('hint').classList.remove('hide');
    notify('state', { hasCell: state.hasCell, atoms: state.atomCount, name: state.name, style: state.style, fixed: state.fixed.length, mirrors: state.mirrorCount });
    setTimeout(() => $('hint').classList.add('hide'), 4200);
  }

  const api = {
    load(payload, keepView) {
      try { applyPayload(payload, !!keepView); } catch (err) { reportError(err); }
    },
    setCell(show) { state.showCell = !!show && state.hasCell; render(); },
    setLabels(show) { state.showLabels = !!show; render(); },
    setFixed(show) { state.showFixed = !!show; render(); },
    setPeriodic(show) {
      if (!state.payload) return;
      const payload = Object.assign({}, state.payload);
      payload.showPeriodic = !!show;
      try { applyPayload(payload, true); } catch (err) { reportError(err); }
    },
    setStyle(style) { state.style = style || 'ballstick'; render(); },
    setView(name) {
      try { return setViewPreset(name); } catch (err) { reportError(err); return false; }
    },
    setProjection(mode) {
      const next = mode === 'perspective' ? 'perspective' : 'orthographic';
      const prev = state.projection;
      state.projection = next;
      if (state.viewer) {
        if (state.model && prev !== next) {
          state.viewer.setProjection(next);
          const k = orthoScaleFactor();
          state.viewer.zoom(next === 'orthographic' ? k : 1 / k);
          state.viewer.render();
          const v = state.viewer.getView();
          state.currentView = Array.isArray(v) ? v.slice() : v;
        } else {
          applyProjection();
          state.viewer.render();
        }
      }
      return state.projection;
    },
    getProjection() { return state.projection; },
    setSelection(indices) { state.selection = (indices || []).slice(); render(); },
    setMeasure(on) { state.measure = !!on; state.points = []; state.selection = []; updatePick(null); render(); },
    clearMeasure() { state.points = []; updatePick(null); render(); },
    reset() {
      if (!state.viewer || !state.model) return;
      if (state.defaultQuat && fitWithQuat(state.defaultQuat)) {
        state.viewPreset = 'front';
        state.viewer.render();
        return;
      }
      applyProjection();
      if (state.savedView) {
        state.currentView = Array.isArray(state.savedView) ? state.savedView.slice() : state.savedView;
        state.viewPreset = null;
        state.viewer.setView(state.savedView, 380);
      } else { state.viewer.zoomTo(); state.viewer.render(); }
    },
    screenshot() {
      try {
        if (!state.viewer || !state.model) return '';
        state.viewer.render();
        return state.viewer.pngURI();
      } catch (err) { reportError(err); return ''; }
    },
    clear() {
      if (!state.viewer) return;
      state.viewer.removeAllModels(); state.viewer.removeAllShapes(); state.viewer.removeAllLabels();
      state.model = null; state.payload = null; state.points = []; state.selection = []; state.fixed = [];
      state.atomCount = 0; state.mirrorCount = 0; state.realCount = 0; state.name = ''; state.savedView = null;
      state.currentView = null; state.viewPreset = null; state.defaultQuat = null;
      $('pick').classList.remove('show');
      showEmpty(true);
      state.viewer.render();
    },
    isReady() { return !!state.viewer; },
    debugState() {
      const out = { ready: !!state.viewer, model: !!state.model, atoms: state.atomCount, mirrors: state.mirrorCount,
        selection: state.selection.length, fixed: state.fixed.length, style: state.style, cell: state.showCell, periodic: state.showPeriodic,
        projection: state.projection, viewPreset: state.viewPreset };
      try {
        if (state.viewer) {
          out.view = state.viewer.getView();
          const cam = state.viewer.camera;
          const rot = state.viewer.rotationGroup;
          if (cam && rot) {
            out.camera = { ortho: cam.ortho, left: cam.left, right: cam.right, top: cam.top, bottom: cam.bottom,
              near: cam.near, far: cam.far, rotZ: rot.position.z, dist: cam.position.z - rot.position.z };
          }
        }
      } catch (err) { out.debugError = String(err); }
      return JSON.stringify(out);
    }
  };

  window.CatViewer = api;
  window.addEventListener('error', (event) => reportError(event.error || event.message));

  document.addEventListener('DOMContentLoaded', () => {
    createViewer();
    if (typeof QWebChannel !== 'undefined' && window.qt && qt.webChannelTransport) {
      new QWebChannel(qt.webChannelTransport, (channel) => {
        bridge = channel.objects.bridge || null;
        notify('ready');
      });
    } else {
      setTimeout(() => notify('ready'), 60);
    }
  });
})();
