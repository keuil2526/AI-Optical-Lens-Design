//Lens_Aberration_Lab_For_Real_UniCAC_Lenses

const LABELS = [
    { key: "rms_spot", name: "RMS 스폿", digits: 4 },
    { key: "distortion", name: "왜곡 (최대 화각)", digits: 4, percent: true },
    { key: "relative_illumination", name: "주변광량 (최대 화각)", digits: 4, percent: true }
];

//Features the user can change in the what-if panel (the rest stay as in the real lens)
const WHAT_IF = [
    { key: "piece", name: "렌즈 매수", step: 1 },
    { key: "fnum", name: "F수", step: 0.1 },
    { key: "fov", name: "화각 (°)", step: 1 },
    { key: "aspheric", name: "비구면 (0/1)", step: 1 },
    { key: "stop_position", name: "조리개 위치 (앞=0, 뒤=1)", step: 0.01 },
    { key: "mean_nd", name: "평균 굴절률 n_d", step: 0.001 }
];

const SPLIT_NAMES = { train: "학습", val: "검증", test: "테스트" };
const FEATURES = LENS_LIBRARY.feature_names;
const LENSES = LENS_LIBRARY.lenses;

//Label range of the real lenses; a what-if prediction outside it is marked
const LABEL_RANGE = LABELS.map((_, k) => [Math.min(...LENSES.map(l => l.labels[k])), Math.max(...LENSES.map(l => l.labels[k]))]);

let selected = LENSES.find(lens => lens.split === "test") || LENSES[0];
let whatIf = null;

const $ = id => document.getElementById(id);
const featureIndex = key => FEATURES.indexOf(key);


//MLP_Forward_Pass (same network as src/deep_learning/regression_mlp.py)
function predictForward(features) {
    const m = MLP_MODEL;
    const x = features.map((v, i) => (v - m.x_mean[i]) / m.x_std[i]);
    const hidden = m.b1.map((b, j) => Math.tanh(b + x.reduce((s, v, i) => s + v * m.w1[i][j], 0)));
    return m.b2.map((b, k) => (b + hidden.reduce((s, h, j) => s + h * m.w2[j][k], 0)) * m.y_std[k] + m.y_mean[k]);
}

function predictPieces(inputs) {
    const m = INVERSE_MODEL;
    const x = inputs.map((v, i) => (v - m.x_mean[i]) / m.x_std[i]);
    const hidden = m.b1.map((b, j) => Math.tanh(b + x.reduce((s, v, i) => s + v * m.w1[i][j], 0)));
    const z = m.b2.map((b, k) => b + hidden.reduce((s, h, j) => s + h * m.w2[j][k], 0));
    const top = Math.max(...z);
    const e = z.map(v => Math.exp(v - top));
    const total = e.reduce((a, b) => a + b, 0);
    return e.map(v => v / total);
}


//Canvas_Helpers
function color(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function prepareCanvas(canvas) {
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    const context = canvas.getContext("2d");
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    context.font = "12px system-ui, sans-serif";
    return { context, width, height };
}

function drawFrame(c, width, height, yMin, yMax, yLabel) {
    const left = 44, right = 10, top = 10, bottom = 28;
    const sx = x => left + x * (width - left - right);
    const sy = y => height - bottom - (y - yMin) / (yMax - yMin) * (height - top - bottom);

    c.strokeStyle = color("--line");
    c.strokeRect(left, top, width - left - right, height - top - bottom);
    c.fillStyle = color("--muted");
    c.textAlign = "right";
    c.fillText(yMax.toFixed(2), left - 4, top + 10);
    c.fillText(yMin.toFixed(2), left - 4, height - bottom);
    c.textAlign = "center";
    c.fillText("0", sx(0), height - 12);
    c.fillText("최대 화각", sx(1) - 20, height - 12);
    c.fillText(yLabel, width / 2, height - 2);

    return { sx, sy };
}


//Surface_Sag (even asphere: conic + r^2, r^4, ... terms)
function sag(surface, r) {
    const c = surface.c;
    const root = 1 - (1 + surface.k) * c * c * r * r;
    let z = root > 0 ? c * r * r / (1 + Math.sqrt(root)) : 0;
    surface.a.forEach((a, i) => { z += a * Math.pow(r, 2 * (i + 1)); });
    return z;
}


//Lens_Cross_Section_Drawing
function drawLens(lens) {
    const { context: c, width, height } = prepareCanvas($("lensCanvas"));
    const positions = [0];
    lens.surfaces.forEach(s => positions.push(positions[positions.length - 1] + s.t));

    const length = positions[positions.length - 1];
    const radius = Math.max(...lens.surfaces.map(s => s.r));
    const scale = Math.min((width - 40) / length, (height - 30) / (2 * radius));
    const sx = z => 20 + z * scale;
    const sy = r => height / 2 - r * scale;

    //Optical_Axis
    c.strokeStyle = color("--line");
    c.setLineDash([4, 4]);
    c.beginPath(); c.moveTo(0, sy(0)); c.lineTo(width, sy(0)); c.stroke();
    c.setLineDash([]);

    //Glass_Elements
    lens.surfaces.forEach((front, i) => {
        if (!front.glass || i + 1 >= lens.surfaces.length) return;
        const back = lens.surfaces[i + 1];
        const steps = 30;

        c.beginPath();
        for (let k = 0; k <= steps; k++) {
            const r = -front.r + 2 * front.r * k / steps;
            c.lineTo(sx(positions[i] + sag(front, Math.abs(r))), sy(r));
        }
        for (let k = steps; k >= 0; k--) {
            const r = -back.r + 2 * back.r * k / steps;
            c.lineTo(sx(positions[i + 1] + sag(back, Math.abs(r))), sy(r));
        }
        c.closePath();
        c.fillStyle = color("--lens");
        c.fill();
        c.strokeStyle = color("--lens-edge");
        c.stroke();
    });

    //Aperture_Stop
    lens.surfaces.forEach((s, i) => {
        if (!s.stop) return;
        c.strokeStyle = color("--text");
        c.lineWidth = 2;
        [[s.r, s.r + 12 / scale], [-s.r, -s.r - 12 / scale]].forEach(([a, b]) => {
            c.beginPath(); c.moveTo(sx(positions[i]), sy(a)); c.lineTo(sx(positions[i]), sy(b)); c.stroke();
        });
        c.lineWidth = 1;
        c.fillStyle = color("--muted");
        c.textAlign = "center";
        c.fillText("조리개", sx(positions[i]), 12);
    });

    //Image_Plane
    c.strokeStyle = color("--ray-high");
    c.beginPath(); c.moveTo(sx(length), sy(radius * 0.8)); c.lineTo(sx(length), sy(-radius * 0.8)); c.stroke();
    c.fillStyle = color("--muted");
    c.textAlign = "right";
    c.fillText("상면", sx(length) - 4, height - 6);
}


//Label_Curve_Plot
function drawCurve(canvasId, values, yLabel, fixedRange) {
    const { context: c, width, height } = prepareCanvas($(canvasId));
    let [yMin, yMax] = fixedRange || [Math.min(0, ...values) * 1.1, Math.max(0, ...values) * 1.1];
    if (yMax - yMin < 1e-6) { yMin -= 0.01; yMax += 0.01; }
    const { sx, sy } = drawFrame(c, width, height, yMin, yMax, yLabel);

    c.strokeStyle = color("--line");
    c.beginPath(); c.moveTo(sx(0), sy(0)); c.lineTo(sx(1), sy(0)); c.stroke();

    c.strokeStyle = color("--accent");
    c.lineWidth = 2;
    c.beginPath();
    values.forEach((v, i) => c.lineTo(sx(i / (values.length - 1)), sy(v)));
    c.stroke();
    c.lineWidth = 1;
}


//Formatting
function formatLabel(label, value) {
    return label.percent ? `${(value * 100).toFixed(2)}%` : value.toFixed(label.digits);
}


function formatChanged(label, value, k) {
    const [low, high] = LABEL_RANGE[k];
    return value < low || value > high
        ? `<span class="bad">${formatLabel(label, value)} (데이터 범위 밖)</span>`
        : formatLabel(label, value);
}


//Metric_Table
function drawMetrics() {
    const prediction = predictForward(selected.features);
    const changed = whatIf ? predictForward(whatIf) : null;

    $("metrics").innerHTML = LABELS.map((label, k) => {
        const real = selected.labels[k];
        const error = prediction[k] - real;
        return `<tr><td>${label.name}</td><td>${formatLabel(label, real)}</td>`
            + `<td>${formatLabel(label, prediction[k])}</td>`
            + `<td>${label.percent ? (error * 100).toFixed(2) + "%p" : error.toFixed(4)}</td>`
            + `<td>${changed ? formatChanged(label, changed[k], k) : "-"}</td></tr>`;
    }).join("");
}


//Lens_Info
function drawInfo() {
    const f = selected.features;
    const glasses = selected.surfaces.filter(s => s.glass).map(s => s.glass);
    $("lensInfo").innerHTML = `
        <div><b>${SPLIT_NAMES[selected.split]}</b> · ${selected.name}</div>
        <div>렌즈 ${f[featureIndex("piece")]}장 · 화각 ${f[featureIndex("fov")]}° · F/${f[featureIndex("fnum")]}
        · 전장 ${f[featureIndex("ttl")]}mm · ${f[featureIndex("aspheric")] ? "비구면" : "구면"}</div>
        <div class="hint">재료: ${glasses.join(", ")}</div>`;
}


//Lens_Selection
function fillLensSelect() {
    const split = $("splitFilter").value;
    const piece = $("pieceFilter").value;
    const list = LENSES.filter(lens => (split === "all" || lens.split === split)
        && (piece === "all" || String(lens.features[featureIndex("piece")]) === piece));

    $("lensSelect").innerHTML = list.map(lens =>
        `<option value="${LENSES.indexOf(lens)}">${SPLIT_NAMES[lens.split]} · ${lens.name}</option>`).join("");

    if (list.includes(selected)) $("lensSelect").value = LENSES.indexOf(selected);
    else if (list.length) selectLens(list[0]);
    $("lensCount").textContent = `${list.length}개`;
}

function selectLens(lens) {
    selected = lens;
    whatIf = null;
    $("lensSelect").value = LENSES.indexOf(lens);
    createWhatIfSliders();
    update();
}

function stepLens(direction) {
    const options = [...$("lensSelect").options];
    const index = options.findIndex(o => o.selected) + direction;
    if (index >= 0 && index < options.length) selectLens(LENSES[options[index].value]);
}


//What_If_Sliders
function featureRange(key) {
    const values = LENSES.map(lens => lens.features[featureIndex(key)]);
    return [Math.min(...values), Math.max(...values)];
}

function createWhatIfSliders() {
    $("whatIf").innerHTML = WHAT_IF.map(item => {
        const [low, high] = featureRange(item.key);
        const value = selected.features[featureIndex(item.key)];
        return `<div class="param"><label><span>${item.name}</span><span id="${item.key}_value">${value}</span></label>
            <input type="range" id="${item.key}_range" min="${low}" max="${high}" step="${item.step}" value="${value}"></div>`;
    }).join("");

    WHAT_IF.forEach(item => {
        $(`${item.key}_range`).addEventListener("input", event => {
            whatIf = whatIf || selected.features.slice();
            whatIf[featureIndex(item.key)] = Number(event.target.value);
            $(`${item.key}_value`).textContent = event.target.value;
            drawMetrics();
        });
    });
}


//Inverse_Design (target aberrations -> element count)
function runInverseDesign() {
    const inputs = INVERSE_MODEL.input_features.map(key => Number($(`inv_${key}`).value));
    const probability = predictPieces(inputs);
    const best = probability.indexOf(Math.max(...probability));
    const pieces = INVERSE_MODEL.piece_counts[best];

    //Closest real lens with the recommended element count and the same specification
    const target = inputs.slice(3);
    const candidates = LENSES.filter(lens => lens.features[featureIndex("piece")] === pieces
        && lens.features[featureIndex("fov")] === inputs[0]
        && lens.features[featureIndex("fnum")] === inputs[1]);
    const distance = lens => lens.labels.reduce((s, v, k) => s + ((v - target[k]) / [0.05, 0.08, 0.25][k]) ** 2, 0);
    const closest = candidates.sort((a, b) => distance(a) - distance(b))[0];

    $("inverseResult").innerHTML = `<div>추천 렌즈 매수: <b>${pieces}장</b></div>`
        + INVERSE_MODEL.piece_counts.map((p, k) =>
            `<div class="bar"><span>${p}장</span><i style="width:${(probability[k] * 100).toFixed(1)}%"></i><span>${(probability[k] * 100).toFixed(1)}%</span></div>`).join("")
        + (closest
            ? `<div class="hint">같은 화각·F수의 ${pieces}장 실제 렌즈 중 목표와 가장 가까운 렌즈: ${closest.name}</div>
               <button id="loadClosest">이 렌즈 보기</button>`
            : `<div class="hint">같은 화각·F수의 ${pieces}장 실제 렌즈가 데이터셋에 없습니다.</div>`);

    if (closest) $("loadClosest").addEventListener("click", () => {
        $("splitFilter").value = "all";
        $("pieceFilter").value = "all";
        fillLensSelect();
        selectLens(closest);
    });
}

function loadInverseFromLens() {
    const values = {
        fov: selected.features[featureIndex("fov")],
        fnum: selected.features[featureIndex("fnum")],
        ttl: selected.features[featureIndex("ttl")],
        rms_spot: selected.labels[0],
        distortion: selected.labels[1],
        relative_illumination: selected.labels[2]
    };
    Object.entries(values).forEach(([key, value]) => { $(`inv_${key}`).value = value; });
}


//Update
function update() {
    drawInfo();
    drawLens(selected);
    drawCurve("distortionCanvas", selected.distortion, "왜곡 (비율)");
    drawCurve("illuminationCanvas", selected.illumination, "주변광량", [0, 1.05]);
    drawMetrics();
}


//Start
$("splitFilter").addEventListener("change", fillLensSelect);
$("pieceFilter").addEventListener("change", fillLensSelect);
$("lensSelect").addEventListener("change", event => selectLens(LENSES[event.target.value]));
$("prevLens").addEventListener("click", () => stepLens(-1));
$("nextLens").addEventListener("click", () => stepLens(1));
$("resetWhatIf").addEventListener("click", () => selectLens(selected));
$("inverseDesign").addEventListener("click", runInverseDesign);
$("loadTarget").addEventListener("click", loadInverseFromLens);
window.addEventListener("resize", update);

$("splitFilter").value = "test";
fillLensSelect();
selectLens(selected);
loadInverseFromLens();
$("modelScore").textContent = `테스트 R²: RMS ${MLP_MODEL.test_r2[0].toFixed(3)}, 왜곡 ${MLP_MODEL.test_r2[1].toFixed(3)}, 주변광량 ${MLP_MODEL.test_r2[2].toFixed(3)}`;
$("inverseScore").textContent = `테스트 렌즈 120개 정확도 ${(INVERSE_MODEL.test_exact * 100).toFixed(1)}% (±1장 ${(INVERSE_MODEL.test_near * 100).toFixed(1)}%)`;
