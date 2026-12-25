// Exercise a locally built AV lab in Node. Use only trusted, project-generated HTML.
// This checks the engine, displayed data and interactions. It does not test layout.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

if (process.argv.length !== 3) throw Error('Usage: node binary/av_ui_check.js <built-lab.html>');
const html = fs.readFileSync(process.argv[2], 'utf8');
const ids = Array.from(html.matchAll(/\bid="([^"]+)"/g), m => m[1]);
assert.equal(new Set(ids).size, ids.length);
assert.equal((html.match(/<script>/g) || []).length, 1);
assert.equal((html.match(/<\/script>/g) || []).length, 1);
assert.doesNotMatch(html, /<script src=|fetch\(|\/\* ENGINE \*\/|\/\* DATA \*\//);

let lastImage, cleared = false, played = 0;
class Element {
    constructor(id) {
        this.id = id;
        this.style = {};
        this.children = [];
        this.props = {};
        this.clientWidth = 460;
        this.clientHeight = 320;
        this.checked = false;
    }
    appendChild(c) { this.children.push(c); }
    setAttribute(k, v) { this.props[k] = v; }
    getContext() {
        const el = this;
        const graphics = {
            createRadialGradient() { return {addColorStop() {}}; },
            createImageData(w,h) { return {data:new Uint8ClampedArray(w*h*4)}; },
            putImageData(buf) {
                if (el.id === 'pixels') {
                    lastImage = buf.data;
                    cleared = false;
                }
            },
            clearRect() { if (el.id === 'pixels') cleared = true; }
        };
        // Ignore drawing calls except the camera buffer checked below.
        return new Proxy(graphics, {get: (t,k) => t[k] || (() => {})});
    }
}
const nodes = Object.fromEntries(ids.map(k => [k, new Element(k)]));
const el = k => nodes[k];
for (const segment of html.split('<select ').slice(1)) {
    const block = segment.split('</select>')[0];
    const id = block.match(/id="([^"]+)"/)[1];
    const choices = Array.from(block.matchAll(/<option value="([^"]+)"( selected)?>/g));
    el(id).value = (choices.find(m => m[2]) || choices[0])[1];
}
el('strength').value = html.match(/value="(\d+)" id="strength"/)[1];
const document = {
    getElementById(id) { assert.ok(id in nodes, id); return el(id); },
    createElement(type) { return new Element(type); }
};

class AudioContext {
    constructor() { this.state = 'running'; }
    createBuffer(channels, n, rate) {
        assert.equal(channels, 2);
        assert.equal(n, 160);
        assert.equal(rate, 8000);
        const data = [new Float32Array(160),new Float32Array(160)];
        return {getChannelData(k) { return data[k]; }};
    }
    createBufferSource() {
        return {
            start() {
                played++;
                for (const k of [0,1]) {
                    const samples = this.buffer.getChannelData(k);
                    assert.equal(Math.abs(samples[0]), 0);
                    assert.equal(Math.abs(samples[159]), 0);
                    assert(samples.some(x => x));
                }
            },
            connect() {}, disconnect() {}, stop() {}
        };
    }
}

let tick, now = 0;
const page = {
    window:{devicePixelRatio:2, addEventListener() {}, AudioContext},
    document, performance:{now:() => now},
    requestAnimationFrame(fn) { tick = fn; }
};
// Add a read-only observation point in the test copy. The delivered lab exposes no hook.
const start = 'reset();requestAnimationFrame(loop)';
const script = html.split('<script>')[1].split('</script>')[0];
assert.ok(script.includes(start));
const hook = 'globalThis.peek=()=>({trial,selected,edits,impulse,options:options(),scores,running});';
// Bind hot numerical operations locally to keep vm context lookups out of the pixel loop.
const program = '(function(Math) {\n' + script.replace(start, hook + start) + '\n})(Math);';
vm.runInNewContext(program, page);
const peek = page.peek;
function frames(n) {
    for (let j=0; j<n; j++) tick(now += 40);
}
function seek(t) {
    el('seek').value = String(t);
    el('seek').oninput();
}
function checkPixels() {
    const frame = peek().trial.frame;
    if (!frame) {
        assert.equal(el('blackout').hidden, false);
        assert.ok(cleared);
        return;
    }
    assert.equal(frame.length, 12288);
    assert.equal(el('blackout').hidden, true);
    assert.equal(lastImage.length, 16384);
    for (let i=0; i<4096; i++) {
        for (let k=0; k<3; k++) assert.equal(lastImage[4*i+k], frame[3*i+k]);
        assert.equal(lastImage[4*i+3], 255);
    }
}

const initialSeed = peek().options.seed;
assert.equal(peek().selected, 'stereo');
assert.equal(el('cards').children.length, 4);
checkPixels();
el('play').onclick();
assert.equal(peek().running, false);
el('step').onclick();
assert.equal(peek().trial.t, 1);
el('shutter').onclick();
assert.equal(peek().trial.cover, true);
checkPixels();
el('shutter').onclick();
assert.equal(peek().trial.cover, false);
checkPixels();
const edited = peek().trial.z.slice();
el('restart').onclick();
seek(3);
assert.deepEqual(peek().trial.z, edited);
assert.equal(peek().edits.size, 2);

el('stereo').onclick();
assert.equal(peek().edits.size, 0);
const impact = peek().trial.impact;
el('hitTime').onclick();
assert.equal(peek().trial.t, impact);
assert.equal(peek().running, false);
checkPixels();
assert.equal(peek().impulse[0].length, 160);
assert.equal(played, 0);
el('soundOn').checked = true;
el('soundOn').onchange();
el('hearClip').onclick();
assert.equal(played, 1);
el('soundOn').checked = false;
el('soundOn').onchange();

const results = {};
for (const [i, mode] of ['stereo','muted','swapped','visible'].entries()) {
    el('cards').children[i].onclick();
    const s = peek();
    assert.equal(s.selected, mode);
    assert.equal(s.trial.t, 0);
    assert.equal(s.trial.impact, impact);
    seek(impact);
    checkPixels();
    if (mode === 'visible') assert.ok(s.trial.frame);
    if (mode === 'muted') assert.ok(s.trial.audio.every(row => row.every(v => !v)));
    el('play').onclick();
    frames(255);
    const end = peek().trial;
    assert.ok(end.done);
    assert.ok(el('step').disabled);
    const score = s.scores[mode];
    assert.equal(end.success, score.success);
    assert.equal(end.t, score.t);
    assert.ok(Math.abs(end.peak-score.peak)<1e-8);
    results[mode] = score;
}

el('stereo').onclick();
for (const [key,value] of [['site','elbow'],['side','-1'],['strength','95'],['gap','75']]) {
    el(key).value = value;
    el(key).onchange();
}
assert.equal(peek().trial.gap, 75);
assert.equal(peek().options.side, -1);
el('next').onclick();
assert.equal(peek().options.seed, initialSeed+1);
el('speed').value = '2';
frames(150);
assert.ok(peek().trial.done);
assert.equal(played, 1);
seek(45);
assert.equal(peek().trial.t, 45);
checkPixels();
console.log(JSON.stringify({seed:initialSeed, results, controls:'passed'}));
