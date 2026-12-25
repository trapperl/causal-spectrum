// Browser equivalent of body_camera.py. The simulator alone calls frame().
function frame(angle) {
    const image = new Uint8Array(48*48);
    const x = 19*Math.sin(angle), y = -19*Math.cos(angle);
    for (let i = 0; i < image.length; ++i) {
        const dx = i%48 - 23.5, dy = (i/48|0) - 23.5;
        const along = Math.max(0, Math.min(1, (x*dx + y*dy) / (19*19)));
        const rod = Math.max(0, Math.min(1,
            1.4 - Math.sqrt((dx-along*x)**2 + (dy-along*y)**2)));
        const bob = 1 - ((dx-x)**2 + (dy-y)**2) / (3.8**2);
        image[i] = Math.round(bob > 0 ? 72 + 183*bob**2 : 72*rod);
    }
    return image;
}

function observe(model, image) {
    if (image.length !== 48*48) throw new Error("Expected a 48 by 48 frame");
    let x = 0, y = 0, total = 0;
    for (let i = 0; i < image.length; ++i) {
        const w = image[i] - 72;
        if (w <= 0) continue;
        x += w*(i%48);
        y += w*(i/48|0);
        total += w;
    }
    if (!total) throw new Error("No bright marker in frame");
    x = Math.round(1024*x/total);
    y = Math.round(1024*y/total);

    const centers = model.centers;
    let k = 0, best = Infinity;
    for (let i = 0; i < 64; ++i) {
        const d = (x-centers[i][0])**2 + (y-centers[i][1])**2;
        if (d < best) {
            k = i;
            best = d;
        }
    }
    const a = centers[(k+63)%64], b = centers[(k+1)%64];
    const dx = b[0]-a[0], dy = b[1]-a[1];
    const dot = dx*(x-centers[k][0]) + dy*(y-centers[k][1]);
    return (4096 + k*64 + Math.round(128*dot/(dx*dx + dy*dy))) % 4096;
}

function decode(model, phase) {
    const token = ((Math.trunc(phase)%4096)+4096)%4096;
    const k = token>>6, rem = token%64;
    const sums = new Uint16Array(48*48);
    for (const v of model.pixels[k]) sums[v>>8] += (64-rem)*(v&255);
    for (const v of model.pixels[(k+1)%64]) sums[v>>8] += rem*(v&255);
    const image = new Uint8Array(sums.length);
    for (let i = 0; i < image.length; i++) image[i] = (sums[i]+32)>>6;
    return image;
}
