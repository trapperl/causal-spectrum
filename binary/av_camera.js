// RGB frame synthesis and the learned two-link angle readout from av_camera.py.
const AVCamera = (() => {
    const size = 64, center = 31.5, pixels = size*size, threshold = 16;
    const pivot = new Uint8Array(pixels);
    for (let y = 28; y <= 34; y++) for (let x = 28; x <= 34; x++) {
        const d = Math.hypot(x-center, y-center);
        pivot[size*y+x] = Math.round(182*Math.max(0, Math.min(1, 2.55-d)));
    }

    function frame(angles) {
        if (angles.length !== 2 || !angles.every(Number.isFinite))
            throw Error('Expected two finite absolute tilts');
        const shade = pivot.slice(), markers = [];
        const mark = (i, w) => {shade[i] = Math.max(shade[i], Math.round(173*w))};
        let x = center, y = center;
        for (let j = 0; j < 2; j++) {
            const length = j === 0 ? 16 : 12;
            const endX = x+length*Math.sin(angles[j]), endY = y-length*Math.cos(angles[j]);
            for (let s = 0; s < 2*length; s++) {
                const t = s/(2*length);
                const sx = x+(endX-x)*t, sy = y+(endY-y)*t;
                const ix = Math.floor(sx), iy = Math.floor(sy), dx = sx-ix, dy = sy-iy;
                const i = iy*size+ix;
                mark(i, (1-dx)*(1-dy));
                mark(i+1, dx*(1-dy));
                mark(i+size, (1-dx)*dy);
                mark(i+size+1, dx*dy);
            }
            x = endX;
            y = endY;
            markers.push([x, y]);
        }
        const rgb = new Uint8Array(3*pixels);
        for (let i = 0; i < pixels; i++) {
            rgb[3*i] = rgb[3*i+1] = shade[i]+16;
            rgb[3*i+2] = shade[i]+29;
        }
        for (let j = 0; j < 2; j++) {
            const [cx, cy] = markers[j];
            for (let row = Math.round(cy)-3; row <= Math.round(cy)+3; row++)
                for (let col = Math.round(cx)-3; col <= Math.round(cx)+3; col++) {
                    const r2 = (cx-col)**2 + (cy-row)**2;
                    const w = Math.round(200*Math.max(0, 1-r2/3.2**2)**3);
                    if (!w) continue;
                    const i = 3*(row*size+col);
                    rgb[i+j] = 38+threshold+w;
                    rgb[i+1-j] = 38;
                    rgb[i+2] = j === 0 ? 31 : 38+w-Math.floor(w/4);
                }
        }
        return rgb;
    }

    function observe(model, image) {
        if (!(image instanceof Uint8Array) || image.length !== 3*pixels)
            throw Error('Expected 64 by 64 RGB bytes');
        const total = [0,0], features = [0,0,0,0,1];
        for (let i = 0; i < pixels; i++) {
            const contrast = image[3*i]-image[3*i+1];
            const w = Math.abs(contrast)-threshold;
            if (w <= 0) continue;
            const j = Number(contrast < 0);
            total[j] += w;
            features[2*j] += w*(i%size);
            features[2*j+1] += w*Math.floor(i/size);
        }
        if (!total[0] || !total[1]) throw Error('Camera is missing a marker');
        for (let j = 0; j < 4; j++) features[j] /= total[Math.floor(j/2)];
        const out = [0,0,0,0];
        for (let i = 0; i < 5; i++)
            for (let j = 0; j < 4; j++) out[j] += features[i]*model.basis[i][j];
        return [Math.atan2(out[0], out[2]), Math.atan2(out[1], out[3])];
    }
    return {frame, observe};
})();
