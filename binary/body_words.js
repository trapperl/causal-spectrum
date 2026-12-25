// Same byte history and first-maximum tie break as body_words.py.
function scores(model, phase, speed, prefix) {
  const angle = ((phase + 128) % 4096 + 4096) % 4096;
  const sector = (angle >= 256) + (angle >= 2048) + (angle >= 2304);
  const motion = speed < -4 ? 0 : speed > 4 ? 2 : 1;
  const context = Array.from(new TextEncoder().encode(prefix).slice(-6)).reverse()
    .map(b => model.chars.indexOf(String.fromCharCode(b)) + 1 || model.chars.length + 1);
  while (context.length < 6) context.push(0);
  context.push(sector, motion);
  const votes = model.prior.slice();
  for (let i = 0; i < model.groups.length; i++) {
    // Eight IDs in radix 21, so the packed key fits in an exact JS integer.
    let key = 0;
    for (const index of model.groups[i]) key = key * (model.chars.length + 2) + context[index];
    const row = model.tables[i][key];
    if (row) for (const [j, vote] of row) votes[j] += vote;
  }
  return Object.fromEntries(Array.from(model.chars, (ch, i) => [ch, votes[i]]));
}

function caption(model, phase, speed) {
  let prefix = '';
  for (let i = 0; i < 64; i++) {
    const votes = scores(model, phase, speed, prefix);
    const best = Array.from(model.chars).reduce((a, b) => votes[b] > votes[a] ? b : a);
    prefix += best;
    if (best === '.') break;
  }
  return prefix;
}
