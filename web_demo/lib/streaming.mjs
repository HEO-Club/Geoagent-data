// Project only public assistant messages. Never display reasoning or raw JSON.
function readString(source, start) {
  let text = ''; let i = start + 1;
  while (i < source.length) {
    const char = source[i++];
    if (char === '"') return { text, next: i, complete: true };
    if (char !== '\\') { text += char; continue; }
    if (i >= source.length) return { text, next: i, complete: false };
    const escaped = source[i++];
    if (escaped === 'u') {
      if (i + 4 > source.length) return { text, next: i, complete: false };
      const hex = source.slice(i, i + 4);
      if (!/^[0-9a-f]{4}$/i.test(hex)) return { text, next: i, complete: false };
      text += String.fromCharCode(parseInt(hex, 16)); i += 4;
    } else {
      const escapes = { '"': '"', '\\': '\\', '/': '/', b: '\b', f: '\f', n: '\n', r: '\r', t: '\t' };
      if (!Object.hasOwn(escapes, escaped)) return { text, next: i, complete: false };
      text += escapes[escaped];
    }
  }
  // A split UTF-16 surrogate is not yet a displayable character.
  if (/[\uD800-\uDBFF]$/.test(text)) text = text.slice(0, -1);
  return { text, next: i, complete: false };
}

export function partialResult(source) {
  const fields = {}; let i = 0;
  const whitespace = () => { while (/\s/.test(source[i] || '') && i < source.length) i++; };
  whitespace(); if (source[i++] !== '{') return fields;
  while (i < source.length) {
    whitespace(); if (source[i] === '}') break;
    if (source[i] !== '"') break;
    const key = readString(source, i); if (!key.complete) break;
    i = key.next; whitespace(); if (source[i++] !== ':') break; whitespace();
    if (source[i] === '"') {
      const value = readString(source, i);
      if (key.text === 'location' || key.text === 'summary') fields[key.text] = value.text;
      if (!value.complete) break; i = value.next;
    } else {
      // Skip arbitrary non-target values, respecting nested strings/brackets.
      let depth = 0; let complete = false;
      while (i < source.length) {
        const char = source[i];
        if (char === '"') { const value = readString(source, i); if (!value.complete) return fields; i = value.next; continue; }
        if (char === '{' || char === '[') depth++;
        if (char === '}' || char === ']') { if (!depth) { complete = true; break; } depth--; }
        if (char === ',' && !depth) { complete = true; break; }
        i++;
      }
      if (!complete) break;
    }
    whitespace(); if (source[i] !== ',') break; i++;
  }
  return fields;
}

export class CodexMessageStream {
  constructor(emit) { this.emit = emit; this.messages = new Map(); this.finalText = ''; }
  message(id) {
    if (!this.messages.has(id)) this.messages.set(id, { raw: '', phase: null, summary: '', location: '', commentarySent: false });
    return this.messages.get(id);
  }
  preview(id, state) {
    const value = partialResult(state.raw);
    const text = value.summary || ''; const location = value.location || '';
    if (text === state.summary && location === state.location) return;
    const append = text.startsWith(state.summary);
    this.emit('answer_delta', { id, text: append ? text.slice(state.summary.length) : text, replace: !append, location, provisional: true });
    state.summary = text; state.location = location;
  }
  onNotification(method, params) {
    const item = params.item;
    if (method === 'item/started' && item?.type === 'agentMessage') {
      this.message(item.id).phase = item.phase;
    } else if (method === 'item/agentMessage/delta') {
      const state = this.message(params.itemId);
      state.raw += params.delta;
      if (state.phase === 'commentary') {
        state.commentarySent = true;
        this.emit('delta', { id: params.itemId, text: params.delta });
      } else this.preview(params.itemId, state);
    } else if (method === 'item/completed' && item?.type === 'agentMessage') {
      const state = this.message(item.id);
      if (item.phase === 'commentary' || state.phase === 'commentary') {
        if (!state.commentarySent) this.emit('analysis', { id: item.id, text: item.text });
        this.emit('message_done', { id: item.id });
      } else {
        this.finalText = item.text;
        try {
          const value = JSON.parse(item.text);
          if (typeof value.summary === 'string') this.emit('answer_delta', { id: item.id, text: value.summary, replace: true, location: typeof value.location === 'string' ? value.location : '', provisional: true });
        } catch {} // Invalid structured final output is handled by runLive, not displayed raw.
      }
    }
    // No other item types, especially reasoning or command logs, reach the UI.
  }
}
