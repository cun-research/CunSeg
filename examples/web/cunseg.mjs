// CunSeg in browsers and in Node: the Rust library as WebAssembly (rust/, file cunseg.wasm of the release). No other package.
const utf8 = new TextEncoder(), text = new TextDecoder();

/** wasm, onnx, vocab: contents of the three files (ArrayBuffer or Uint8Array). -> (text) => text */
export async function load(wasm, onnx, vocab) {
  const x = (await WebAssembly.instantiate(wasm, {})).instance.exports;
  const put = (bytes) => {
    const at = x.cunseg_alloc(bytes.length);
    new Uint8Array(x.memory.buffer, at, bytes.length).set(bytes);
    return at;
  };
  const files = [onnx, vocab].map((f) => new Uint8Array(f)), at = files.map(put);
  const model = x.cunseg_from_bytes(at[0], files[0].length, at[1], files[1].length);
  at.forEach((a, k) => x.cunseg_dealloc(a, files[k].length));
  if (!model) throw new Error('not a CunSeg model');
  return (input) => {
    const bytes = utf8.encode(input + '\0'), from = put(bytes);
    const out = x.cunseg_segment(model, from);
    x.cunseg_dealloc(from, bytes.length);
    if (!out) throw new Error('the text could not be read'); // a zero byte inside of it
    const memory = new Uint8Array(x.memory.buffer), result = text.decode(memory.subarray(out, memory.indexOf(0, out)));
    x.cunseg_free_text(out);
    return result;
  };
}
