// node example.mjs <cunseg.wasm> [text]
import { readFile } from 'node:fs/promises';
import { load } from './cunseg.mjs';

const models = new URL('../../models/', import.meta.url);
const segment = await load(await readFile(process.argv[2]), await readFile(new URL('cun-seg.onnx', models)), await readFile(new URL('vocab.json', models)));
console.log(segment(process.argv[3] ?? 'Tôi đang nghiên cứu trí tuệ nhân tạo ở Hà Nội.'));
