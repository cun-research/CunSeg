// Minimal BLAKE2b (RFC 7693) with variable digest size, BigInt u64.
// Used by the CunSeg Node example because Node's crypto only offers
// blake2b512 (digest_size=64), which differs from digest_size=8:
// the parameter block encodes the digest length, so truncating a
// 64-byte digest would give different buckets than the contract.
const IV = [
  0x6a09e667f3bcc908n, 0xbb67ae8584caa73bn, 0x3c6ef372fe94f82bn, 0xa54ff53a5f1d36f1n,
  0x510e527fade682d1n, 0x9b05688c2b3e6c1fn, 0x1f83d9abfb41bd6bn, 0x5be0cd19137e2179n,
];
const SIGMA = [
  [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15],
  [14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3],
  [11,8,12,0,5,2,15,13,10,14,3,6,7,1,9,4],
  [7,9,3,1,13,12,11,14,2,6,5,10,4,0,15,8],
  [9,0,5,7,2,4,10,15,14,1,11,12,6,8,3,13],
  [2,12,6,10,0,11,8,3,4,13,7,5,15,14,1,9],
  [12,5,1,15,14,13,4,10,0,7,6,3,9,2,8,11],
  [13,11,7,14,12,1,3,9,5,0,15,4,8,6,2,10],
  [6,15,14,9,11,3,0,8,12,2,13,7,1,4,10,5],
  [10,2,8,4,7,6,1,5,15,11,9,14,3,12,13,0],
];
const M64 = (1n << 64n) - 1n;
const rotr = (x, n) => ((x >> BigInt(n)) | (x << BigInt(64 - n))) & M64;
const load64 = (buf, off) => {
  let v = 0n;
  for (let i = 7; i >= 0; i--) v = (v << 8n) | BigInt(buf[off + i]);
  return v;
};

export function blake2b(data, outLen = 8) {
  const h = IV.slice();
  h[0] ^= 0x01010000n ^ BigInt(outLen); // keylen=0, fanout=1, depth=1
  let t = 0n; // bytes compressed so far (incl. current block)
  let offset = 0;
  const blocks = [];
  while (data.length - offset > 128) { blocks.push([offset, 128, false]); offset += 128; }
  blocks.push([offset, data.length - offset, true]);
  const G = (v, a, b, c, d, x, y) => {
    v[a] = (v[a] + v[b] + x) & M64; v[d] = rotr(v[d] ^ v[a], 32);
    v[c] = (v[c] + v[d]) & M64; v[b] = rotr(v[b] ^ v[c], 24);
    v[a] = (v[a] + v[b] + y) & M64; v[d] = rotr(v[d] ^ v[a], 16);
    v[c] = (v[c] + v[d]) & M64; v[b] = rotr(v[b] ^ v[c], 63);
  };
  for (const [off, len, last] of blocks) {
    t += BigInt(len);
    const block = new Uint8Array(128);
    block.set(data.subarray(off, off + len));
    const m = Array.from({ length: 16 }, (_, i) => load64(block, i * 8));
    const v = [...h, IV[0], IV[1], IV[2], IV[3], IV[4] ^ (t & M64), IV[5] ^ (t >> 64n),
               IV[6] ^ (last ? M64 : 0n), IV[7]];
    for (let r = 0; r < 12; r++) {
      const s = SIGMA[r % 10];
      G(v,0,4,8,12,m[s[0]],m[s[1]]); G(v,1,5,9,13,m[s[2]],m[s[3]]);
      G(v,2,6,10,14,m[s[4]],m[s[5]]); G(v,3,7,11,15,m[s[6]],m[s[7]]);
      G(v,0,5,10,15,m[s[8]],m[s[9]]); G(v,1,6,11,12,m[s[10]],m[s[11]]);
      G(v,2,7,8,13,m[s[12]],m[s[13]]); G(v,3,4,9,14,m[s[14]],m[s[15]]);
    }
    for (let i = 0; i < 8; i++) h[i] ^= v[i] ^ v[i + 8];
  }
  const out = new Uint8Array(outLen);
  for (let i = 0; i < outLen; i++) out[i] = Number((h[i >> 3] >> BigInt(8 * (i % 8))) & 0xffn);
  return out;
}

export function hashBucket(lower, buckets) {
  const d = blake2b(new TextEncoder().encode(lower), 8);
  let v = 0n;
  for (let i = 7; i >= 0; i--) v = (v << 8n) | BigInt(d[i]);
  return Number(v % BigInt(buckets));
}
