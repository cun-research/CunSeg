// Parity harness: runs the shipped ONNX model on ../fixture.json inputs (made by
// examples/make_fixture.py from the Python reference) and checks argmax + OOV ids.
//   dotnet run -c Release      (exit 0 = identical to the reference)
using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Blake2Fast;

static long OovId(string lower, ulong nVocab, ulong buckets) {
    var d = Blake2b.ComputeHash(8, Encoding.UTF8.GetBytes(lower));
    return (long)(1 + nVocab + BinaryPrimitives.ReadUInt64LittleEndian(d) % buckets);
}
static long[] Ints(JsonElement e) => e.EnumerateArray().Select(x => x.GetInt64()).ToArray();
static float[] Floats(JsonElement e) => e.EnumerateArray().Select(x => (float)x.GetDouble()).ToArray();

var root = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "../../../../.."));
if (!File.Exists(Path.Combine(root, "examples/fixture.json"))) root = Path.GetFullPath("../..");
var fx = JsonDocument.Parse(File.ReadAllText(Path.Combine(root, "examples/fixture.json"))).RootElement;
int fail = 0;
foreach (var p in fx.GetProperty("oov").EnumerateArray()) {
    long got = OovId(p.GetProperty("lower").GetString()!, p.GetProperty("n_vocab").GetUInt64(), p.GetProperty("buckets").GetUInt64());
    if (got != p.GetProperty("id").GetInt64()) { Console.Error.WriteLine($"OOV mismatch {p.GetProperty("lower")}: {got}"); fail++; }
}
int fd = fx.GetProperty("feat_dim").GetInt32(), cl = fx.GetProperty("char_len").GetInt32();
using var s = new InferenceSession(Path.Combine(root, fx.GetProperty("model").GetString()!), new SessionOptions { IntraOpNumThreads = 1 });
var cases = fx.GetProperty("cases").EnumerateArray().ToList();
foreach (var c in cases) {
    int T = c.GetProperty("T").GetInt32();
    var feed = new List<NamedOnnxValue> {
        NamedOnnxValue.CreateFromTensor("syll_ids",  new DenseTensor<long>(Ints(c.GetProperty("syll_ids")),    new[] {1, T})),
        NamedOnnxValue.CreateFromTensor("char_ids",  new DenseTensor<long>(Ints(c.GetProperty("char_ids")),    new[] {1, T, cl})),
        NamedOnnxValue.CreateFromTensor("char_mask", new DenseTensor<float>(Floats(c.GetProperty("char_mask")), new[] {1, T, cl})),
        NamedOnnxValue.CreateFromTensor("feats",     new DenseTensor<float>(Floats(c.GetProperty("feats")),     new[] {1, T, fd})),
        NamedOnnxValue.CreateFromTensor("mask",      new DenseTensor<float>(Floats(c.GetProperty("mask")),      new[] {1, T, 1})) };
    using var res = s.Run(feed);
    foreach (var nameEl in fx.GetProperty("outputs").EnumerateArray()) {
        var name = nameEl.GetString()!;
        var t = res.First(r => r.Name == name).AsTensor<float>();   // [1,T,K]
        int K = t.Dimensions[2];
        var got = Enumerable.Range(0, T).Select(i => (long)Enumerable.Range(0, K).Aggregate(0, (b, k) => t[0, i, k] > t[0, i, b] ? k : b));
        if (!got.SequenceEqual(Ints(c.GetProperty("argmax").GetProperty(name)))) { Console.Error.WriteLine($"{name} mismatch: {c.GetProperty("text")}"); fail++; }
    }
}
Console.WriteLine($"csharp parity: {cases.Count} cases, {fx.GetProperty("oov").GetArrayLength()} OOV probes, {fail} failures");
return fail > 0 ? 1 : 0;
