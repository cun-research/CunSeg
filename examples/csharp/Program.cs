// Parity harness: Featurize.cs and the shipped ONNX model against ../fixture.json (made by
// examples/make_fixture.py from the Python reference): syllables, model inputs, argmax, words, OOV ids.
//   dotnet run -c Release [-- other_fixture.json]      (exit 0 = identical to the reference)
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

static long[] Ints(JsonElement e) => e.EnumerateArray().Select(x => x.GetInt64()).ToArray();
static string[] Strings(JsonElement e) => e.EnumerateArray().Select(x => x.GetString()!).ToArray();

var root = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "../../../../.."));
if (!File.Exists(Path.Combine(root, "examples/fixture.json"))) root = Path.GetFullPath("../..");
var fx = JsonDocument.Parse(File.ReadAllText(args.Length > 0 ? args[0] : Path.Combine(root, "examples/fixture.json"))).RootElement;
var vocab = JsonSerializer.Deserialize<Vocab>(File.ReadAllText(Path.Combine(root, fx.GetProperty("vocab").GetString()!)))!;
int fail = 0;
foreach (var p in fx.GetProperty("oov").EnumerateArray()) {
    long got = Featurize.OovId(p.GetProperty("lower").GetString()!, p.GetProperty("n_vocab").GetUInt64(), p.GetProperty("buckets").GetUInt64());
    if (got != p.GetProperty("id").GetInt64()) { Console.Error.WriteLine($"OOV mismatch {p.GetProperty("lower")}: {got}"); fail++; }
}
int fd = fx.GetProperty("feat_dim").GetInt32(), cl = fx.GetProperty("char_len").GetInt32();
using var s = new InferenceSession(Path.Combine(root, fx.GetProperty("model").GetString()!), new SessionOptions { IntraOpNumThreads = 1 });
var cases = fx.GetProperty("cases").EnumerateArray().ToList();
foreach (var c in cases) {
    string text = c.GetProperty("text").GetString()!;
    var sylls = Featurize.SplitSyllables(text);
    var breaks = Featurize.LineStarts(text);
    var chunks = Featurize.Chunks(sylls, breaks);
    var rows = chunks.Select(x => Featurize.Encode(x, vocab)).ToList();
    var labels = new List<long>();
    foreach (var x in rows) {
        int T = x.SyllIds.Length;
        var feed = new List<NamedOnnxValue> {
            NamedOnnxValue.CreateFromTensor("syll_ids",  new DenseTensor<long>(x.SyllIds,   new[] {1, T})),
            NamedOnnxValue.CreateFromTensor("char_ids",  new DenseTensor<long>(x.CharIds,   new[] {1, T, cl})),
            NamedOnnxValue.CreateFromTensor("char_mask", new DenseTensor<float>(x.CharMask, new[] {1, T, cl})),
            NamedOnnxValue.CreateFromTensor("feats",     new DenseTensor<float>(x.Feats,    new[] {1, T, fd})),
            NamedOnnxValue.CreateFromTensor("mask",      new DenseTensor<float>(x.Mask,     new[] {1, T, 1})) };
        using var res = s.Run(feed);
        var logits = res.First(r => r.Name == "logits").AsTensor<float>();   // [1,T,2]
        for (int t = 0; t < T; t++) labels.Add(logits[0, t, 1] > logits[0, t, 0] ? 1 : 0);
    }
    bool Same(string key, IEnumerable<long> got) => got.SequenceEqual(Ints(c.GetProperty(key)));
    bool SameFloats(string key, Func<Encoded, float[]> f) => Same(key, rows.SelectMany(f).Select(v => (long)v));
    string? bad = !sylls.SequenceEqual(Strings(c.GetProperty("syllables"))) ? "syllables"
        : !Same("chunks", chunks.Select(x => (long)x.Count)) ? "chunks"
        : !Same("syll_ids", rows.SelectMany(r => r.SyllIds)) ? "syll_ids"
        : !Same("char_ids", rows.SelectMany(r => r.CharIds)) ? "char_ids"
        : !SameFloats("char_mask", r => r.CharMask) ? "char_mask"
        : !SameFloats("feats", r => r.Feats) ? "feats"
        : !SameFloats("mask", r => r.Mask) ? "mask"
        : !Same("labels", labels) ? "labels"
        : !Featurize.Words(sylls, labels, breaks).SequenceEqual(Strings(c.GetProperty("words"))) ? "words" : null;
    if (bad != null) { Console.Error.WriteLine($"{bad} mismatch: {JsonSerializer.Serialize(text)}"); fail++; }
}
Console.WriteLine($"csharp parity: {cases.Count} cases, {fx.GetProperty("oov").GetArrayLength()} OOV probes, {fail} failures");
return fail > 0 ? 1 : 0;
