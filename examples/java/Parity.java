// Parity harness: Featurize.java and the shipped ONNX model against ../fixture.json (made by
// examples/make_fixture.py from the Python reference): syllables, model inputs, argmax, words, OOV ids.
//   ./run.sh [other_fixture.json]      (exit 0 = identical to the reference)
import ai.onnxruntime.*;
import com.google.gson.*;
import java.nio.*;
import java.nio.file.*;
import java.util.*;

public class Parity {
  static List<String> strings(JsonElement e) { List<String> r = new ArrayList<>(); for (JsonElement x : e.getAsJsonArray()) r.add(x.getAsString()); return r; }
  static List<Long> longs(JsonElement e) { List<Long> r = new ArrayList<>(); for (JsonElement x : e.getAsJsonArray()) r.add(x.getAsLong()); return r; }

  public static void main(String[] args) throws Exception {
    Path root = Paths.get(args[0]);
    JsonObject fx = JsonParser.parseString(Files.readString(args.length > 1 ? Paths.get(args[1]) : root.resolve("examples/fixture.json"))).getAsJsonObject();
    JsonObject vocab = JsonParser.parseString(Files.readString(root.resolve(fx.get("vocab").getAsString()))).getAsJsonObject();
    int fail = 0;
    for (JsonElement pe : fx.getAsJsonArray("oov")) {
      JsonObject p = pe.getAsJsonObject();
      long got = Featurize.oovId(p.get("lower").getAsString(), p.get("n_vocab").getAsLong(), p.get("buckets").getAsLong());
      if (got != p.get("id").getAsLong()) { System.err.println("OOV mismatch " + p.get("lower") + ": " + got); fail++; }
    }
    int fd = fx.get("feat_dim").getAsInt(), cl = fx.get("char_len").getAsInt();
    OrtEnvironment env = OrtEnvironment.getEnvironment();
    OrtSession.SessionOptions so = new OrtSession.SessionOptions(); so.setIntraOpNumThreads(1);
    JsonArray cases = fx.getAsJsonArray("cases");
    try (OrtSession s = env.createSession(root.resolve(fx.get("model").getAsString()).toString(), so)) {
      for (JsonElement ce : cases) {
        JsonObject c = ce.getAsJsonObject();
        String text = c.get("text").getAsString();
        List<String> sylls = Featurize.splitSyllables(text);
        Set<Integer> breaks = Featurize.lineStarts(text);
        List<Long> sizes = new ArrayList<>(), labels = new ArrayList<>();
        Map<String, List<Long>> inputs = new LinkedHashMap<>();
        for (String k : List.of("syll_ids", "char_ids", "char_mask", "feats", "mask")) inputs.put(k, new ArrayList<>());
        for (List<String> chunk : Featurize.chunks(sylls, breaks, 512)) {
          long T = chunk.size();
          sizes.add(T);
          Map<String, Buffer> x = Featurize.encode(chunk, vocab);
          for (String k : inputs.keySet()) {
            if (x.get(k) instanceof LongBuffer) for (long v : ((LongBuffer) x.get(k)).array()) inputs.get(k).add(v);
            else for (float v : ((FloatBuffer) x.get(k)).array()) inputs.get(k).add((long) v);
          }
          Map<String, OnnxTensor> feed = Map.of(
            "syll_ids",  OnnxTensor.createTensor(env, (LongBuffer) x.get("syll_ids"),   new long[]{1, T}),
            "char_ids",  OnnxTensor.createTensor(env, (LongBuffer) x.get("char_ids"),   new long[]{1, T, cl}),
            "char_mask", OnnxTensor.createTensor(env, (FloatBuffer) x.get("char_mask"), new long[]{1, T, cl}),
            "feats",     OnnxTensor.createTensor(env, (FloatBuffer) x.get("feats"),     new long[]{1, T, fd}),
            "mask",      OnnxTensor.createTensor(env, (FloatBuffer) x.get("mask"),      new long[]{1, T, 1}));
          try (OrtSession.Result r = s.run(feed)) {
            for (float[] row : ((float[][][]) r.get("logits").get().getValue())[0]) labels.add(row[1] > row[0] ? 1L : 0L);   // [1][T][2]
          } finally { for (OnnxTensor t : feed.values()) t.close(); }
        }
        String bad = !sylls.equals(strings(c.get("syllables"))) ? "syllables" : !sizes.equals(longs(c.get("chunks"))) ? "chunks"
            : inputs.keySet().stream().filter(k -> !inputs.get(k).equals(longs(c.get(k)))).findFirst().orElse(
                !labels.equals(longs(c.get("labels"))) ? "labels" : !Featurize.words(sylls, labels, breaks).equals(strings(c.get("words"))) ? "words" : null);
        if (bad != null) { System.err.println(bad + " mismatch: " + c.get("text")); fail++; }
      }
    }
    System.out.println("java parity: " + cases.size() + " cases, " + fx.getAsJsonArray("oov").size() + " OOV probes, " + fail + " failures");
    System.exit(fail > 0 ? 1 : 0);
  }
}
