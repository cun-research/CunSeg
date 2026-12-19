// Parity harness: runs the shipped ONNX model on ../fixture.json inputs (made by
// examples/make_fixture.py from the Python reference) and checks argmax + OOV ids.
//   ./run.sh                   (exit 0 = identical to the reference)
import ai.onnxruntime.*;
import com.google.gson.*;
import org.bouncycastle.crypto.digests.Blake2bDigest;
import java.nio.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

public class Parity {
  static long oovId(String lower, long nVocab, long buckets) {
    byte[] in = lower.getBytes(StandardCharsets.UTF_8), d = new byte[8];
    Blake2bDigest h = new Blake2bDigest(64); h.update(in, 0, in.length); h.doFinal(d, 0);
    long v = ByteBuffer.wrap(d).order(ByteOrder.LITTLE_ENDIAN).getLong();
    return 1 + nVocab + Long.remainderUnsigned(v, buckets);
  }
  static long[] ints(JsonElement e) { JsonArray a = e.getAsJsonArray(); long[] r = new long[a.size()]; for (int i = 0; i < r.length; i++) r[i] = a.get(i).getAsLong(); return r; }
  static float[] floats(JsonElement e) { JsonArray a = e.getAsJsonArray(); float[] r = new float[a.size()]; for (int i = 0; i < r.length; i++) r[i] = a.get(i).getAsFloat(); return r; }

  public static void main(String[] args) throws Exception {
    Path root = Paths.get(args.length > 0 ? args[0] : "../..");
    JsonObject fx = JsonParser.parseString(Files.readString(root.resolve("examples/fixture.json"))).getAsJsonObject();
    int fail = 0;
    for (JsonElement pe : fx.getAsJsonArray("oov")) {
      JsonObject p = pe.getAsJsonObject();
      long got = oovId(p.get("lower").getAsString(), p.get("n_vocab").getAsLong(), p.get("buckets").getAsLong());
      if (got != p.get("id").getAsLong()) { System.err.println("OOV mismatch " + p.get("lower") + ": " + got); fail++; }
    }
    int fd = fx.get("feat_dim").getAsInt(), cl = fx.get("char_len").getAsInt();
    OrtEnvironment env = OrtEnvironment.getEnvironment();
    OrtSession.SessionOptions so = new OrtSession.SessionOptions(); so.setIntraOpNumThreads(1);
    JsonArray cases = fx.getAsJsonArray("cases");
    try (OrtSession s = env.createSession(root.resolve(fx.get("model").getAsString()).toString(), so)) {
      for (JsonElement ce : cases) {
        JsonObject c = ce.getAsJsonObject();
        long T = c.get("T").getAsLong();
        Map<String, OnnxTensor> feed = Map.of(
          "syll_ids",  OnnxTensor.createTensor(env, LongBuffer.wrap(ints(c.get("syll_ids"))),     new long[]{1, T}),
          "char_ids",  OnnxTensor.createTensor(env, LongBuffer.wrap(ints(c.get("char_ids"))),     new long[]{1, T, cl}),
          "char_mask", OnnxTensor.createTensor(env, FloatBuffer.wrap(floats(c.get("char_mask"))), new long[]{1, T, cl}),
          "feats",     OnnxTensor.createTensor(env, FloatBuffer.wrap(floats(c.get("feats"))),     new long[]{1, T, fd}),
          "mask",      OnnxTensor.createTensor(env, FloatBuffer.wrap(floats(c.get("mask"))),      new long[]{1, T, 1}));
        try (OrtSession.Result r = s.run(feed)) {
          for (JsonElement ne : fx.getAsJsonArray("outputs")) {
            String name = ne.getAsString();
            float[][][] out = (float[][][]) r.get(name).get().getValue();   // [1][T][K]
            long[] want = ints(c.getAsJsonObject("argmax").get(name));
            for (int i = 0; i < T; i++) {
              int b = 0;
              for (int k = 1; k < out[0][i].length; k++) if (out[0][i][k] > out[0][i][b]) b = k;
              if (b != want[i]) { System.err.println(name + " mismatch: " + c.get("text")); fail++; break; }
            }
          }
        } finally { for (OnnxTensor t : feed.values()) t.close(); }
      }
    }
    System.out.println("java parity: " + cases.size() + " cases, " + fx.getAsJsonArray("oov").size() + " OOV probes, " + fail + " failures");
    System.exit(fail > 0 ? 1 : 0);
  }
}
