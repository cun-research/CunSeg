// docs/ONNX_CONTRACT.md in Java: text -> syllables -> model inputs, and raw argmax -> words.
// java.util.regex works on code points, so characters above U+FFFF need no special care here.
import com.google.gson.*;
import org.bouncycastle.crypto.digests.Blake2bDigest;
import java.nio.*;
import java.nio.charset.StandardCharsets;
import java.text.Normalizer;
import java.util.*;
import java.util.regex.*;
import java.util.stream.Collectors;

public class Featurize {
  static final String LEAD = "([{“‘„‚‹「『《【〝\"'`«*#", TRAIL = ".,;:?!)]}%”’›」』》】〞\"»*`";
  static final Set<String> ABBREV_DOT = set("BT Co Corp Dr Inc Ltd MISS MR MRS MS Miss Mr Mrs Ms Ng Prof St TBT TP TT Th Tp v.v");
  static final Set<String> FILE_EXT = set("doc docx xls xlsx ppt pptx pdf txt csv jpg jpeg png gif zip rar mp3 mp4 html exe apk psd ai com vn net org");
  static final Set<String> FUNCTION = set("bị bởi cho có các cách cùng của hoặc hơn khi không là mà một những nhiều nhất này nên nếu "
      + "phải ra rất sau sẽ theo thì trong trên tại và vào về với xem đang đã được đến để ở");
  static final Pattern VOWEL = Pattern.compile("[aàáãảạăằắẵẳặâầấẫẩậeèéẽẻẹêềếễểệiìíĩỉịoòóõỏọôồốỗổộơờớỡởợuùúũủụưừứữửựyỳýỹỷỵ]");

  // A lookbehind of java.util.regex steps back one UTF-16 unit unless its text holds a char above U+FFFF. So the classes
  // used there name one of their own members: U+10000 is a letter, U+1D7CE a decimal digit.
  static final String WORD = "\\p{L}\\p{N}_\uD800\uDC00", W = "[" + WORD + "]", D = "[\\p{Nd}\uD835\uDFCE]", NOT_D = "[\\P{Nd}\uD800\uDC00]";
  static final String EMOJI = "\\x{2190}-\\x{2bff}\\x{1f000}-\\x{1faff}\\x{fe0f}";
  // Same matches as TAIL in the contract, written without backtracking: java.util.regex recurses per char otherwise.
  static final String END = "\\p{L}\\p{N}_/#=&%+~\\-", TAIL = "(?:[^<>\"`|{}“”()\\[\\]" + END + "]*+(?:[" + END + "]++|\\([^()]*+\\)))++";
  static final Pattern SPACE = Pattern.compile("[\\t-\\r\\x1c-\\x20\\x{85}\\p{Z}]+");
  static final Pattern ATOM = Pattern.compile("(?:https?|ftp)://" + TAIL + "|www\\." + TAIL + "|[\\p{L}\\p{N}_.+\\-]+@[A-Za-z0-9\\-]++(?:\\.[A-Za-z0-9\\-]++)++"
      + "|(?<![" + WORD + ".@\\-])[A-Za-z0-9\\-]+(?:\\.[A-Za-z0-9\\-]+)*\\.[a-z]{2,6}(?!" + W + ")(?:/(?:" + TAIL + ")?)?"
      + "|(?<![" + WORD + "@])@" + W + "++(?:\\." + W + "++)*+");
  static final Pattern CUT = Pattern.compile("\\.{2,}|-{2,}|\\.(?=[^\\p{L}\\p{N}_])|[;!?…\"“”„«»()\\[\\]{}|<>=`]"
      + "|(?<!" + D + ")[,—–*]|[,—–*](?!" + D + ")|(?<=" + NOT_D + "):|^:(?=..)|(?<=" + D + "):(?!" + D + ")"
      + "|^[\\-+](?=[\\p{L}\\p{Nl}\\p{No}])|(?<=" + W + ")[\\-/]\\z|[" + EMOJI + "][" + EMOJI + "\\x{200d}]*");
  static final Pattern ZERO_WIDTH = Pattern.compile("[\\x{ad}\\x{200b}-\\x{200d}\\x{2060}\\x{feff}]");
  static final Pattern LONG_RUN = Pattern.compile("([\\p{L}\\p{Nl}\\p{No}])\\1{2,}");
  static final String MARKS = "!-/:-@\\[-`{-~\\x{a1}\\x{ab}\\x{b7}\\x{bb}\\x{bf}\\x{2010}-\\x{2027}\\x{2030}-\\x{203b}\\x{3001}-\\x{301f}";
  static final Pattern MARK = Pattern.compile("\\.{2,}|[" + MARKS + "]|[^" + MARKS + "]+");

  static Set<String> set(String words) { return Set.of(words.split(" ")); }
  static int length(String s) { return s.codePointCount(0, s.length()); }
  static String nfc(String s) { return Normalizer.normalize(s, Normalizer.Form.NFC); }
  /** Full Unicode lowercase. The final sigma is done here: toLowerCase only looks for it inside a BreakIterator word. */
  static String lower(String s) {
    if (s.indexOf('Σ') < 0) return s.toLowerCase(Locale.ROOT);
    int[] c = s.codePoints().toArray();
    for (int k = 0; k < c.length; k++) if (c[k] == 'Σ') c[k] = casedNext(c, k, -1) && !casedNext(c, k, 1) ? 'ς' : 'σ';
    return new String(c, 0, c.length).toLowerCase(Locale.ROOT);
  }
  /** Is the nearest char that is not Case_Ignorable, in direction d, a cased one? */
  static boolean casedNext(int[] c, int k, int d) {
    do k += d; while (k >= 0 && k < c.length && ("'.:··՟״‘’․‧︓﹒﹕＇．：".indexOf(c[k]) >= 0 || (1 << Character.getType(c[k]) & (1 << Character.NON_SPACING_MARK
        | 1 << Character.ENCLOSING_MARK | 1 << Character.FORMAT | 1 << Character.MODIFIER_LETTER | 1 << Character.MODIFIER_SYMBOL)) != 0));
    return k >= 0 && k < c.length && (Character.isUpperCase(c[k]) || Character.isLowerCase(c[k]) || Character.isTitleCase(c[k]));
  }

  // ---- character classes ----

  static boolean alnum(int c) {
    int t = Character.getType(c);
    return Character.isLetter(c) || t == Character.DECIMAL_DIGIT_NUMBER || t == Character.LETTER_NUMBER || t == Character.OTHER_NUMBER;
  }
  /** Numeric_Type Decimal or Digit: "²" and "①" count, "½" does not. */
  static boolean digit(int c) {
    return Character.isDigit(c) || c == 0xb2 || c == 0xb3 || c == 0xb9 || in(c, 0x1369, 0x1371) || c == 0x19da || c == 0x2070 || in(c, 0x2074, 0x2079)
        || in(c, 0x2080, 0x2089) || in(c, 0x2460, 0x2468) || in(c, 0x2474, 0x247c) || in(c, 0x2488, 0x2490) || c == 0x24ea || in(c, 0x24f5, 0x24fd)
        || c == 0x24ff || in(c, 0x2776, 0x277e) || in(c, 0x2780, 0x2788) || in(c, 0x278a, 0x2792) || in(c, 0x10a40, 0x10a43)
        || in(c, 0x10e60, 0x10e68) || in(c, 0x11052, 0x1105a) || in(c, 0x1f100, 0x1f10a);
  }
  static boolean in(int c, int a, int b) { return a <= c && c <= b; }
  static boolean isUpper(String s) {
    return s.codePoints().anyMatch(Character::isUpperCase) && s.codePoints().noneMatch(c -> Character.isLowerCase(c) || Character.isTitleCase(c));
  }
  static boolean isLower(String s) {
    return s.codePoints().anyMatch(Character::isLowerCase) && s.codePoints().noneMatch(c -> Character.isUpperCase(c) || Character.isTitleCase(c));
  }
  /** Capitals only open a cased run, lowercase letters only continue one. */
  static boolean isTitle(String s) {
    boolean inside = false, any = false;
    for (int c : s.codePoints().toArray()) {
      boolean up = Character.isUpperCase(c) || Character.isTitleCase(c), low = Character.isLowerCase(c);
      if ((up && inside) || (low && !inside)) return false;
      inside = up || low;
      any |= inside;
    }
    return any;
  }

  // ---- step 3: syllables ----

  static String lettersBefore(String s, int k) {
    int a = k;
    while (a > 0 && Character.isLetter(s.codePointBefore(a))) a -= Character.charCount(s.codePointBefore(a));
    return s.substring(a, k);
  }
  static String lettersAfter(String s, int k) {
    int b = k;
    while (b < s.length() && Character.isLetter(s.codePointAt(b))) b += Character.charCount(s.codePointAt(b));
    return s.substring(k, b);
  }

  /** "đẹp.Mai", "1.Mở": the dot at k ends a sentence or a list number. Not "TP.HCM", "Mr.Vũ", "U.S.A", "main.py". */
  static boolean sentenceDot(String core, int k) {
    String left = lettersBefore(core, k), right = lettersAfter(core, k + 1);
    if (length(left) > 1 && !isUpper(left) && VOWEL.matcher(lower(left)).find()) {
      boolean ascii = right.chars().allMatch(c -> c < 128);
      if (!right.isEmpty() && Character.isUpperCase(right.codePointAt(0))) return !isUpper(right) || (length(right) == 1 && !ascii);
      return !right.isEmpty() && !(ascii && left.chars().allMatch(c -> c < 128)) && !FILE_EXT.contains(right);
    }
    if (length(right) < 2 || !isTitle(right)) return false;
    for (int i = 0; i < k; i += Character.charCount(core.codePointAt(i))) if (!digit(core.codePointAt(i))) return false;
    return true;
  }

  /** và/hoặc, đồng/tháng: the slash at k is a boundary. Not km/h, 24/7, 15/2020/NĐ-CP. */
  static boolean slash(String core, int k, boolean hasDigit) {
    String left = lettersBefore(core, k), right = lettersAfter(core, k + 1);
    if (core.startsWith("-", k + 1 + right.length())) return false;
    boolean l = length(left) > 1, r = length(right) > 1, word = (l && isLower(left)) || (r && isLower(right));
    return (l && r && (word || !hasDigit)) || (word && ("0123456789%".indexOf(core.charAt(k - 1)) >= 0 || digit(core.codePointAt(k + 1))));
  }

  /** {start, end} of every mark cut out of the core, in order. */
  static List<int[]> cuts(String core) {
    List<int[]> out = new ArrayList<>();
    for (Matcher m = CUT.matcher(core); m.find(); ) out.add(new int[]{m.start(), m.end()});
    boolean hasDigit = core.codePoints().anyMatch(Featurize::digit);
    for (int k = 0; k < core.length() - 1; k++) {
      char c = core.charAt(k);
      if (c == '.' ? sentenceDot(core, k) : c == '/' && k > 0 && slash(core, k, hasDigit)) out.add(new int[]{k, k + 1});
    }
    out.sort(Comparator.comparingInt(x -> x[0]));
    return out;
  }

  static void add(List<String> out, String s) { if (!s.isEmpty()) out.add(s); }

  /** A piece of a token without atoms: LEAD run, core with its cuts, TRAIL run. */
  static void edgeSplit(String t, List<String> out) {
    int i = 0, j = t.length();
    while (i < j && LEAD.indexOf(t.charAt(i)) >= 0) i++;
    while (j > i && TRAIL.indexOf(t.charAt(j - 1)) >= 0) j--;
    if (i < j && j < t.length() && ((t.charAt(j) == '%' && in(t.charAt(j - 1), '0', '9')) || (t.charAt(j) == '.' && ABBREV_DOT.contains(t.substring(i, j))))) j++;
    String core = t.substring(i, j);
    add(out, t.substring(0, i));
    int p = 0;
    if (core.codePoints().anyMatch(Featurize::alnum) && !core.codePoints().allMatch(Featurize::alnum)) {
      for (int[] c : cuts(core)) { add(out, core.substring(p, c[0])); add(out, core.substring(c[0], c[1])); p = c[1]; }
    }
    add(out, core.substring(p));
    add(out, t.substring(j));
  }

  public static List<String> splitSyllables(String text) {
    List<String> out = new ArrayList<>();
    for (String t : SPACE.split(nfc(text))) {
      int p = 0;
      if (length(t) <= 2048 && (t.contains(".") || t.contains("@") || t.contains("://"))) {
        for (Matcher m = ATOM.matcher(t); m.find(); p = m.end()) { edgeSplit(t.substring(p, m.start()), out); out.add(m.group()); }
      }
      edgeSplit(t.substring(p), out);
    }
    return out;
  }

  // ---- step 5: chunks and line starts ----

  /** Syllables that open a new line, unless that line starts with a lowercase letter. */
  public static Set<Integer> lineStarts(String text) {
    Set<Integer> out = new HashSet<>();
    int n = 0;
    for (String line : text.split("\n")) {
      List<String> s = splitSyllables(line);
      if (n > 0 && !s.isEmpty() && !Character.isLowerCase(s.get(0).codePointAt(0))) out.add(n);
      n += s.size();
    }
    return out;
  }

  public static List<List<String>> chunks(List<String> sylls, Set<Integer> breaks, int limit) {
    List<List<String>> out = new ArrayList<>();
    int start = 0;
    for (int i = 0; i < sylls.size(); i++) {
      if (breaks.contains(i) && i > start) { out.add(sylls.subList(start, i)); start = i; }
      int n = i + 1 - start;
      if (n >= limit || (n >= 16 && Set.of(".", "?", "!").contains(sylls.get(i)))) { out.add(sylls.subList(start, i + 1)); start = i + 1; }
    }
    if (start < sylls.size()) out.add(sylls.subList(start, sylls.size()));
    return out;
  }

  // ---- steps 6 and 4: model view, ids and features ----

  /** Title Every Word, rAnDoM and ALL CAPS text: the model gets the lowercase syllables, the output keeps the surface. */
  public static List<String> modelView(List<String> sylls) {
    int n = 0, title = 0, mixed = 0, lead = 0, upper = 0;
    for (int i = 0; i < sylls.size(); i++) {
      String s = sylls.get(i);
      if (!s.codePoints().allMatch(Character::isLetter)) continue;
      n++;
      String rest = s.substring(s.offsetByCodePoints(0, 1));
      if (rest.isEmpty() || isLower(rest)) {
        if (!Character.isUpperCase(s.codePointAt(0))) continue;
        title++;
        if (i > 0 && FUNCTION.contains(lower(s))) lead++;
      } else if (isUpper(s)) upper++;
      else if (!s.equals(lower(s))) mixed++;   // not 中文: no case
    }
    boolean flat = (mixed >= 3 && 5 * mixed >= n) || (upper >= 4 && 5 * upper >= 4 * n) || (lead > 0 && n >= 5 && 5 * title >= 3 * n);
    return flat ? sylls.stream().map(Featurize::lower).collect(Collectors.toList()) : sylls;
  }

  public static float[] syllableFeats(String s) {
    int[] c = s.codePoints().toArray(), low = lower(s).codePoints().toArray();
    boolean d = s.codePoints().anyMatch(Featurize::digit), a = s.codePoints().anyMatch(Character::isLetter);
    boolean title = c.length > 0 && Character.isUpperCase(c[0]) && (Arrays.equals(c, 1, c.length, low, 1, low.length) || !isUpper(s));
    boolean[] f = {d, !Arrays.stream(low).allMatch(Featurize::alnum), title, c.length > 1 && isUpper(s), d && a,
        c.length > 2 && Arrays.stream(c, 1, c.length - 1).anyMatch(x -> x == '-')};
    float[] out = new float[6];
    for (int i = 0; i < 6; i++) out[i] = f[i] ? 1 : 0;
    return out;
  }

  public static long oovId(String lower, long nVocab, long buckets) {
    byte[] in = lower.getBytes(StandardCharsets.UTF_8), d = new byte[8];
    Blake2bDigest h = new Blake2bDigest(64); h.update(in, 0, in.length); h.doFinal(d, 0);
    long v = ByteBuffer.wrap(d).order(ByteOrder.LITTLE_ENDIAN).getLong();
    return 1 + nVocab + Long.remainderUnsigned(v, buckets);
  }

  /** Lookup form: lowercase; "quáaaa" becomes "quá" when only that is a known syllable. */
  static String lookupForm(String clean, JsonObject vocab) {
    String low = lower(nfc(clean));
    if (vocab.has(low)) return low;
    String s = LONG_RUN.matcher(low).replaceAll("$1");
    if (!s.equals(low) && !vocab.has(s)) {
      int last = s.offsetByCodePoints(s.length(), -1);
      if (last > 0 && Normalizer.normalize(s.substring(s.offsetByCodePoints(last, -1), last), Normalizer.Form.NFD).codePointAt(0) == s.codePointAt(last)) s = s.substring(0, last);
    }
    return vocab.has(s) ? s : low;
  }

  /** Model inputs of one chunk (batch 1), model view included: syll_ids, char_ids, char_mask, feats, mask. */
  public static Map<String, Buffer> encode(List<String> chunk, JsonObject vocab) {
    JsonObject syll = vocab.getAsJsonObject("syll"), chars = vocab.getAsJsonObject("chars");
    int T = chunk.size(), C = vocab.get("max_chars").getAsInt(), t = 0;
    long[] ids = new long[T], charIds = new long[T * C];
    float[] charMask = new float[T * C], feats = new float[T * 6], mask = new float[T];
    for (String s : modelView(chunk)) {
      String clean = ZERO_WIDTH.matcher(s).replaceAll("");
      if (clean.isEmpty()) clean = s;
      String low = lookupForm(clean, syll), key = nfc(low);
      ids[t] = syll.has(key) ? syll.get(key).getAsLong() : oovId(key, syll.size(), vocab.get("hash_buckets").getAsLong());
      int k = t * C;
      for (int c : low.codePoints().limit(C).toArray()) {
        JsonElement id = chars.get(Character.toString(c));
        charIds[k] = id == null ? 0 : id.getAsLong();
        charMask[k++] = 1;
      }
      System.arraycopy(syllableFeats(clean), 0, feats, t * 6, 6);
      mask[t++] = 1;
    }
    return Map.of("syll_ids", LongBuffer.wrap(ids), "char_ids", LongBuffer.wrap(charIds), "char_mask", FloatBuffer.wrap(charMask),
        "feats", FloatBuffer.wrap(feats), "mask", FloatBuffer.wrap(mask));
  }

  // ---- decoding ----

  static boolean punctOnly(String s) { return s.codePoints().noneMatch(Featurize::alnum); }
  static boolean endsGlued(String s) { return (s.endsWith("%") || s.endsWith(".")) && !punctOnly(s); }

  /** labels: raw argmax per syllable, 1 = continue the word. */
  public static List<String> words(List<String> sylls, List<Long> labels, Set<Integer> breaks) {
    List<String> out = new ArrayList<>();
    for (int i = 0, end; i < sylls.size(); i = end) {
      for (end = i + 1; end < sylls.size(); end++) {
        String s = sylls.get(end), prev = sylls.get(end - 1);
        if (labels.get(end) == 0 || breaks.contains(end) || punctOnly(s) || punctOnly(prev) || endsGlued(prev)
            || prev.contains("://") || s.contains("://")) break;
      }
      String w = String.join("_", sylls.subList(i, end));
      if (punctOnly(w)) {
        for (Matcher m = MARK.matcher(w); m.find(); ) out.add(m.group());
      } else {
        int n = w.length();
        while (w.charAt(n - 1) == '…' || w.charAt(n - 1) == '\'') n--;
        out.add(w.substring(0, n));
        for (; n < w.length(); n++) out.add(w.substring(n, n + 1));
      }
    }
    return out;
  }
}
