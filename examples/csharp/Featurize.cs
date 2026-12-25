// docs/ONNX_CONTRACT.md in C#: text -> syllables -> model inputs, and raw argmax -> words.
// Strings in and out are UTF-16. .NET regexes see a character above U+FFFF as two units of no letter class, so the
// splitter works on a "shadow" of the token: one char per code point, astral ones replaced by a BMP char of the same class.
using System.Buffers.Binary;
using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;
using Blake2Fast;

record Vocab(Dictionary<string, long> syll, Dictionary<string, long> chars, ulong hash_buckets, int max_chars);

record Encoded(long[] SyllIds, long[] CharIds, float[] CharMask, float[] Feats, float[] Mask);

static class Featurize {
    const string Lead = "([{“‘„‚‹「『《【〝\"'`«*#", Trail = ".,;:?!)]}%”’›」』》】〞\"»*`";
    const string W = @"[\p{L}\p{N}_]", Emoji = @"\u2190-\u2bff\ufe0f";   // shadow: U+1F000-1FAFF is inside this range too
    static readonly HashSet<string> AbbrevDot = Set("BT Co Corp Dr Inc Ltd MISS MR MRS MS Miss Mr Mrs Ms Ng Prof St TBT TP TT Th Tp v.v");
    static readonly HashSet<string> FileExt = Set("doc docx xls xlsx ppt pptx pdf txt csv jpg jpeg png gif zip rar mp3 mp4 html exe apk psd ai com vn net org");
    static readonly HashSet<string> Function = Set("bị bởi cho có các cách cùng của hoặc hơn khi không là mà một những nhiều nhất này nên nếu "
        + "phải ra rất sau sẽ theo thì trong trên tại và vào về với xem đang đã được đến để ở");
    const string Vowels = "aàáãảạăằắẵẳặâầấẫẩậeèéẽẻẹêềếễểệiìíĩỉịoòóõỏọôồốỗổộơờớỡởợuùúũủụưừứữửựyỳýỹỷỵ";

    const string Tail = @"(?:[^<>""`|{}“”()\[\]]|\([^()]*\))*(?:[\p{L}\p{N}_/#=&%+~\-]|\([^()]*\))";
    static readonly Regex Token = new(@"[^\s\x1c-\x1f]+"), LongRun = new(@"([\p{L}\p{Nl}\p{No}])\1{2,}");
    static readonly Regex Atom = new($@"(?:https?|ftp)://{Tail}|www\.{Tail}|[\p{{L}}\p{{N}}_.+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+"
        + $@"|(?<![\p{{L}}\p{{N}}_.@\-])[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[a-z]{{2,6}}(?!{W})(?:/(?:{Tail})?)?"
        + $@"|(?<![\p{{L}}\p{{N}}_@])@{W}+(?:\.{W}+)*");
    static readonly Regex Cut = new(@"\.{2,}|-{2,}|\.(?=[^\p{L}\p{N}_])|[;!?…""“”„«»()\[\]{}|<>=`]"
        + @"|(?<!\p{Nd})[,—–*]|[,—–*](?!\p{Nd})|(?<=\P{Nd}):|^:(?=..)|(?<=\p{Nd}):(?!\p{Nd})"
        + $@"|^[\-+](?=[\p{{L}}\p{{Nl}}\p{{No}}])|(?<={W})[\-/]\z|[{Emoji}][{Emoji}\u200d]*");
    static readonly Regex Mark = new(@"\.{2,}|[" + Marks + "]|[^" + Marks + "]+");
    const string Marks = @"!-/:-@\[-`{-~\u00a1\u00ab\u00b7\u00bb\u00bf\u2010-\u2027\u2030-\u203b\u3001-\u301f";

    static HashSet<string> Set(string words) => new(words.Split(' '));

    // ---- character classes ----

    static bool Letter(Rune r) => Rune.IsLetter(r);
    static bool Alnum(Rune r) => Rune.IsLetter(r) || Rune.IsNumber(r);
    /// Numeric_Type Decimal or Digit: "²" and "①" count, "½" does not.
    static bool Digit(Rune r) => CharUnicodeInfo.GetDigitValue(r.ToString(), 0) >= 0;
    static bool Title(Rune r) => Rune.GetUnicodeCategory(r) == UnicodeCategory.TitlecaseLetter;
    // Unicode Lowercase / Uppercase: the general category plus Other_Lowercase / Other_Uppercase, which .NET does not expose.
    static bool Lower(Rune r) => Rune.IsLower(r) || r.Value is 0xaa or 0xba or (>= 0x2b0 and <= 0x2b8) or 0x2c0 or 0x2c1 or (>= 0x2e0 and <= 0x2e4)
        or 0x345 or 0x37a or 0x10fc or (>= 0x1d2c and <= 0x1d6a) or 0x1d78 or (>= 0x1d9b and <= 0x1dbf) or 0x2071 or 0x207f
        or (>= 0x2090 and <= 0x209c) or (>= 0x2170 and <= 0x217f) or (>= 0x24d0 and <= 0x24e9) or 0x2c7c or 0x2c7d or 0xa69c or 0xa69d
        or 0xa770 or (>= 0xa7f2 and <= 0xa7f4) or 0xa7f8 or 0xa7f9 or (>= 0xab5c and <= 0xab5f) or 0xab69 or 0x10780
        or (>= 0x10783 and <= 0x10785) or (>= 0x10787 and <= 0x107b0) or (>= 0x107b2 and <= 0x107ba) or (>= 0x1e030 and <= 0x1e06d);
    static bool Upper(Rune r) => Rune.IsUpper(r) || r.Value is (>= 0x2160 and <= 0x216f) or (>= 0x24b6 and <= 0x24cf)
        or (>= 0x1f130 and <= 0x1f149) or (>= 0x1f150 and <= 0x1f169) or (>= 0x1f170 and <= 0x1f189);

    static bool IsUpper(string s) => s.EnumerateRunes().Any(Upper) && !s.EnumerateRunes().Any(r => Lower(r) || Title(r));
    static bool IsLower(string s) => s.EnumerateRunes().Any(Lower) && !s.EnumerateRunes().Any(r => Upper(r) || Title(r));
    /// Capitals only open a cased run, lowercase letters only continue one.
    static bool IsTitle(string s) {
        bool inside = false, any = false;
        foreach (var r in s.EnumerateRunes()) {
            bool up = Upper(r) || Title(r), low = Lower(r);
            if ((up && inside) || (low && !inside)) return false;
            inside = up || low;
            any |= inside;
        }
        return any;
    }

    // Unicode Final_Sigma: is the first char that is not Case_Ignorable a cased one?
    static bool CasedFirst(IEnumerable<Rune> s) {
        var r = s.SkipWhile(r => Rune.GetUnicodeCategory(r) is UnicodeCategory.NonSpacingMark or UnicodeCategory.EnclosingMark or UnicodeCategory.Format
            or UnicodeCategory.ModifierLetter or UnicodeCategory.ModifierSymbol || "'.:··՟״‘’․‧︓﹒﹕＇．：".Contains(r.ToString())).FirstOrDefault();
        return Upper(r) || Lower(r) || Title(r);
    }

    /// Full Unicode lowercase: ToLowerInvariant plus the two special cases, "İ" and the final sigma.
    public static string ToLower(string s) {
        if (s.Contains('İ')) s = s.Replace("İ", "i\u0307");
        if (s.Contains('Σ')) {
            var r = s.EnumerateRunes().ToArray();
            for (int k = 0; k < r.Length; k++)
                if (r[k].Value == 'Σ' && CasedFirst(r.Take(k).Reverse()) && !CasedFirst(r.Skip(k + 1))) r[k] = new Rune('ς');
            s = string.Concat(r);
        }
        return s.ToLowerInvariant();
    }

    // ---- step 3: syllables ----

    static char Shadow(Rune r) {
        if (r.IsBmp) return (char)r.Value;
        bool emoji = r.Value is >= 0x1f000 and <= 0x1faff;
        if (Rune.IsNumber(r)) return Rune.GetUnicodeCategory(r) == UnicodeCategory.DecimalDigitNumber ? '٠' : Digit(r) ? (emoji ? '①' : '⁴') : emoji ? '⑩' : '¼';
        if (Rune.IsLetter(r)) return Title(r) ? 'ǅ' : Upper(r) ? 'Ƿ' : Lower(r) ? 'ƿ' : 'ƻ';
        return emoji ? '←' : '\ufffd';
    }

    static bool IsAlnum(char c) => char.IsLetter(c) || char.IsNumber(c);

    static (string left, string right) Runs(string core, int k) {
        int a = k, b = k + 1;
        while (a > 0 && char.IsLetter(core[a - 1])) a--;
        while (b < core.Length && char.IsLetter(core[b])) b++;
        return (core[a..k], core[(k + 1)..b]);
    }

    // "đẹp.Mai", "1.Mở": the dot ends a sentence or a list number. Not "TP.HCM", "Mr.Vũ", "U.S.A", "main.py".
    static bool SentenceDot(string left, string right, ReadOnlySpan<char> head) {
        if (left.Length > 1 && !IsUpper(left) && ToLower(left).AsSpan().IndexOfAny(Vowels) >= 0) {
            if (right != "" && Upper(new Rune(right[0]))) return !IsUpper(right) || (right.Length == 1 && !char.IsAscii(right[0]));
            return right != "" && !Ascii.IsValid(left + right) && !FileExt.Contains(right);
        }
        if (right.Length < 2 || !IsTitle(right)) return false;
        foreach (char c in head) if (!Digit(new Rune(c))) return false;
        return true;
    }

    static bool Slash(string core, int k, bool hasDigit) {
        var (left, right) = Runs(core, k);
        int after = k + 1 + right.Length;
        if (after < core.Length && core[after] == '-') return false;   // 115/2015/nđ-cp
        bool l = left.Length > 1, r = right.Length > 1, word = (l && IsLower(left)) || (r && IsLower(right));
        return (l && r && (word || !hasDigit)) || (word && (char.IsAsciiDigit(core[k - 1]) || core[k - 1] == '%' || Digit(new Rune(core[k + 1]))));
    }

    /// (start, end) of every mark cut out of the core, in order.
    static List<(int, int)> Cuts(string core) {
        var cuts = Cut.Matches(core).Select(m => (m.Index, m.Index + m.Length)).ToList();
        bool hasDigit = core.Any(c => Digit(new Rune(c)));
        for (int k = 0; k < core.Length - 1; k++) {
            if (core[k] == '/' && k > 0 && Slash(core, k, hasDigit)) cuts.Add((k, k + 1));
            if (core[k] != '.') continue;
            var (left, right) = Runs(core, k);
            if (SentenceDot(left, right, core.AsSpan(0, k))) cuts.Add((k, k + 1));
        }
        cuts.Sort();
        return cuts;
    }

    /// Cut points of a token piece without atoms: LEAD run, core with its cuts, TRAIL run. Empty pieces are dropped later.
    static void EdgeSplit(string token, int from, int to, List<int> points) {
        string t = token[from..to];
        int i = 0, j = t.Length;
        while (i < j && Lead.Contains(t[i])) i++;
        while (j > i && Trail.Contains(t[j - 1])) j--;
        if (i < j && j < t.Length && ((t[j] == '%' && char.IsAsciiDigit(t[j - 1])) || (t[j] == '.' && AbbrevDot.Contains(t[i..j])))) j++;
        points.Add(from + i);
        string core = t[i..j];
        if (core.Any(IsAlnum) && !core.All(IsAlnum))
            foreach (var (s, e) in Cuts(core)) { points.Add(from + i + s); points.Add(from + i + e); }
        points.Add(from + j);
        points.Add(to);
    }

    public static List<string> SplitSyllables(string text) {
        var result = new List<string>();
        foreach (Match m in Token.Matches(text.Normalize(NormalizationForm.FormC))) {
            var runes = m.Value.EnumerateRunes().ToArray();
            string t = string.Concat(runes.Select(Shadow));
            var points = new List<int>();   // code point indexes where a syllable ends
            int p = 0;
            if (t.Length <= 2048 && (t.Contains('.') || t.Contains('@') || t.Contains("://")))
                foreach (Match a in Atom.Matches(t)) {
                    EdgeSplit(t, p, a.Index, points);
                    p = a.Index + a.Length;
                    points.Add(p);
                }
            EdgeSplit(t, p, t.Length, points);
            p = 0;
            foreach (int e in points) {
                if (e > p) result.Add(string.Concat(runes[p..e]));
                p = e;
            }
        }
        return result;
    }

    // ---- step 5: chunks and line starts ----

    /// Syllables that open a new line, unless that line starts with a lowercase letter.
    public static HashSet<int> LineStarts(string text) {
        var starts = new HashSet<int>();
        int n = 0;
        foreach (var line in text.Split('\n')) {
            var s = SplitSyllables(line);
            if (n > 0 && s.Count > 0 && !Lower(s[0].EnumerateRunes().First())) starts.Add(n);
            n += s.Count;
        }
        return starts;
    }

    public static List<List<string>> Chunks(List<string> sylls, HashSet<int> breaks, int limit = 512) {
        var chunks = new List<List<string>>();
        var cur = new List<string>();
        for (int i = 0; i < sylls.Count; i++) {
            if (breaks.Contains(i) && cur.Count > 0) { chunks.Add(cur); cur = new(); }
            cur.Add(sylls[i]);
            if (cur.Count >= limit || (cur.Count >= 16 && sylls[i] is "." or "?" or "!")) { chunks.Add(cur); cur = new(); }
        }
        if (cur.Count > 0) chunks.Add(cur);
        return chunks;
    }

    // ---- steps 6 and 4: model view, ids and features ----

    /// Title Every Word, rAnDoM and ALL CAPS text: the model gets the lowercase syllables, the output keeps the surface.
    public static List<string> ModelView(List<string> sylls) {
        int n = 0, title = 0, mixed = 0, lead = 0, upper = 0;
        for (int i = 0; i < sylls.Count; i++) {
            string s = sylls[i];
            if (!s.EnumerateRunes().All(Letter)) continue;
            n++;
            var first = s.EnumerateRunes().First();
            string rest = s[first.Utf16SequenceLength..];
            if (rest == "" || IsLower(rest)) {
                if (!Upper(first)) continue;
                title++;
                if (i > 0 && Function.Contains(ToLower(s))) lead++;
            } else if (IsUpper(s)) upper++;
            else if (s != ToLower(s)) mixed++;   // not 中文: no case
        }
        bool flat = (mixed >= 3 && 5 * mixed >= n) || (upper >= 4 && 5 * upper >= 4 * n) || (lead > 0 && n >= 5 && 5 * title >= 3 * n);
        return flat ? sylls.Select(ToLower).ToList() : sylls;
    }

    public static float[] SyllableFeats(string s) {
        var c = s.EnumerateRunes().ToArray();
        var low = ToLower(s).EnumerateRunes().ToArray();
        bool d = c.Any(Digit), a = c.Any(Letter);
        bool title = c.Length > 0 && Upper(c[0]) && (c.Skip(1).SequenceEqual(low.Skip(1)) || !IsUpper(s));
        return new[] { d, low.Any(r => !Alnum(r)), title, c.Length > 1 && IsUpper(s), d && a, c.Length > 2 && c[1..^1].Contains(new Rune('-')) }
            .Select(x => x ? 1f : 0f).ToArray();
    }

    public static long OovId(string lower, ulong nVocab, ulong buckets) {
        var d = Blake2b.ComputeHash(8, Encoding.UTF8.GetBytes(lower));
        return (long)(1 + nVocab + BinaryPrimitives.ReadUInt64LittleEndian(d) % buckets);
    }

    /// Lookup form: lowercase; "quáaaa" becomes "quá" when only that is a known syllable.
    static string LookupForm(string clean, Vocab v) {
        string low = ToLower(clean.Normalize(NormalizationForm.FormC));
        if (v.syll.ContainsKey(low)) return low;
        string shorter = LongRun.Replace(low, "$1");
        if (shorter != low && !v.syll.ContainsKey(shorter) && shorter.Length > 1 && !char.IsSurrogate(shorter[^2])
            && shorter[^2].ToString().Normalize(NormalizationForm.FormD)[0] == shorter[^1]) shorter = shorter[..^1];
        return v.syll.ContainsKey(shorter) ? shorter : low;
    }

    /// Model inputs of one chunk (batch 1), model view included.
    public static Encoded Encode(List<string> chunk, Vocab v) {
        int T = chunk.Count, C = v.max_chars;
        var x = new Encoded(new long[T], new long[T * C], new float[T * C], new float[T * 6], Enumerable.Repeat(1f, T).ToArray());
        var view = ModelView(chunk);
        for (int t = 0; t < T; t++) {
            string clean = Regex.Replace(view[t], @"[\u00ad\u200b-\u200d\u2060\ufeff]", "");
            if (clean.Length == 0) clean = view[t];
            string low = LookupForm(clean, v);
            string key = low.Normalize(NormalizationForm.FormC);
            x.SyllIds[t] = v.syll.TryGetValue(key, out long id) ? id : OovId(key, (ulong)v.syll.Count, v.hash_buckets);
            int k = t * C;
            foreach (var r in low.EnumerateRunes().Take(C)) { x.CharIds[k] = v.chars.GetValueOrDefault(r.ToString()); x.CharMask[k++] = 1; }
            SyllableFeats(clean).CopyTo(x.Feats, t * 6);
        }
        return x;
    }

    // ---- decoding ----

    static bool PunctOnly(string s) => !s.EnumerateRunes().Any(Alnum);
    static bool EndsGlued(string s) => s != "" && s[^1] is '%' or '.' && !PunctOnly(s);

    /// labels: raw argmax per syllable, 1 = continue the word.
    public static List<string> Words(List<string> sylls, List<long> labels, HashSet<int> breaks) {
        var groups = new List<List<string>>();
        for (int i = 0; i < sylls.Count; i++) {
            string s = sylls[i], prev = i > 0 ? sylls[i - 1] : "";
            if (i == 0 || labels[i] == 0 || breaks.Contains(i) || PunctOnly(s) || PunctOnly(prev) || EndsGlued(prev)
                || prev.Contains("://") || s.Contains("://")) groups.Add(new());
            groups[^1].Add(s);
        }
        var words = new List<string>();
        foreach (var g in groups) {
            string w = string.Join('_', g);
            if (PunctOnly(w)) { words.AddRange(g.SelectMany(s => Mark.Matches(s).Select(m => m.Value))); continue; }
            string body = w.TrimEnd('…', '\'');
            words.Add(body);
            words.AddRange(w[body.Length..].Select(c => c.ToString()));
        }
        return words;
    }
}
