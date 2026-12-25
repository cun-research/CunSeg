import com.sun.jna.Library;
import com.sun.jna.Native;
import com.sun.jna.Pointer;
import java.util.Map;

/** CunSeg for Java 11+ and Android, through JNA (net.java.dev.jna:jna) and the Rust library (libcunseg.so, cunseg.dll of the release). */
public final class Segmenter implements AutoCloseable {
    interface Lib extends Library {
        Lib IT = Native.load("cunseg", Lib.class, Map.of(Library.OPTION_STRING_ENCODING, "UTF-8"));
        Pointer cunseg_load(String path);
        Pointer cunseg_segment(Pointer model, String text);
        void cunseg_free(Pointer model);
        void cunseg_free_text(Pointer text);
    }

    private Pointer model;

    /** path: an .onnx file with its vocabulary beside it, or their folder. On Android copy the assets to getFilesDir() first. */
    public Segmenter(String path) {
        model = Lib.IT.cunseg_load(path);
        if (model == null) throw new IllegalArgumentException("no CunSeg model: " + path);
    }

    public synchronized String segment(String text) {
        if (model == null) throw new IllegalStateException("closed");
        Pointer result = Lib.IT.cunseg_segment(model, text);
        if (result == null) throw new IllegalArgumentException("the text could not be read");
        try {
            return result.getString(0, "UTF-8");
        } finally {
            Lib.IT.cunseg_free_text(result);
        }
    }

    @Override
    public synchronized void close() {
        Lib.IT.cunseg_free(model);
        model = null;
    }

    // java -Djna.library.path=<folder of the library> -cp .:jna.jar Segmenter <model folder> [text]
    public static void main(String[] args) throws Exception {
        try (var model = new Segmenter(args[0])) {
            new java.io.PrintStream(System.out, true, "UTF-8").println(model.segment(args.length > 1 ? args[1] : "Tôi đang nghiên cứu trí tuệ nhân tạo ở Hà Nội."));
        }
    }
}
