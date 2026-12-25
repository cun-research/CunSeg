using System.Runtime.InteropServices;

/// <summary>CunSeg for .NET: the Rust library (cunseg.dll, libcunseg.so of the release) beside the program.</summary>
public sealed class Segmenter : IDisposable
{
    [DllImport("cunseg")] static extern IntPtr cunseg_load([MarshalAs(UnmanagedType.LPUTF8Str)] string path);
    [DllImport("cunseg")] static extern IntPtr cunseg_segment(IntPtr model, [MarshalAs(UnmanagedType.LPUTF8Str)] string text);
    [DllImport("cunseg")] static extern void cunseg_free(IntPtr model);
    [DllImport("cunseg")] static extern void cunseg_free_text(IntPtr text);

    IntPtr model;

    /// <param name="path">An .onnx file with its vocabulary beside it, or their folder.</param>
    public Segmenter(string path)
    {
        model = cunseg_load(path);
        if (model == IntPtr.Zero) throw new FileNotFoundException("no CunSeg model", path);
    }

    /// <summary>One thread at a time; make one object per thread.</summary>
    public string Segment(string text)
    {
        ObjectDisposedException.ThrowIf(model == IntPtr.Zero, this);
        var result = cunseg_segment(model, text);
        if (result == IntPtr.Zero) throw new ArgumentException("the text could not be read");
        try { return Marshal.PtrToStringUTF8(result)!; }
        finally { cunseg_free_text(result); }
    }

    public void Dispose()
    {
        cunseg_free(model);
        model = IntPtr.Zero;
        GC.SuppressFinalize(this);
    }

    ~Segmenter() => cunseg_free(model);
}
