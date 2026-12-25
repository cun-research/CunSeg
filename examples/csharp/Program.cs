// dotnet run -- <model folder> [text]      with the library on the search path: LD_LIBRARY_PATH, on Windows PATH
Console.OutputEncoding = System.Text.Encoding.UTF8;
using var model = new Segmenter(args[0]);
Console.WriteLine(model.Segment(args.Length > 1 ? args[1] : "Tôi đang nghiên cứu trí tuệ nhân tạo ở Hà Nội."));
