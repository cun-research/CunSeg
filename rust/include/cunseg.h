/* CunSeg as a C library: libcunseg.so, cunseg.dll. Texts are UTF-8 and end with a zero byte. */
#ifndef CUNSEG_H
#define CUNSEG_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct cunseg cunseg; /* one thread at a time */

/* An .onnx file with its vocabulary beside it, cun-seg.bin, or their folder. NULL: no such model. */
cunseg *cunseg_load(const char *path);
/* The same with the contents of the .onnx file and of its vocabulary. */
cunseg *cunseg_from_bytes(const uint8_t *onnx, size_t onnx_len, const uint8_t *vocab, size_t vocab_len);
/* The words with one space between them. NULL: the text is not UTF-8. */
char *cunseg_segment(cunseg *model, const char *text);
void cunseg_free_text(char *text);
void cunseg_free(cunseg *model);
#ifdef __cplusplus
}
#endif
#endif
