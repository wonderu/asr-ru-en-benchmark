/* tinyasr worker of the benchmark: loads the model once, then recognises one 16 kHz mono PCM16 WAV
 * per stdin line ("LANG PATH") and prints the raw tinyasr events. Protocol: "ready", then per file any number of
 * JSON lines and a closing {"done": seconds spent after the last audio was pushed}.
 *
 *     tinyasr_worker MODEL.tzf VAD.onnx THREADS file|live HINT
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "tinyasr.h"

#define WAV_HEADER 44 /* run.py writes the WAV files itself, always with the plain 44-byte header */
#define LIVE_CHUNK 1600 /* 100 ms, as the apps send it */

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

static float *read_wav(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f) - WAV_HEADER;
    if (bytes < 2) { fclose(f); return NULL; }
    fseek(f, WAV_HEADER, SEEK_SET);
    *n = (size_t)bytes / 2;
    short *s = malloc(*n * 2);
    float *x = malloc(*n * sizeof(float));
    size_t got = fread(s, 2, *n, f);
    fclose(f);
    for (size_t i = 0; i < got; i++) x[i] = s[i] / 32768.f;
    *n = got;
    free(s);
    return x;
}

int main(int argc, char **argv) {
    char err[512] = "", line[4096];
    if (argc != 6) { fprintf(stderr, "usage: tinyasr_worker MODEL VAD THREADS file|live HINT\n"); return 2; }
    tinyasr_models *m = tinyasr_load_file(argv[1], argv[2], err, sizeof err);
    if (!m) { fprintf(stderr, "%s\n", err); return 1; }
    tinyasr_set_threads(m, atoi(argv[3]));
    int live = !strcmp(argv[4], "live");
    const char *hint = argv[5], *out;
    puts("ready");
    fflush(stdout);
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\n")] = 0;
        char *path = strchr(line, ' ');
        if (!path) { fprintf(stderr, "expected LANG PATH\n"); return 2; }
        *path++ = 0;
        const char *lang = line;
        size_t n = 0;
        float *x = read_wav(path, &n);
        double end = 0;
        if (!x) { fprintf(stderr, "cannot read %s\n", path); return 1; }
        /* one language per recognition is a tinyasr rule; the en-ru-uk model writes English words in it too */
        if (live) {
            tinyasr_session *s = tinyasr_session_new(m, lang, NULL, 0, 0, err, sizeof err);
            if (!s) { fprintf(stderr, "%s\n", err); return 1; }
            if (*hint) tinyasr_session_set_context(s, hint, NULL, NULL, 0);
            for (size_t i = 0; i < n; i += LIVE_CHUNK) {
                out = tinyasr_session_push(s, x + i, n - i < LIVE_CHUNK ? n - i : LIVE_CHUNK);
                if (out && strcmp(out, "[]")) puts(out);
            }
            end = now();
            out = tinyasr_session_finish(s);
            if (out) puts(out);
            end = now() - end;
            tinyasr_session_free(s);
        } else {
            tinyasr_file *f = tinyasr_file_new(m, lang, 0, err, sizeof err);
            if (!f) { fprintf(stderr, "%s\n", err); return 1; }
            if (*hint) tinyasr_file_set_context(f, hint, NULL, NULL, 0);
            end = now();
            tinyasr_file_push(f, x, n);
            tinyasr_file_finish(f);
            while ((out = tinyasr_file_next(f))) puts(out);
            end = now() - end;
            tinyasr_file_free(f);
        }
        printf("{\"done\": %.4f}\n", end);
        fflush(stdout);
        free(x);
    }
    tinyasr_free(m);
    return 0;
}
