// dumps logits for numerical parity checks against a PyTorch reference
//
//   llama-qwen3looped-parity <model.gguf> <tokens.i32> <n_prefill> <out_prefix> [n_gen=0] [ngl=99] [n_ubatch=512] [fa=0] [cache=f16] [last_only=0]
//
// the first n_prefill tokens go in one llama_process call, every later token in its own call; logits of every
// prompt position are written to <out_prefix>.logits.f32 ([n_tokens, n_vocab]), then n_gen greedy tokens to
// <out_prefix>.gen.i32; last_only=1 keeps only the logits of the last prompt token ([1, n_vocab])

#include "llama.h"

#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static ggml_type parse_cache_type(const std::string & s) {
    if (s == "f16")  { return GGML_TYPE_F16; }
    if (s == "bf16") { return GGML_TYPE_BF16; }
    if (s == "f32")  { return GGML_TYPE_F32; }
    if (s == "q8_0") { return GGML_TYPE_Q8_0; }
    if (s == "q4_0") { return GGML_TYPE_Q4_0; }
    if (s == "q5_0") { return GGML_TYPE_Q5_0; }
    if (s == "iq4_nl") { return GGML_TYPE_IQ4_NL; }
    if (s == "nvfp4") { return GGML_TYPE_NVFP4; }
    if (s == "mxfp4") { return GGML_TYPE_MXFP4; }
    fprintf(stderr, "unknown cache type %s\n", s.c_str());
    exit(1);
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    if (argc < 5) {
        fprintf(stderr, "usage: %s model.gguf tokens.i32 n_prefill out_prefix [n_gen] [ngl] [n_ubatch] [fa] [cache]\n", argv[0]);
        return 1;
    }
    const std::string model_path = argv[1];
    const std::string tok_path   = argv[2];
    const int n_prefill          = atoi(argv[3]);
    const std::string out        = argv[4];
    const int n_gen              = argc > 5 ? atoi(argv[5]) : 0;
    const int ngl                = argc > 6 ? atoi(argv[6]) : 99;
    const int n_ubatch           = argc > 7 ? atoi(argv[7]) : 512;
    const bool fa                = argc > 8 ? atoi(argv[8]) != 0 : false;
    // "type" for both, or "k_type/v_type"
    const std::string cache_arg  = argc > 9 ? argv[9] : "f16";
    const size_t slash           = cache_arg.find('/');
    const ggml_type cache_k      = parse_cache_type(cache_arg.substr(0, slash));
    const ggml_type cache_v      = parse_cache_type(slash == std::string::npos ? cache_arg : cache_arg.substr(slash + 1));
    const bool last_only         = argc > 10 ? atoi(argv[10]) != 0 : false;

    std::vector<llama_token> tokens;
    {
        FILE * f = fopen(tok_path.c_str(), "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", tok_path.c_str()); return 1; }
        int32_t t;
        while (fread(&t, sizeof(t), 1, f) == 1) { tokens.push_back(t); }
        fclose(f);
    }
    const int n_tok = (int) tokens.size();
    if (n_prefill < 1 || n_prefill > n_tok) { fprintf(stderr, "bad n_prefill\n"); return 1; }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) (n_tok + n_gen + 64);
    cparams.n_batch         = cparams.n_ctx;
    cparams.n_ubatch        = (uint32_t) n_ubatch;
    cparams.n_seq_max       = 1;
    cparams.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.type_k          = cache_k;
    cparams.type_v          = cache_v;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<float> logits((size_t) (last_only ? 1 : n_tok)*n_vocab);

    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    const auto run = [&](int i0, int n) {
        llama_batch_ext_clear(batch);
        std::vector<int32_t> idx(n);
        for (int i = 0; i < n; ++i) {
            idx[i] = llama_batch_ext_add_token(batch, 0, tokens[i0 + i]);
            const llama_pos pos = i0 + i;
            llama_batch_ext_set_pos(batch, idx[i], &pos);
            llama_batch_ext_set_output_logits(batch, idx[i], !last_only || i0 + i == n_tok - 1);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
            fprintf(stderr, "decode failed at %d\n", i0);
            exit(1);
        }
        for (int i = 0; i < n; ++i) {
            if (!last_only) {
                memcpy(&logits[(size_t) (i0 + i)*n_vocab], llama_get_logits_ith(ctx, idx[i]), n_vocab*sizeof(float));
            } else if (i0 + i == n_tok - 1) {
                memcpy(logits.data(), llama_get_logits_ith(ctx, idx[i]), n_vocab*sizeof(float));
            }
        }
    };

    const int64_t t0 = ggml_time_us();
    run(0, n_prefill);
    const int64_t t1 = ggml_time_us();
    for (int i = n_prefill; i < n_tok; ++i) {
        run(i, 1);
    }
    const int64_t t2 = ggml_time_us();

    std::vector<int32_t> gen;
    for (int g = 0; g < n_gen; ++g) {
        const float * l = gen.empty() ? &logits[logits.size() - n_vocab] : llama_get_logits_ith(ctx, -1);
        int best = 0;
        for (int v = 1; v < n_vocab; ++v) { if (l[v] > l[best]) { best = v; } }
        gen.push_back(best);
        llama_batch_ext_clear(batch);
        const int32_t id = llama_batch_ext_add_token(batch, 0, best);
        const llama_pos pos = n_tok + g;
        llama_batch_ext_set_pos(batch, id, &pos);
        llama_batch_ext_set_output_logits(batch, id, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { fprintf(stderr, "gen decode failed\n"); return 1; }
    }
    const int64_t t3 = ggml_time_us();

    {
        FILE * f = fopen((out + ".logits.f32").c_str(), "wb");
        fwrite(logits.data(), sizeof(float), logits.size(), f);
        fclose(f);
        f = fopen((out + ".gen.i32").c_str(), "wb");
        if (!gen.empty()) { fwrite(gen.data(), sizeof(int32_t), gen.size(), f); }
        fclose(f);
    }
    fprintf(stderr, "prefill %d tok: %.1f ms | %d single-token steps: %.1f ms | gen %d: %.1f ms (%.1f tok/s)\n",
            n_prefill, (t1 - t0)/1e3, n_tok - n_prefill, (t2 - t1)/1e3, n_gen, (t3 - t2)/1e3,
            n_gen > 0 ? n_gen/((t3 - t2)/1e6) : 0.0);

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
