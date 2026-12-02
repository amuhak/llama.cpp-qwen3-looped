#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"
#include "llama-kv-cache.h"

#include <stdexcept>

// ref: LoopedLLM src/looped_qwen3/{model,layers,engram,csa2}.py, scripts/fast_inference.py
//
// layers [0, loop_start) run once (prelude), [loop_start, loop_end) run n_loops times (core), the rest once (coda)
// loop 0 of a core layer writes its KV cache, loops r >= 1 recompute only Q and attend to those same cells
// Engram: n-gram buckets are hashed on the host, the table rows are fetched once, and before the first core layer
// of every loop a context-aware gate, a causal depthwise ShortConv (one recurrent state per loop) and a residual
// projection inject them

void llama_model_qwen3_looped::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    ml.get_key(LLM_KV_LOOP_START,      loop_start);
    ml.get_key(LLM_KV_LOOP_END,        loop_end);
    ml.get_key(LLM_KV_LOOP_COUNT,      n_loops);
    ml.get_key(LLM_KV_LOOP_ANCHOR_MIX, anchor_mix);

    ml.get_key(LLM_KV_CSA2_TOP_K,        csa2_top_k,  false);
    ml.get_key(LLM_KV_CSA2_LOCAL_WINDOW, csa2_window, false);

    ml.get_arr(LLM_KV_ENGRAM_TOKEN_MAP,    engram_token_map);
    ml.get_arr(LLM_KV_ENGRAM_NGRAM_ORDERS, engram_orders);
    ml.get_arr(LLM_KV_ENGRAM_TABLE_SIZES,  engram_sizes);
    ml.get_arr(LLM_KV_ENGRAM_HASH_CONSTS,  engram_consts);

    uint32_t n_vocab_tok = 0;
    ml.get_arr_n(LLM_KV_TOKENIZER_LIST, n_vocab_tok);

    const uint32_t n_layer = hparams.n_layer();
    if (n_loops < 1 || loop_start >= loop_end || loop_end > n_layer) {
        throw std::runtime_error(format("qwen3looped: invalid loop core [%u, %u) x %u for %u layers", loop_start, loop_end, n_loops, n_layer));
    }
    if (engram_orders.empty() || engram_orders.size() != engram_sizes.size() || engram_consts.size() != 4*engram_orders.size() ||
            engram_token_map.size() != n_vocab_tok) {
        throw std::runtime_error("qwen3looped: inconsistent Engram metadata");
    }
    uint64_t n_rows = 0;
    engram_offs.resize(engram_orders.size());
    for (size_t h = 0; h < engram_orders.size(); ++h) {
        if (engram_orders[h] < 1 || engram_orders[h] > 3 || engram_sizes[h] < 2) {
            throw std::runtime_error(format("qwen3looped: unsupported Engram head %zu (order %u, size %u)", h, engram_orders[h], engram_sizes[h]));
        }
        engram_offs[h] = (uint32_t) n_rows;
        n_rows += engram_sizes[h];
    }
    if (n_rows > (uint64_t) INT32_MAX) {
        throw std::runtime_error("qwen3looped: Engram table too large for int32 row ids");
    }

    // the Engram ShortConv keeps (d_conv) columns of n_embd per loop, on the first core layer
    const std::string conv_name = format("blk.%u.engram_conv.weight", loop_start);
    const ggml_tensor * conv_meta = ml.get_tensor_meta(conv_name.c_str());
    if (!conv_meta || conv_meta->ne[0] < 2) {
        throw std::runtime_error("qwen3looped: missing " + conv_name);
    }
    engram_d_conv = conv_meta->ne[0] - 1;
    hparams.n_embd_r_engram = (uint32_t) (n_loops*engram_d_conv*hparams.n_embd);
    for (uint32_t il = 0; il < n_layer; ++il) {
        hparams.is_recr_impl[il] = il == loop_start;
    }

    type = hparams.n_embd == 1024 ? LLM_TYPE_0_6B : LLM_TYPE_UNKNOWN;
}

void llama_model_qwen3_looped::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_gqa, n_embd_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);
    }

    const auto meta_ne = [&](const LLM_TN_IMPL & name, int dim) -> int64_t {
        const ggml_tensor * t = ml.get_tensor_meta(name.str().c_str());
        if (!t) {
            throw std::runtime_error("qwen3looped: missing tensor " + name.str());
        }
        return t->ne[dim];
    };

    const int64_t n_extra = n_loops - 1;
    const int64_t n_q     = n_embd_head_k * n_head;
    const int64_t rank    = meta_ne(tn(LLM_TENSOR_LOOP_Q_LORA_A, "weight", loop_start), 1);
    const int64_t n_idx   = meta_ne(tn(LLM_TENSOR_CSA2_Q_IDX,    "weight", loop_start), 1);

    const llm_tensor lora_a[LORA_COUNT] = { LLM_TENSOR_LOOP_Q_LORA_A, LLM_TENSOR_LOOP_OUT_LORA_A, LLM_TENSOR_LOOP_GATE_LORA_A, LLM_TENSOR_LOOP_UP_LORA_A, LLM_TENSOR_LOOP_DOWN_LORA_A };
    const llm_tensor lora_b[LORA_COUNT] = { LLM_TENSOR_LOOP_Q_LORA_B, LLM_TENSOR_LOOP_OUT_LORA_B, LLM_TENSOR_LOOP_GATE_LORA_B, LLM_TENSOR_LOOP_UP_LORA_B, LLM_TENSOR_LOOP_DOWN_LORA_B };
    const int64_t    lora_in[LORA_COUNT]  = { n_embd, n_q,    n_embd, n_embd, n_ff   };
    const int64_t    lora_out[LORA_COUNT] = { n_q,    n_embd, n_ff,   n_ff,   n_embd };

    loop_layers.resize(loop_end - loop_start);
    for (uint32_t il = loop_start; il < loop_end; ++il) {
        auto & l = loop_layers[il - loop_start];
        l.res_attn = create_tensor(tn(LLM_TENSOR_LOOP_RES_ATTN, "weight", il), {(int64_t) n_loops}, 0);
        l.res_ffn  = create_tensor(tn(LLM_TENSOR_LOOP_RES_FFN,  "weight", il), {(int64_t) n_loops}, 0);
        if (n_extra > 0) {
            l.attn_norm = create_tensor(tn(LLM_TENSOR_LOOP_ATTN_NORM, "weight", il), {n_embd, n_extra}, 0);
            l.ffn_norm  = create_tensor(tn(LLM_TENSOR_LOOP_FFN_NORM,  "weight", il), {n_embd, n_extra}, 0);
            for (int j = 0; j < LORA_COUNT; ++j) {
                l.lora_a[j] = create_tensor(tn(lora_a[j], "weight", il), {lora_in[j], rank, n_extra}, 0);
                l.lora_b[j] = create_tensor(tn(lora_b[j], "weight", il), {rank, lora_out[j], n_extra}, 0);
            }
        }
        l.q_idx   = create_tensor(tn(LLM_TENSOR_CSA2_Q_IDX,   "weight", il), {n_embd, n_idx}, 0);
        l.k_idx_t = create_tensor(tn(LLM_TENSOR_CSA2_K_IDX_T, "weight", il), {n_idx, n_embd_k_gqa}, 0);
    }

    const int64_t n_engram_head = engram_orders.size();
    const int64_t engram_head_dim = meta_ne(tn(LLM_TENSOR_LOOP_ENGRAM_TABLE, "weight"), 0);
    const int64_t n_engram = n_engram_head*engram_head_dim;
    const int il_e = loop_start;
    engram.wq     = create_tensor(tn(LLM_TENSOR_LOOP_ENGRAM_Q,      "weight", il_e), {n_embd,   n_embd}, 0);
    engram.wk     = create_tensor(tn(LLM_TENSOR_LOOP_ENGRAM_K,      "weight", il_e), {n_engram, n_embd}, 0);
    engram.wv     = create_tensor(tn(LLM_TENSOR_LOOP_ENGRAM_V,      "weight", il_e), {n_engram, n_embd}, 0);
    engram.wout   = create_tensor(tn(LLM_TENSOR_LOOP_ENGRAM_OUT,    "weight", il_e), {n_embd,   n_embd}, 0);
    engram.q_norm = create_tensor(tn(LLM_TENSOR_LOOP_ENGRAM_Q_NORM, "weight", il_e), {n_embd}, 0);
    engram.k_norm = create_tensor(tn(LLM_TENSOR_LOOP_ENGRAM_K_NORM, "weight", il_e), {n_embd}, 0);
    engram.conv   = create_tensor(tn(LLM_TENSOR_LOOP_ENGRAM_CONV,   "weight", il_e), {engram_d_conv + 1, n_embd}, 0);

    const int64_t n_engram_rows = (int64_t) engram_offs.back() + engram_sizes.back();
    engram_table = create_tensor(tn(LLM_TENSOR_LOOP_ENGRAM_TABLE, "weight"), {engram_head_dim, n_engram_rows}, 0);

    exit_gate   = create_tensor(tn(LLM_TENSOR_LOOP_EXIT_GATE, "weight"), {n_embd, 1}, 0);
    exit_gate_b = create_tensor(tn(LLM_TENSOR_LOOP_EXIT_GATE, "bias"),   {1}, 0);
}

// engram.py EngramMemoryTable._hash_ngram: c = canonical(token) + 1, 0 before the sequence start
// int64 products wrap in the reference, which unsigned arithmetic reproduces bit for bit
void llama_model_qwen3_looped::engram_hash(const llama_ubatch & ubatch, const std::vector<llama_token> & prev, std::vector<int32_t> & ids) const {
    const uint32_t n_tokens = ubatch.n_tokens;
    const size_t   n_head   = engram_orders.size();

    const auto canon = [&](llama_token t) -> uint64_t {
        if (t < 0 || (size_t) t >= engram_token_map.size()) {
            return 0;
        }
        return (uint64_t) engram_token_map[t] + 1;
    };

    ids.resize((size_t) n_tokens*n_head);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const uint64_t c0 = canon(ubatch.token[i]);
        const uint64_t c1 = canon(prev[2*i + 1]); // pos - 1
        const uint64_t c2 = canon(prev[2*i + 0]); // pos - 2
        for (size_t h = 0; h < n_head; ++h) {
            const uint64_t * k = engram_consts.data() + 4*h;
            uint64_t acc = (c0*k[0]) ^ k[3];
            if (engram_orders[h] >= 2) {
                acc ^= c1*k[1];
            }
            if (engram_orders[h] >= 3) {
                acc ^= c2*k[2];
            }
            ids[i*n_head + h] = (int32_t) (engram_offs[h] + (acc & 0x7FFFFFFFFFFFFFFFULL) % engram_sizes[h]);
        }
    }
}

namespace {

class llm_graph_input_qwen3_looped : public llm_graph_input_i {
public:
    llm_graph_input_qwen3_looped(const llama_model_qwen3_looped & model, const llama_memory_hybrid_context * mctx) :
        model(model), mctx(mctx) {}

    void set_input(const llama_ubatch * ubatch) override {
        if (engram_ids && engram_ids->buffer) {
            GGML_ASSERT(ubatch->token && "qwen3looped: Engram needs token ids");
            std::vector<llama_token> prev;
            mctx->get_attn()->get_prev_tokens(*ubatch, 2, prev);
            std::vector<int32_t> ids;
            model.engram_hash(*ubatch, prev, ids);
            ggml_backend_tensor_set(engram_ids, ids.data(), 0, ids.size()*sizeof(int32_t));
        }
        if (window_cells && window_cells->buffer) {
            mctx->get_attn()->set_input_window_cells(window_cells, ubatch, (uint32_t) window_cells->ne[0]);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

        const uint32_t n_tokens = params.ubatch.n_tokens;
        const bool sparse = model.csa2_top_k > 0 && mctx->get_attn()->get_n_kv() > model.csa2_top_k;

        bool res = engram_ids->ne[0] == (int64_t) (model.engram_orders.size()*n_tokens);
        res &= sparse == (window_cells != nullptr);
        res &= !window_cells || window_cells->ne[1] == (int64_t) n_tokens;
        return res;
    }

    ggml_tensor * window_cells = nullptr; // I32 [window, n_tokens]
    ggml_tensor * engram_ids = nullptr; // I32 [n_head*n_tokens], head fastest

    const llama_model_qwen3_looped & model;
    const llama_memory_hybrid_context * mctx;
};

} // namespace

std::unique_ptr<llm_graph_context> llama_model_qwen3_looped::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

ggml_tensor * llama_model_qwen3_looped::graph::build_loop_lora(ggml_tensor * cur, const loop_layer & ll, int which, int r) {
    ggml_tensor * a = ll.lora_a[which];
    ggml_tensor * b = ll.lora_b[which];
    a = ggml_view_2d(ctx0, a, a->ne[0], a->ne[1], a->nb[1], (r - 1)*a->nb[2]);
    b = ggml_view_2d(ctx0, b, b->ne[0], b->ne[1], b->nb[1], (r - 1)*b->nb[2]);
    return ggml_mul_mat(ctx0, b, ggml_mul_mat(ctx0, a, cur));
}

ggml_tensor * llama_model_qwen3_looped::graph::build_looped_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor * q,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_mask,
        int il) {
    const auto * mctx_cur = inp->mctx;

    if (inp->self_k_rot[il]) {
        q = llama_mul_mat_hadamard(ctx0, q, inp->self_k_rot[il]);
        if (k_cur) {
            k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
        }
    }
    if (inp->self_v_rot[il] && v_cur) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    ggml_build_forward_expand(gf, q);

    if (k_cur) {
        if (ggml_tensor * s = mctx_cur->get_k_scale(il)) {
            k_cur = ggml_div(ctx0, k_cur, s);
        }
        if (ggml_tensor * s = mctx_cur->get_v_scale(il)) {
            v_cur = ggml_div(ctx0, v_cur, s);
        }
        ggml_build_forward_expand(gf, v_cur);
        ggml_build_forward_expand(gf, k_cur);
        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, inp->get_k_idxs(), il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, inp->get_v_idxs(), il));
    }

    // a sparse mask names cells of the full cache, so the dense row gather does not apply to it
    ggml_tensor * kv_rows = kq_mask == inp->self_attn_mask.raw ? inp->self_attn_mask.rows : nullptr;

    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    const float kq_scale = 1.0f/sqrtf(float(hparams.n_embd_head_k()));
    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il,
            mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));
    cb(cur, "kqv_out", il);

    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

// csa2.py CSA2Indexer._compute_sparse_scores_and_mask: each query keeps its top_k cells by indexer score plus its
// local window. The indexer keys are a linear map of the cached keys, K_idx = W_k_idx K, so the scores are
// K . (W_k_idx^T q_idx) and no indexer cache is needed; the 1/sqrt(d_idx) scale does not change the ranking
ggml_tensor * llama_model_qwen3_looped::graph::build_csa2_mask(llm_graph_input_attn_kv * inp, ggml_tensor * cur_norm, int il) {
    const auto & m = static_cast<const llama_model_qwen3_looped &>(model);

    ggml_tensor * kq_mask = inp->self_attn_mask.raw;
    if (!csa2_window_cells) {
        // every query keeps all of its visible cells
        return kq_mask;
    }

    const auto & ll = m.loop_layers[il - m.loop_start];

    ggml_tensor * qk = ggml_mul_mat(ctx0, ll.k_idx_t, ggml_mul_mat(ctx0, ll.q_idx, cur_norm)); // [n_embd_k_gqa, n_tokens]
    if (inp->self_k_rot[il]) {
        // the cache holds rotated keys, rotating the query side the same way keeps the dot products
        qk = ggml_reshape_3d(ctx0, qk, hparams.n_embd_head_k(), hparams.n_head_kv(il), n_tokens);
        qk = llama_mul_mat_hadamard(ctx0, qk, inp->self_k_rot[il]);
    }

    ggml_tensor * k = inp->mctx->get_k(ctx0, il); // [n_embd_head_k, n_head_kv, n_kv, n_stream]
    const int64_t n_kv     = k->ne[2];
    const int64_t n_stream = k->ne[3];
    const int64_t n_tps    = n_tokens/n_stream;

    ggml_tensor * k_flat = ggml_view_3d(ctx0, k, k->ne[0]*k->ne[1], n_kv, n_stream, k->nb[2], k->nb[3], 0);
    qk = ggml_reshape_3d(ctx0, qk, k->ne[0]*k->ne[1], n_tps, n_stream);

    ggml_tensor * scores = ggml_mul_mat(ctx0, k_flat, qk); // [n_kv, n_tps, n_stream]
    scores = ggml_reshape_4d(ctx0, scores, n_kv, n_tps, 1, n_stream);
    scores = ggml_add(ctx0, scores, csa2_kq_mask_f32);   // invisible cells rank last
    cb(scores, "csa2_scores", il);

    ggml_tensor * top = ggml_top_k(ctx0, scores, m.csa2_top_k);
    ggml_tensor * win = ggml_reshape_4d(ctx0, csa2_window_cells, csa2_window_cells->ne[0], kq_mask->ne[1], kq_mask->ne[2], kq_mask->ne[3]);

    return ggml_top_k_mask(ctx0, kq_mask, top, nullptr, nullptr, win);
}

ggml_tensor * llama_model_qwen3_looped::graph::build_layer(
        llm_graph_input_attn_kv * inp,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        int il,
        int r,
        ggml_tensor * inp_out_ids) {
    const auto & m     = static_cast<const llama_model_qwen3_looped &>(model);
    const auto & layer = model.layers[il];

    const bool is_core = il >= (int) m.loop_start && il < (int) m.loop_end;
    const loop_layer * ll = is_core ? &m.loop_layers[il - m.loop_start] : nullptr;
    GGML_ASSERT(r == 0 || is_core);

    const int64_t n_embd_head = hparams.n_embd_head_k();
    const int64_t n_head      = hparams.n_head(il);
    const int64_t n_head_kv   = hparams.n_head_kv(il);

    const auto loop_norm = [&](ggml_tensor * shared, ggml_tensor * per_loop) {
        return r == 0 ? shared : ggml_view_1d(ctx0, per_loop, per_loop->ne[0], (r - 1)*per_loop->nb[1]);
    };

    ggml_tensor * inpSA = cur;

    cur = build_norm(cur, loop_norm(layer.attn_norm, ll ? ll->attn_norm : nullptr), NULL, LLM_NORM_RMS, il);
    cb(cur, "attn_norm", il);

    ggml_tensor * xn = cur;

    // Q from this loop's hidden state, K and V only on loop 0
    ggml_tensor * Qcur = build_lora_mm(layer.wq, xn);
    if (r > 0) {
        Qcur = ggml_add(ctx0, Qcur, build_loop_lora(xn, *ll, LORA_Q, r));
    }
    Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head, n_tokens);
    Qcur = build_norm(Qcur, layer.attn_q_norm, NULL, LLM_NORM_RMS, il);
    Qcur = build_rope(Qcur, inp_pos, il);
    cb(Qcur, "Qcur", il);

    ggml_tensor * Kcur = nullptr;
    ggml_tensor * Vcur = nullptr;
    if (r == 0) {
        Kcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.wk, xn), n_embd_head, n_head_kv, n_tokens);
        Kcur = build_norm(Kcur, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);
        Kcur = build_rope(Kcur, inp_pos, il);
        Vcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.wv, xn), n_embd_head, n_head_kv, n_tokens);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
    }

    ggml_tensor * kq_mask = is_core ? build_csa2_mask(inp, xn, il) : inp->self_attn_mask.raw;

    ggml_tensor * attn = build_looped_attn(inp, Qcur, Kcur, Vcur, kq_mask, il);

    cur = build_lora_mm(layer.wo, attn);
    if (r > 0) {
        cur = ggml_add(ctx0, cur, build_loop_lora(attn, *ll, LORA_OUT, r));
    }
    if (is_core) {
        cur = ggml_mul(ctx0, cur, ggml_view_1d(ctx0, ll->res_attn, 1, r*ll->res_attn->nb[0]));
    }
    cb(cur, "attn_out", il);

    if (inp_out_ids) {
        cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
        inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
    }

    ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
    cb(ffn_inp, "ffn_inp", il);

    cur = build_norm(ffn_inp, loop_norm(layer.ffn_norm, ll ? ll->ffn_norm : nullptr), NULL, LLM_NORM_RMS, il);
    cb(cur, "ffn_norm", il);

    if (r == 0) {
        cur = build_ffn(cur,
                layer.ffn_up,   NULL,
                layer.ffn_gate, NULL,
                layer.ffn_down, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
    } else {
        ggml_tensor * gate = ggml_add(ctx0, build_lora_mm(layer.ffn_gate, cur), build_loop_lora(cur, *ll, LORA_GATE, r));
        ggml_tensor * up   = ggml_add(ctx0, build_lora_mm(layer.ffn_up,   cur), build_loop_lora(cur, *ll, LORA_UP,   r));
        ggml_tensor * mid  = ggml_swiglu_split(ctx0, gate, up);
        cur = ggml_add(ctx0, build_lora_mm(layer.ffn_down, mid), build_loop_lora(mid, *ll, LORA_DOWN, r));
    }
    if (is_core) {
        cur = ggml_mul(ctx0, cur, ggml_view_1d(ctx0, ll->res_ffn, 1, r*ll->res_ffn->nb[0]));
    }
    cb(cur, "ffn_out", il);

    cur = ggml_add(ctx0, cur, ffn_inp);
    cur = build_cvec(cur, il);
    cb(cur, "l_out", il);

    return cur;
}

llama_model_qwen3_looped::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const auto & m = static_cast<const llama_model_qwen3_looped &>(model);

    const int64_t n_embd       = hparams.n_embd;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t d_conv       = m.engram_d_conv;
    GGML_ASSERT(ubatch.equal_seqs() && n_seqs*n_seq_tokens == n_tokens);

    ggml_tensor * cur = build_inp_embd(model.tok_embd);

    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_hybrid = build_inp_mem_hybrid();
    auto * inp_attn   = inp_hybrid->get_attn();
    auto * inp_recr   = inp_hybrid->get_recr();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // Engram: hash on the host, fetch the rows once
    const int64_t n_engram_head = m.engram_orders.size();
    ggml_tensor * engram_ids;
    {
        auto inp = std::make_unique<llm_graph_input_qwen3_looped>(m, static_cast<const llama_memory_hybrid_context *>(mctx));
        inp->engram_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_engram_head*n_tokens);
        ggml_set_input(inp->engram_ids);
        engram_ids = inp->engram_ids;

        // CSA2 only prunes once some query can see more than top_k cells
        if (m.csa2_top_k > 0 && inp_attn->mctx->get_n_kv() > m.csa2_top_k) {
            inp->window_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, std::max<uint32_t>(1, m.csa2_window), n_tokens);
            ggml_set_input(inp->window_cells);
            csa2_window_cells = inp->window_cells;

            ggml_tensor * kq_mask = inp_attn->self_attn_mask.raw;
            csa2_kq_mask_f32 = kq_mask->type == GGML_TYPE_F32 ? kq_mask : ggml_cast(ctx0, kq_mask, GGML_TYPE_F32);
        }
        res->add_input(std::move(inp));
    }

    // the rows of a token's heads are adjacent, so they concatenate into e_t: [n_head*head_dim, n_tokens]
    ggml_tensor * e = ggml_get_rows(ctx0, m.engram_table, engram_ids);
    e = ggml_reshape_2d(ctx0, e, e->ne[0]*n_engram_head, n_tokens);
    cb(e, "engram_e", -1);

    const int il_e = m.loop_start;
    ggml_tensor * engram_k = build_norm(build_lora_mm(m.engram.wk, e), m.engram.k_norm, NULL, LLM_NORM_RMS, il_e);
    ggml_tensor * engram_v = build_lora_mm(m.engram.wv, e);

    // the ShortConv history of every loop, [n_loops*d_conv*n_embd, n_seqs]
    const auto * mctx_recr = static_cast<const llama_memory_hybrid_context *>(mctx)->get_recr();
    ggml_tensor * conv_s  = mctx_recr->get_r_l(il_e);
    ggml_tensor * conv_rs = build_rs(inp_recr, conv_s, hparams.n_embd_r(), n_seqs);

    // prelude
    for (int il = 0; il < (int) m.loop_start; ++il) {
        cur = build_layer(inp_attn, cur, inp_pos, il, 0, nullptr);
    }

    ggml_tensor * anchor = cur;

    for (int r = 0; r < (int) m.n_loops; ++r) {
        if (r > 0) {
            cur = ggml_add(ctx0, ggml_scale(ctx0, cur, 1.0f - m.anchor_mix), ggml_scale(ctx0, anchor, m.anchor_mix));
        }

        // Engram re-gate (engram.py EngramReGate.forward)
        {
            ggml_tensor * q = build_norm(build_lora_mm(m.engram.wq, cur), m.engram.q_norm, NULL, LLM_NORM_RMS, il_e);
            ggml_tensor * gate = ggml_sum_rows(ctx0, ggml_mul(ctx0, q, engram_k)); // [1, n_tokens]
            gate = ggml_sigmoid(ctx0, ggml_scale(ctx0, gate, 1.0f/sqrtf(float(n_embd))));
            cb(gate, "engram_alpha", il_e);

            ggml_tensor * val = ggml_mul(ctx0, engram_v, gate);

            // causal depthwise conv over [history of loop r | this ubatch]
            const size_t offs = (size_t) r*d_conv*n_embd*ggml_element_size(conv_rs);
            ggml_tensor * hist = ggml_view_3d(ctx0, conv_rs, d_conv, n_embd, n_seqs,
                    d_conv*ggml_element_size(conv_rs), conv_rs->nb[1], offs);
            ggml_tensor * x = ggml_reshape_3d(ctx0, val, n_embd, n_seq_tokens, n_seqs);
            x = ggml_cont(ctx0, ggml_transpose(ctx0, x));                  // [n_seq_tokens, n_embd, n_seqs]
            x = ggml_concat(ctx0, ggml_cont(ctx0, hist), x, 0);           // [d_conv + n_seq_tokens, n_embd, n_seqs]

            build_conv_state_store(inp_recr, conv_s, x, d_conv, offs);

            ggml_tensor * y = ggml_ssm_conv(ctx0, x, m.engram.conv);      // [n_embd, n_seq_tokens, n_seqs]
            y = ggml_reshape_2d(ctx0, y, n_embd, n_tokens);

            cur = ggml_add(ctx0, cur, build_lora_mm(m.engram.wout, y));
            cb(cur, "engram_out", il_e);
        }

        for (int il = m.loop_start; il < (int) m.loop_end; ++il) {
            cur = build_layer(inp_attn, cur, inp_pos, il, r, nullptr);
        }
        cb(cur, "loop_out", r);
    }

    // coda
    const int n_layer = hparams.n_layer();
    for (int il = m.loop_end; il < n_layer; ++il) {
        cur = build_layer(inp_attn, cur, inp_pos, il, 0, il == n_layer - 1 ? inp_out_ids : nullptr);
    }

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
