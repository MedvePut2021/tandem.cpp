#pragma once

#include "llama.h"

#include <vector>

struct llama_vocab;
struct llama_grammar;

// sampler chain

struct llama_sampler_chain {
    llama_sampler_chain_params params;

    // has .backend_init() been called?
    bool is_init = false;

    uint32_t n_nodes = 0;

    struct info {
        bool is_backend;

        llama_sampler * ptr;
    };

    std::vector<info> samplers;

    // pre-allocated buffer for llama_sampler_sample to avoid repeated allocations
    std::vector<llama_token_data> cur;

    // timing

    mutable int64_t t_sample_us;

    mutable int32_t n_sample;
};

uint32_t llama_sampler_backend_n_nodes(const llama_sampler * sampler);
void llama_sampler_backend_begin(llama_sampler * sampler);

struct llama_sampler * llama_sampler_init_dry_testing(
        float   dry_multiplier,
        float   dry_base,
        int32_t dry_allowed_length,
        int32_t dry_penalty_last_n,
        const std::vector<std::vector<llama_token>> & seq_breakers);

// llama-moe: the input tensors a backend sampler made for one graph. A sampler remembers only those of the graph built last; with several
// graphs kept for reuse (LLAMA_GRAPH_POOL) each graph saves its own and puts them back before its inputs are set
struct llama_sampler_graph_inputs {
    struct entry {
        struct llama_sampler * smpl;
        std::vector<struct ggml_tensor *> t;
    };
    std::vector<entry> entries;
};

void llama_sampler_graph_inputs_save(struct llama_sampler * smpl, llama_sampler_graph_inputs & out);
void llama_sampler_graph_inputs_restore(const llama_sampler_graph_inputs & in);
