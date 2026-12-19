// Minimal llama.cpp generator used to validate the Mars HPCC shim end-to-end.
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>

int main(int argc, char ** argv) {
    const char * model_path = argc > 1 ? argv[1] : "/home/test/llama/models/Qwen3-0.6B-Q4_K_M.gguf";
    const char * prompt     = argc > 2 ? argv[2] : "The capital of France is";
    const int n_predict     = argc > 3 ? atoi(argv[3]) : 32;
    const int n_gpu_layers  = argc > 4 ? atoi(argv[4]) : 999;

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers;
    fprintf(stderr, "using n_gpu_layers=%d\n", n_gpu_layers);

    const auto t_load0 = std::chrono::steady_clock::now();
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) {
        fprintf(stderr, "failed to load model: %s\n", model_path);
        return 1;
    }
    const auto t_load1 = std::chrono::steady_clock::now();
    printf("model loaded in %.2f s\n", std::chrono::duration<double>(t_load1 - t_load0).count());

    const llama_vocab * vocab = llama_model_get_vocab(model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 512;
    cp.n_batch         = 512;
    cp.n_threads       = 8;
    cp.n_threads_batch = 8;

    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        return 1;
    }

    std::vector<llama_token> tokens(256);
    int n = llama_tokenize(vocab, prompt, (int32_t) strlen(prompt), tokens.data(), (int32_t) tokens.size(), true, true);
    if (n < 0) {
        fprintf(stderr, "tokenize failed\n");
        return 1;
    }
    tokens.resize(n);

    llama_batch batch = llama_batch_get_one(tokens.data(), n);
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "prefill decode failed\n");
        return 1;
    }

    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    llama_token tok = llama_sampler_sample(smpl, ctx, -1);

    printf("prompt: %s\n", prompt);
    printf("output: ");
    fflush(stdout);

    const auto t0 = std::chrono::steady_clock::now();
    int generated = 0;
    while (generated < n_predict) {
        if (llama_vocab_is_eog(vocab, tok)) {
            break;
        }
        char buf[128];
        const int l = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
        if (l > 0) {
            fwrite(buf, 1, l, stdout);
            fflush(stdout);
        }
        llama_batch b1 = llama_batch_get_one(&tok, 1);
        if (llama_decode(ctx, b1) != 0) {
            fprintf(stderr, "\ndecode failed at token %d\n", generated);
            break;
        }
        tok = llama_sampler_sample(smpl, ctx, -1);
        generated++;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double dt = std::chrono::duration<double>(t1 - t0).count();
    printf("\n--- generated %d tokens in %.2f s = %.1f tok/s\n", generated, dt, generated / dt);

    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
