// Use the pinned upstream tokenizer for an EXACT test-only fixture;
// existing prompt/plan/codes from an earlier model run, not newly generated.
#include "prompt.h"
#include "yyjson.h"
#include <fstream>
int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "fixture MODEL.gguf REQUEST.json PREVIOUS.json IDS.i32\n");
        return 2;
    }
    BPETokenizer tok{};
    if (!load_bpe_from_gguf(&tok, argv[1]))
        return 1;
    LMTokens ids{};
    if (!lm_tokens_load(&tok, &ids))
        return 1;
    auto *req = yyjson_read_file(argv[2], 0, nullptr, nullptr);
    auto *prev = yyjson_read_file(argv[3], 0, nullptr, nullptr);
    if (!req || !prev)
        return 2;
    auto s = [](yyjson_doc *d, const char *k) {
        auto *p = yyjson_get_str(yyjson_obj_get(yyjson_doc_get_root(d), k));
        return std::string(p ? p : "");
    };
    std::string user;
    if (!lm_user_prompt(s(req, "caption"), s(req, "lyrics"), &user))
        return 3;
    std::string written =
        std::string(LM_THINK_START) + "\n" + s(prev, "plan") + "\n" + LM_THINK_END + LM_MUSIC_START;
    auto seq = lm_chat_ids(&tok, ids, user, false, written);
    int n = seq.size();
    std::string codes = s(prev, "music_tokens");
    size_t off = 0;
    while (off < codes.size()) {
        size_t e = codes.find(',', off);
        seq.push_back(ids.first_code + std::stoi(codes.substr(off, e - off)));
        if (e == std::string::npos)
            break;
        off = e + 1;
    }
    int r0 = std::min(ids.eos, ids.im_end), rows = ids.vocab - r0;
    fprintf(stderr, "prefill=%d available=%zu row0=%d rows=%d first_code=%d\n", n, seq.size() - n, r0, rows,
            ids.first_code);
    std::ofstream out(argv[4], std::ios::binary);
    out.write((char *)seq.data(), seq.size() * sizeof(int));
    yyjson_doc_free(req);
    yyjson_doc_free(prev);
    return out ? 0 : 1;
}
