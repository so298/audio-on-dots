#include "native_lm.h"
using namespace ace_native;
int main() {
    F32 a(521), b(521);
    for (size_t i = 0; i < a.size(); i++) {
        a[i] = sin(i * .3721f) * .5f;
        b[i] = cos(i * .615f) * .8f;
    }
    auto aa = bf_pack(a), bb = bf_pack(b);
    double sum = 0;
    for (size_t i = 0; i < a.size(); i++) {
        if (bf16(aa.data() + i) != bf_round(a[i])) {
            fprintf(stderr, "BF16 conversion mismatch %zu\n", i);
            return 2;
        }
        sum += (double)bf_round(a[i]) * bf_round(b[i]);
    }
    float v = dot_bf((const uint8_t *)bb.data(), aa.data(), a.size());
    printf("bf16 521 values max conversion diff=0, dot diff %.8g\n", fabs(v - sum));
    return fabs(v - sum) < 3e-6 ? 0 : 1;
}
