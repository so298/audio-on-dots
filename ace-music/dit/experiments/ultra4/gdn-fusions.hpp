#pragma once
// Same four rounded multiply/add taps, then compatible SiLU while vector
// remains in register. Input can be normal or reverse chronological order;
// recurrent scan still advances in its original logical order.
__attribute__((optimize("fp-contract=off")))
static void conv_silu_row(const float*input,const float*wt,float*output,int t,int T,int C,bool reverse){
    for(int c=0;c<C;c+=16){
        __m512 v=_mm512_setzero_ps();
        for(int j=0;j<4;j++){
            int k=t+j-3;
            if(k>=0){
                int row=reverse?T-1-k:k;
                v=_mm512_add_ps(v,_mm512_mul_ps(_mm512_loadu_ps(input+(size_t)row*C+c),_mm512_loadu_ps(wt+j*C+c)));
            }
        }
        _mm512_storeu_ps(output+c,compatible_v_silu(v));
    }
}
static inline void gate_silu_mul(float*dst,const float*out,const float*z,int n){
    for(int i=0;i<n;i+=16){
        auto y=compatible_v_silu(_mm512_loadu_ps(z+i));
        _mm512_storeu_ps(dst+i,_mm512_mul_ps(_mm512_loadu_ps(out+i),y));
    }
}
