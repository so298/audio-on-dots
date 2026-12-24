# Third-party notices

The MIT license at the repository root covers the repository's original code, not third-party model weights or independently licensed upstream code. Modified/adapted portions are explicitly identified below and in component documentation. See the original licenses and notices in `LICENSES/` and each component directory.

| Upstream | License | Relationship |
|---|---|---|
| [ACE Music V1 Flash source](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE) | Apache 2.0 | Architecture and source reference; no model weights distributed |
| [ACE Music V1 Flash model](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE) | ACE Music v1 Flash Community License Agreement | Required external weights; independent of this code's MIT license |
| [acemusic.cpp](https://github.com/ServeurpersoCom/acemusic.cpp/blob/53bc029db12cd8568658e71c077afa3a62274df2/LICENSE) | MIT | Reference graph and optional patched runtime; reused inverse-STFT header and integration/test harnesses |
| [GGML](https://github.com/ggml-org/ggml/blob/master/LICENSE) / acemusic.cpp's pinned fork | MIT | Optional baseline and overlay patches; adapted SIMD math in DiT |
| [oneDNN](https://github.com/uxlfoundation/oneDNN/blob/main/LICENSE) | Apache 2.0 | External build/runtime dependency; not redistributed |
| [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS/blob/develop/LICENSE) | BSD 3-Clause | Optional external baseline improvement; not redistributed |

The independently written implementation for ACE Music uses the existing model checkpoints. Users obtain these checkpoints separately from their original repositories, and must comply with the applicable model license, including its acceptable-use and attribution conditions. Code licensing does not grant model rights. This project is a research implementation and does not offer music generation as a hosted service.

[ACE Music](https://acemusic.ai) is the model developer; the project is not affiliated with it.
