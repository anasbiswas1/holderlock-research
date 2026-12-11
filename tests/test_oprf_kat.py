"""RFC 9497 test vectors, ristretto255-SHA512, OPRF and POPRF modes (from the CFRG reference implementation's
vector file, which the RFC's Appendix A reproduces). Proof fields are omitted: proofs are not produced here."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import oprf  # noqa: E402

VECTORS = [
 {
  "mode": 0,
  "seed": "a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3",
  "keyInfo": "74657374206b6579",
  "skSm": "5ebcea5ee37023ccb9fc2d2019f9d7737be85591ae8652ffa9ef0f4d37063b0e",
  "vectors": [
   {
    "Batch": 1,
    "Blind": "64d37aed22a27f5191de1c1d69fadb899d8862b58eb4220029e036ec4c1f6706",
    "BlindedElement": "609a0ae68c15a3cf6903766461307e5c8bb2f95e7e6550e1ffa2dc99e412803c",
    "EvaluationElement": "7ec6578ae5120958eb2db1745758ff379e77cb64fe77b0b2d8cc917ea0869c7e",
    "Input": "00",
    "Output": "527759c3d9366f277d8c6020418d96bb393ba2afb20ff90df23fb7708264e2f3ab9135e3bd69955851de4b1f9fe8a0973396719b7912ba9ee8aa7d0b5e24bcf6"
   },
   {
    "Batch": 1,
    "Blind": "64d37aed22a27f5191de1c1d69fadb899d8862b58eb4220029e036ec4c1f6706",
    "BlindedElement": "da27ef466870f5f15296299850aa088629945a17d1f5b7f5ff043f76b3c06418",
    "EvaluationElement": "b4cbf5a4f1eeda5a63ce7b77c7d23f461db3fcab0dd28e4e17cecb5c90d02c25",
    "Input": "5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a",
    "Output": "f4a74c9c592497375e796aa837e907b1a045d34306a749db9f34221f7e750cb4f2a6413a6bf6fa5e19ba6348eb673934a722a7ede2e7621306d18951e7cf2c73"
   }
  ]
 },
 {
  "mode": 2,
  "seed": "a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3a3",
  "keyInfo": "74657374206b6579",
  "skSm": "145c79c108538421ac164ecbe131942136d5570b16d8bf41a24d4337da981e07",
  "pkSm": "c647bef38497bc6ec077c22af65b696efa43bff3b4a1975a3e8e0a1c5a79d631",
  "vectors": [
   {
    "Batch": 1,
    "Blind": "64d37aed22a27f5191de1c1d69fadb899d8862b58eb4220029e036ec4c1f6706",
    "BlindedElement": "c8713aa89241d6989ac142f22dba30596db635c772cbf25021fdd8f3d461f715",
    "EvaluationElement": "1a4b860d808ff19624731e67b5eff20ceb2df3c3c03b906f5693e2078450d874",
    "Input": "00",
    "Output": "ca688351e88afb1d841fde4401c79efebb2eb75e7998fa9737bd5a82a152406d38bd29f680504e54fd4587eddcf2f37a2617ac2fbd2993f7bdf45442ace7d221",
    "Info": "7465737420696e666f"
   },
   {
    "Batch": 1,
    "Blind": "64d37aed22a27f5191de1c1d69fadb899d8862b58eb4220029e036ec4c1f6706",
    "BlindedElement": "f0f0b209dd4d5f1844dac679acc7761b91a2e704879656cb7c201e82a99ab07d",
    "EvaluationElement": "8c3c9d064c334c6991e99f286ea2301d1bde170b54003fb9c44c6d7bd6fc1540",
    "Input": "5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a",
    "Output": "7c6557b276a137922a0bcfc2aa2b35dd78322bd500235eb6d6b6f91bc5b56a52de2d65612d503236b321f5d0bebcbc52b64b92e426f29c9b8b69f52de98ae507",
    "Info": "7465737420696e666f"
   },
   {
    "Batch": 2,
    "Blind": "64d37aed22a27f5191de1c1d69fadb899d8862b58eb4220029e036ec4c1f6706,222a5e897cf59db8145db8d16e597e8facb80ae7d4e26d9881aa6f61d645fc0e",
    "BlindedElement": "c8713aa89241d6989ac142f22dba30596db635c772cbf25021fdd8f3d461f715,423a01c072e06eb1cce96d23acce06e1ea64a609d7ec9e9023f3049f2d64e50c",
    "EvaluationElement": "1a4b860d808ff19624731e67b5eff20ceb2df3c3c03b906f5693e2078450d874,aa1f16e903841036e38075da8a46655c94fc92341887eb5819f46312adfc0504",
    "Input": "00,5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a",
    "Output": "ca688351e88afb1d841fde4401c79efebb2eb75e7998fa9737bd5a82a152406d38bd29f680504e54fd4587eddcf2f37a2617ac2fbd2993f7bdf45442ace7d221,7c6557b276a137922a0bcfc2aa2b35dd78322bd500235eb6d6b6f91bc5b56a52de2d65612d503236b321f5d0bebcbc52b64b92e426f29c9b8b69f52de98ae507",
    "Info": "7465737420696e666f"
   }
  ]
 }
]


def H(x):
    return bytes.fromhex(x)


def test_key_derivation():
    for s in VECTORS:
        sk, pk = oprf.derive_key_pair(H(s["seed"]), H(s["keyInfo"]), s["mode"])
        assert sk.hex() == s["skSm"]
        if "pkSm" in s:
            assert pk.hex() == s["pkSm"]


def test_vectors_elementwise():
    n = 0
    for s in VECTORS:
        sk, _ = oprf.derive_key_pair(H(s["seed"]), H(s["keyInfo"]), s["mode"])
        for v in s["vectors"]:
            cols = {k: v[k].split(",") for k in ("Blind", "BlindedElement", "EvaluationElement", "Input", "Output")}
            for i in range(v["Batch"]):
                inp, blind = H(cols["Input"][i]), H(cols["Blind"][i])
                if s["mode"] == 0:
                    be = oprf.oprf_blind(inp, blind)
                    ev = oprf.oprf_blind_evaluate(sk, be)
                    out = oprf.oprf_finalize(inp, blind, ev)
                else:
                    info = H(v["Info"])
                    _, be = oprf.poprf_blind(inp, blind)
                    ev = oprf.poprf_blind_evaluate(sk, be, info)
                    out = oprf.poprf_finalize(inp, blind, ev, info)
                    assert oprf.poprf_evaluate(sk, inp, info).hex() == cols["Output"][i]
                assert be.hex() == cols["BlindedElement"][i]
                assert ev.hex() == cols["EvaluationElement"][i]
                assert out.hex() == cols["Output"][i]
                n += 1
    assert n == 6          # mode 0: two single vectors; mode 2: two single and one batch of two


def test_blinding_hides_input_and_round_trips():
    sk, _ = oprf.derive_key_pair(b"s" * 32, b"t", oprf.MODE_POPRF)
    r1, b1 = oprf.poprf_blind(b"same")
    r2, b2 = oprf.poprf_blind(b"same")
    assert b1 != b2
    o1 = oprf.poprf_finalize(b"same", r1, oprf.poprf_blind_evaluate(sk, b1, b"i"), b"i")
    o2 = oprf.poprf_finalize(b"same", r2, oprf.poprf_blind_evaluate(sk, b2, b"i"), b"i")
    assert o1 == o2 == oprf.poprf_evaluate(sk, b"same", b"i")
    assert oprf.poprf_evaluate(sk, b"same", b"j") != o1
