"""Stage 4: translate source-language lines into English.

Translators (all free and run locally):
  - nllb:        Meta NLLB-200. Covers ~200 languages; the default.
  - indictrans2: AI4Bharat IndicTrans2, built for Indian languages into English.
                 Gated on Hugging Face (accept the licence, then `hf auth login`)
                 and needs `pip install IndicTransToolkit`.
  - whisper:     Whisper's own task="translate" (handled in the transcribe stage).
  - auto:        IndicTrans2 for Indian languages if it is available, else NLLB.
"""

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from dubber.config import Config
from dubber.models import Segment
from dubber.utils import console

# Whisper language code -> FLORES-200 code used by NLLB and IndicTrans2.
FLORES = {
    "ar": "arb_Arab", "as": "asm_Beng", "bn": "ben_Beng", "ca": "cat_Latn", "cs": "ces_Latn",
    "da": "dan_Latn", "de": "deu_Latn", "el": "ell_Grek", "es": "spa_Latn", "fa": "pes_Arab",
    "fi": "fin_Latn", "fr": "fra_Latn", "gu": "guj_Gujr", "he": "heb_Hebr", "hi": "hin_Deva",
    "hu": "hun_Latn", "id": "ind_Latn", "it": "ita_Latn", "ja": "jpn_Jpan", "kn": "kan_Knda",
    "ko": "kor_Hang", "ml": "mal_Mlym", "mr": "mar_Deva", "ms": "zsm_Latn", "ne": "npi_Deva",
    "nl": "nld_Latn", "no": "nob_Latn", "pa": "pan_Guru", "pl": "pol_Latn", "pt": "por_Latn",
    "ro": "ron_Latn", "ru": "rus_Cyrl", "sa": "san_Deva", "sd": "snd_Arab", "sv": "swe_Latn",
    "sw": "swh_Latn", "ta": "tam_Taml", "te": "tel_Telu", "th": "tha_Thai", "tl": "tgl_Latn",
    "tr": "tur_Latn", "uk": "ukr_Cyrl", "ur": "urd_Arab", "vi": "vie_Latn", "zh": "zho_Hans",
}
INDIC = {"as", "bn", "gu", "hi", "kn", "ml", "mr", "ne", "pa", "sa", "sd", "ta", "te", "ur"}
ENGLISH = "eng_Latn"


def _device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def choose_translator(cfg: Config, language: str) -> str:
    if cfg.translator != "auto":
        return cfg.translator
    if language in INDIC and indictrans2_available():
        return "indictrans2"
    return "nllb"


def indictrans2_available() -> bool:
    try:
        import IndicTransToolkit  # noqa: F401
        from huggingface_hub import model_info
        model_info("ai4bharat/indictrans2-indic-en-dist-200M")  # fails if gated & not accepted
        return True
    except Exception:
        return False


def translate_segments(cfg: Config, segments: list[Segment], language: str, translator: str) -> None:
    """Fill in seg.translation for every segment, in place."""
    if language not in FLORES:
        raise ValueError(f"Language '{language}' has no translation mapping; try --translator whisper")
    texts = [s.text for s in segments]
    console.print(f"  translator: [bold]{translator}[/], {len(texts)} lines")
    if translator == "indictrans2":
        out = _translate_indictrans2(cfg, texts, FLORES[language])
    else:
        out = _translate_nllb(cfg, texts, FLORES[language])
    for seg, en in zip(segments, out):
        seg.translation = en.strip()


def _batched_generate(cfg: Config, texts: list[str], encode, decode, model) -> list[str]:
    results: list[str] = []
    n = len(texts)
    for i in range(0, n, cfg.translate_batch_size):
        batch = texts[i:i + cfg.translate_batch_size]
        inputs = encode(batch)
        with torch.no_grad():
            tokens = model.generate(**inputs, num_beams=4, max_new_tokens=256)
        results.extend(decode(tokens))
        done = min(i + cfg.translate_batch_size, n)
        if done == n or (done // cfg.translate_batch_size) % 10 == 0:
            console.print(f"  translated {done}/{n}")
    return results


def _translate_nllb(cfg: Config, texts: list[str], src: str) -> list[str]:
    device = _device()
    tokenizer = AutoTokenizer.from_pretrained(cfg.nllb_model, src_lang=src)
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg.nllb_model).to(device).eval()
    eng_id = tokenizer.convert_tokens_to_ids(ENGLISH)

    def encode(batch):
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                           max_length=256).to(device)
        return {**inputs, "forced_bos_token_id": eng_id}

    def decode(tokens):
        return tokenizer.batch_decode(tokens, skip_special_tokens=True)

    return _batched_generate(cfg, texts, encode, decode, model)


def _translate_indictrans2(cfg: Config, texts: list[str], src: str) -> list[str]:
    from IndicTransToolkit.processor import IndicProcessor

    device = _device()
    processor = IndicProcessor(inference=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg.indictrans2_model, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg.indictrans2_model, trust_remote_code=True)
    model = model.to(device).eval()

    def encode(batch):
        batch = processor.preprocess_batch(batch, src_lang=src, tgt_lang=ENGLISH)
        return tokenizer(batch, return_tensors="pt", padding="longest", truncation=True,
                         max_length=256).to(device)

    def decode(tokens):
        return processor.postprocess_batch(
            tokenizer.batch_decode(tokens, skip_special_tokens=True), lang=ENGLISH)

    return _batched_generate(cfg, texts, encode, decode, model)
