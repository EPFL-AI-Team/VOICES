import sys
import re
from pathlib import Path
import torch
from typing import List

project_root = Path(__file__).resolve().parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ml.models.G2Ptransformer.model import Transformer
from ml.text_processing.text_tokenizer import TextTokenizer
from ml.text_processing.phoneme_tokenizer import PhonemeTokenizer

class HeteronymTestCase:
    def __init__(self, target_word: str, sentence: str, expected: str, incorrect: str, pos_hint: str):
        self.target_word = target_word.upper()
        self.sentence = sentence.upper()
        self.expected = expected
        self.incorrect = incorrect
        self.pos_hint = pos_hint

TEST_SUITE = [
    # --- READ ---
    HeteronymTestCase("READ", "I want to read a good book today.", "R IY D", "R EH D", "Present/Infinitive"),
    HeteronymTestCase("READ", "She read the letter yesterday and cried.", "R EH D", "R IY D", "Past"),
    HeteronymTestCase("READ", "The citation read as follows.", "R EH D", "R IY D", "Past (Tricky)"),
    
    # --- LIVE ---
    HeteronymTestCase("LIVE", "Where do you currently live?", "L IH V", "L AY V", "Verb"),
    HeteronymTestCase("LIVE", "We are broadcasting from a live studio audience.", "L AY V", "L IH V", "Adjective"),
    HeteronymTestCase("LIVE", "It is dangerous to touch a live wire.", "L AY V", "L IH V", "Adjective"),

    # --- BASS ---
    HeteronymTestCase("BASS", "He plays the bass guitar in a jazz band.", "B EY S", "B AE S", "Instrument"),
    HeteronymTestCase("BASS", "We caught a huge bass fishing in the lake.", "B AE S", "B EY S", "Fish"),
    HeteronymTestCase("BASS", "Turn up the bass on the stereo.", "B EY S", "B AE S", "Audio"),

    # --- TEAR ---
    HeteronymTestCase("TEAR", "Do not tear the paper in half.", "T EH R", "T IY R", "Verb (Rip)"),
    HeteronymTestCase("TEAR", "A single tear rolled down her cheek.", "T IY R", "T EH R", "Noun (Crying)"),
    HeteronymTestCase("TEAR", "She will tear her ACL if she lands wrong.", "T EH R", "T IY R", "Verb (Rip)"),

    # --- WIND ---
    HeteronymTestCase("WIND", "The cold wind is blowing very hard today.", "W IH N D", "W AY N D", "Noun (Air)"),
    HeteronymTestCase("WIND", "Do not forget to wind your mechanical watch.", "W AY N D", "W IH N D", "Verb (Twist)"),
    HeteronymTestCase("WIND", "The river will wind through the mountains.", "W AY N D", "W IH N D", "Verb (Twist)"),
    
    # --- LEAD ---
    HeteronymTestCase("LEAD", "Pipes used to be made of toxic lead.", "L EH D", "L IY D", "Noun (Metal)"),
    HeteronymTestCase("LEAD", "She will lead the team to victory.", "L IY D", "L EH D", "Verb"),
    
    # --- BOW ---
    HeteronymTestCase("BOW", "You must bow before the king.", "B AW", "B OW", "Verb (Bend)"),
    HeteronymTestCase("BOW", "She tied a pink bow in her hair.", "B OW", "B AW", "Noun (Knot)"),
    HeteronymTestCase("BOW", "He shot an arrow from his bow.", "B OW", "B AW", "Noun (Weapon)"),

    # --- MINUTE ---
    HeteronymTestCase("MINUTE", "I will be back in exactly one minute.", "M IH N AH T", "M AY N Y UW T", "Noun (Time)"),
    HeteronymTestCase("MINUTE", "The scientists found a minute trace of poison.", "M AY N Y UW T", "M IH N AH T", "Adjective (Tiny)"),

    # --- RECORD ---
    HeteronymTestCase("RECORD", "She holds the world record for the high jump.", "R EH K ER D", "R IH K AO R D", "Noun"),
    HeteronymTestCase("RECORD", "Please record this lecture for the absent students.", "R IH K AO R D", "R EH K ER D", "Verb"),

    # --- DOVE ---
    HeteronymTestCase("DOVE", "The white dove flew across the clear blue sky.", "D AH V", "D OW V", "Noun (Bird)"),
    HeteronymTestCase("DOVE", "He dove into the swimming pool from the high board.", "D OW V", "D AH V", "Verb (Past of Dive)"),

    # --- CLOSE ---
    HeteronymTestCase("CLOSE", "Please close the door when you leave the room.", "K L OW Z", "K L OW S", "Verb (Shut)"),
    HeteronymTestCase("CLOSE", "The grocery store is very close to my house.", "K L OW S", "K L OW Z", "Adjective (Near)"),

    # --- DESERT ---
    HeteronymTestCase("DESERT", "Cacti survive easily in the hot dry desert.", "D EH Z ER T", "D IH Z ER T", "Noun (Biome)"),
    HeteronymTestCase("DESERT", "A good soldier will never desert his comrades.", "D IH Z ER T", "D EH Z ER T", "Verb (Abandon)"),

    # --- WOUND ---
    HeteronymTestCase("WOUND", "The nurse bandaged the deep wound on his arm.", "W UW N D", "W AW N D", "Noun (Injury)"),
    HeteronymTestCase("WOUND", "He tightly wound the string around the spool.", "W AW N D", "W UW N D", "Verb (Past of Wind)"),

    # --- PRESENT ---
    HeteronymTestCase("PRESENT", "I bought a birthday present for my best friend.", "P R EH Z AH N T", "P R IH Z EH N T", "Noun (Gift)"),
    HeteronymTestCase("PRESENT", "The executive will present the annual report today.", "P R IH Z EH N T", "P R EH Z AH N T", "Verb (Introduce)"),

    # --- EXCUSE ---
    HeteronymTestCase("EXCUSE", "That is a terrible excuse for being late.", "IH K S K Y UW S", "IH K S K Y UW Z", "Noun (Reason)"),
    HeteronymTestCase("EXCUSE", "Please excuse me for interrupting your meeting.", "IH K S K Y UW Z", "IH K S K Y UW S", "Verb (Forgive)"),
    
    # --- SEWER ---
    HeteronymTestCase("SEWER", "The city needs to fix the underground sewer system.", "S UW ER", "S OW ER", "Noun (Drain)"),
    HeteronymTestCase("SEWER", "My grandmother was a master sewer who made beautiful dresses.", "S OW ER", "S UW ER", "Noun (Crafter)"),

    # --- INVALID ---
    HeteronymTestCase("INVALID", "Your password is invalid and needs to be reset.", "IH N V AE L IH D", "IH N V AH L IH D", "Adjective (Not Valid)"),
    HeteronymTestCase("INVALID", "He was treated as an invalid after the terrible accident.", "IH N V AH L IH D", "IH N V AE L IH D", "Noun (Sick/Injured Person)"),
]

def load_model(checkpoint_path: str, device: torch.device):
    g_tok = TextTokenizer()
    p_tok = PhonemeTokenizer()

    model = Transformer(
        src_vocab_size=len(g_tok.vocab),
        tgt_vocab_size=p_tok.vocab_size,
        d_model=256,
        num_heads=4,
        num_layers=4,
        d_ff=1024,
        max_seq_length=512,
        dropout=0.2
    )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    return model, g_tok, p_tok

@torch.no_grad()
def predict(model, g_tok, p_tok, text: str, device: torch.device) -> str:
    src_ids = g_tok.encode(text, max_length=None)
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_mask = (src != g_tok.pad_id).unsqueeze(1).unsqueeze(1)

    generated = model.generate(
        src=src,
        src_mask=src_mask,
        max_length=250,
        sos_index=p_tok.bos_id,
        eos_index=p_tok.eos_id,
    )

    gen_list = generated[0].tolist()
    if p_tok.eos_id in gen_list:
        gen_list = gen_list[:gen_list.index(p_tok.eos_id)]

    phonemes = p_tok.decode(gen_list)
    return " ".join(phonemes)

def run_evaluation():
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    
    ckpt_path = Path(__file__).parent / "checkpoints" / "best.pt"
    if not ckpt_path.exists():
        print(f"Error: No checkpoint found at {ckpt_path}")
        sys.exit(1)

    print(f"Loading model from {ckpt_path.name}...")
    model, g_tok, p_tok = load_model(str(ckpt_path), device)
    
    print("==================================================")
    print("          HETERONYM CONTEXT EVALUATION            ")
    print("==================================================\n")
    
    passed = 0
    total = len(TEST_SUITE)
    failed_cases = []

    for i, test in enumerate(TEST_SUITE, 1):
        clean_sentence = re.sub(r"[^A-Z\s]", "", test.sentence).strip()
        clean_sentence = re.sub(r"\s+", " ", clean_sentence)

        output_phonemes = predict(model, g_tok, p_tok, clean_sentence, device)
      
        has_expected = test.expected in output_phonemes
        has_incorrect = test.incorrect in output_phonemes

        if has_expected and not has_incorrect:
            status = "✅ PASS"
            passed += 1
        elif has_incorrect and not has_expected:
            status = "❌ FAIL (Chose wrong context)"
        elif has_expected and has_incorrect:
            status = "⚠️  FAIL (Output contains both/confused)"
        else:
            status = "❓ FAIL (Output contains neither)"

        if "FAIL" in status:
            failed_cases.append({
                "target": test.target_word,
                "sentence": clean_sentence,
                "expected": test.expected,
                "actual": output_phonemes
            })

        print(f"Test {i:02d} | {test.target_word} ({test.pos_hint})")
        print(f"Sentence : {clean_sentence}")
        print(f"Expected : ... {test.expected} ...")
        print(f"Output   : {output_phonemes}")
        print(f"Status   : {status}\n")
        print("-" * 50 + "\n")

    accuracy = (passed / total) * 100
    print("==================================================")
    print("                   SUMMARY                        ")
    print("==================================================")
    print(f"Total Tests : {total}")
    print(f"Passed      : {passed}")
    print(f"Failed      : {total - passed}")
    print(f"Accuracy    : {accuracy:.2f}%")
    print("==================================================")
    
    if failed_cases:
        print("\n--- FAILED CASES REVIEW ---")
        for fail in failed_cases:
            print(f"[{fail['target']}] {fail['sentence']}")
            print(f"Expected: {fail['expected']}")
            print(f"Got     : {fail['actual']}\n")

if __name__ == "__main__":
    run_evaluation()