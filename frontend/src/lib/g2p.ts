// Tiny in-browser G2P — dictionary + naive letter mapper. Output is IPA-ish
// (the card labels it ARPAbet for consistency with the future real model).
// Not phonetically accurate.

const DICT: Record<string, string> = {
  hello: "həˈloʊ",
  world: "wɜːɹld",
  voices: "ˈvɔɪsɪz",
  voice: "vɔɪs",
  the: "ðə",
  a: "ə",
  an: "æn",
  is: "ɪz",
  this: "ðɪs",
  that: "ðæt",
  phoneme: "ˈfoʊniːm",
  phonemes: "ˈfoʊniːmz",
  synthesis: "ˈsɪnθəsɪs",
  machine: "məˈʃiːn",
  learning: "ˈlɜːɹnɪŋ",
  good: "ɡʊd",
  morning: "ˈmɔːɹnɪŋ",
  team: "tiːm",
  model: "ˈmɒdəl",
  text: "tɛkst",
  to: "tuː",
  speech: "spiːtʃ",
  audio: "ˈɔːdioʊ",
  ground: "ɡɹaʊnd",
  up: "ʌp",
  from: "fɹʌm",
  scratch: "skɹætʃ",
  and: "ænd",
  of: "ʌv",
  we: "wiː",
  are: "ɑːɹ",
  built: "bɪlt",
  our: "ˈaʊəɹ",
  own: "oʊn",
  tts: "ˌtiːtiːˈtiː",
};

const DIGRAPHS: ReadonlyArray<readonly [string, string]> = [
  ["th", "θ"], ["sh", "ʃ"], ["ch", "tʃ"], ["ng", "ŋ"], ["ph", "f"],
  ["oo", "uː"], ["ee", "iː"], ["ea", "iː"], ["ai", "eɪ"], ["ay", "eɪ"],
  ["ou", "aʊ"], ["ow", "aʊ"], ["oi", "ɔɪ"], ["oy", "ɔɪ"], ["ck", "k"],
];

const SINGLES: Record<string, string> = {
  a: "æ", e: "ɛ", i: "ɪ", o: "ɒ", u: "ʌ", y: "j",
  b: "b", c: "k", d: "d", f: "f", g: "ɡ", h: "h",
  j: "dʒ", k: "k", l: "l", m: "m", n: "n", p: "p",
  q: "k", r: "ɹ", s: "s", t: "t", v: "v", w: "w",
  x: "ks", z: "z",
};

function naive(word: string): string {
  const w = word.toLowerCase();
  let out = "";
  let i = 0;
  while (i < w.length) {
    let matched = false;
    for (const [d, sym] of DIGRAPHS) {
      if (w.substring(i, i + 2) === d) {
        out += sym;
        i += 2;
        matched = true;
        break;
      }
    }
    if (matched) continue;
    const ch = w[i];
    out += SINGLES[ch] ?? "";
    i++;
  }
  return out;
}

export function g2p(text: string): string[] {
  return text
    .trim()
    .split(/\s+/)
    .map((tok) => {
      const clean = tok.toLowerCase().replace(/[^a-z']/g, "");
      if (!clean) return "";
      return DICT[clean] ?? naive(clean);
    })
    .filter(Boolean);
}
