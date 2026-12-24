// Reads a JSON array of strings on stdin, writes token counts per tokeniser.
// Offline once installed: npm i gpt-tokenizer@4.1.2 @anthropic-ai/tokenizer@0.0.4
// Usage: node count_tokens.mjs <directory containing node_modules>
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

const require = createRequire(resolve(process.argv[2] ?? ".", "package.json"));
const o200k = require("gpt-tokenizer/encoding/o200k_base");
const cl100k = require("gpt-tokenizer/encoding/cl100k_base");
const claude = require("@anthropic-ai/tokenizer").getTokenizer();
const texts = JSON.parse(readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify({
  o200k_base: texts.map((t) => o200k.encode(t).length),
  cl100k_base: texts.map((t) => cl100k.encode(t).length),
  claude_legacy: texts.map((t) => claude.encode(t.normalize("NFKC"), "all").length),
}));
claude.free();
